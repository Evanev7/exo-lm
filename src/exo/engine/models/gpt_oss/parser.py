from collections.abc import Generator
from functools import cache

from loguru import logger
from openai_harmony import (
    HarmonyEncoding,
    HarmonyEncodingName,
    HarmonyError,
    Role,
    StreamableParser,
    load_harmony_encoding,
)

from exo.api.types import ToolCallItem
from exo.types.runner_response import GenerationResponse, ToolCallResponse


@cache
def get_gpt_oss_encoding() -> HarmonyEncoding:
    return load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)


def parse_gpt_oss(
    responses: Generator[GenerationResponse | None],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    encoding = get_gpt_oss_encoding()
    stream = StreamableParser(encoding, role=Role.ASSISTANT)
    current_tool_name: str | None = None
    tool_arg_parts: list[str] = []
    # Set once the output stops being valid Harmony: from there on every response is
    # passed on as content, through to the one with the finish reason.
    unparsed = False

    for response in responses:
        if response is None:
            yield None
            continue
        if unparsed:
            yield response
            continue
        try:
            stream.process(response.token)
        except HarmonyError:
            logger.warning(
                f"gpt-oss output is not valid Harmony at token {response.token}; "
                "passing the rest on as content"
            )
            unparsed = True
            # A tool call cut short goes back as text, with the token that broke it.
            yield response.model_copy(
                update={"text": "".join(tool_arg_parts) + response.text}
            )
            tool_arg_parts = []
            current_tool_name = None
            continue

        delta = stream.last_content_delta
        ch = stream.current_channel
        recipient = stream.current_recipient

        # Debug: log every token with state
        logger.debug(
            f"parse_gpt_oss token={response.token} text={response.text!r} "
            f"recipient={recipient!r} ch={ch!r} delta={delta!r} "
            f"state={stream.state} current_tool={current_tool_name!r}"
        )

        if recipient != current_tool_name:
            if current_tool_name is not None:
                prefix = "functions."
                current_tool_name = current_tool_name.removeprefix(prefix)
                logger.info(
                    f"parse_gpt_oss yielding tool call: name={current_tool_name!r}"
                )
                yield ToolCallResponse(
                    tool_calls=[
                        ToolCallItem(
                            name=current_tool_name,
                            arguments="".join(tool_arg_parts).strip(),
                        )
                    ],
                    usage=response.usage,
                )
                tool_arg_parts = []
            current_tool_name = recipient

        # If inside a tool call, accumulate arguments
        if current_tool_name is not None:
            if delta:
                tool_arg_parts.append(delta)
            if response.finish_reason is not None:
                yield response.model_copy(update={"text": "".join(tool_arg_parts)})
                tool_arg_parts = []
            continue

        if delta:
            yield response.model_copy(
                update={"text": delta, "is_thinking": ch == "analysis"}
            )
        elif response.finish_reason is not None:
            yield response
