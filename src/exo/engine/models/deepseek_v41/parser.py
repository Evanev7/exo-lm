import json
from collections.abc import Generator

from exo.api.types import ToolCallItem
from exo.engine.models.deepseek_v3.parser import parse_dsml_stream
from exo.types.runner_response import GenerationResponse, ToolCallResponse

# DeepSeek V4.1's DSML tool-call tags have a space before the tag name (V4's do not).
DSML_TOKEN = "｜DSML｜"
TOOL_CALLS_START = f"<{DSML_TOKEN} calls>"
TOOL_CALLS_END = f"</{DSML_TOKEN} calls>"


def parse_tool_calls(text: str) -> list[ToolCallItem] | None:
    """The tool calls of one `<｜DSML｜ calls>` block, parsed by DeepSeek's encoder; None
    if the block is malformed, including a call whose arguments are not a JSON object."""
    from exo.engine.models.deepseek_v41.encoding import (
        parse_tool_calls as parse_dsml,
    )

    start = text.find(TOOL_CALLS_START)
    if start < 0:
        return None
    # the encoder reads from just after the block's name
    index = start + len(TOOL_CALLS_START) - 1
    try:
        parsed = parse_dsml(index, text)
    # the encoder asserts on tool names it cannot split (e.g. two "::")
    except (ValueError, AssertionError):
        return None
    items: list[ToolCallItem] = []
    for call in parsed[2]:
        name = call["name"]
        namespace = call.get("namespace")
        if namespace is not None:
            name = f"{namespace}::{name}"
        # The encoder splices non-string parameter values in as the model wrote them.
        arguments = call["arguments"]
        try:
            decoded: object = json.loads(arguments)
        except (ValueError, RecursionError):
            return None
        if not isinstance(decoded, dict):
            return None
        items.append(ToolCallItem(name=name, arguments=arguments))
    return items


def parse_deepseek_v41(
    responses: Generator[GenerationResponse | None],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    return parse_dsml_stream(
        responses, TOOL_CALLS_START, TOOL_CALLS_END, parse_tool_calls
    )
