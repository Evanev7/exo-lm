"""OpenAI Chat Completions API adapter for converting requests/responses."""

import json
import time
from collections.abc import AsyncGenerator
from http import HTTPStatus
from typing import Any

from fastapi import HTTPException

from exo.api.adapters.media import image_url, message_content
from exo.api.collected_response import GenerationFailedError, request_error
from exo.api.types import (
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionMessageText,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorInfo,
    ErrorResponse,
    FinishReason,
    Logprobs,
    LogprobsContentItem,
    StreamingChoiceResponse,
    ToolCall,
    Usage,
)
from exo.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.types.common import CommandId
from exo.types.text_generation import (
    ImageUrl,
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
    resolve_reasoning_params,
)


def _refuse(detail: str) -> HTTPException:
    return HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=detail)


def chat_request_to_text_generation(
    request: ChatCompletionRequest,
) -> TextGenerationTaskParams:
    """The request as the engine runs it; raises a 400 for what this server doesn't do."""
    if request.n is not None and request.n > 1:
        raise _refuse("This server makes one choice per request: n must be 1")
    if request.response_format and request.response_format.get("type") != "text":
        raise _refuse(
            "This server does not constrain a reply's format: response_format must be text"
        )
    if request.logit_bias:
        raise _refuse("logit_bias is not supported")
    if request.tool_choice not in (None, "auto", "none"):
        raise _refuse(
            "This server cannot make the model call a tool: tool_choice must be auto or none"
        )
    instructions: str | None = None
    input_messages: list[InputMessage] = []
    chat_template_messages: list[dict[str, Any]] = []

    images: list[ImageUrl] = []

    for msg in request.messages:
        # A message's content as text, and for the chat template: the same string, or
        # its parts when one of them is an image
        content: str
        template_content: str | list[dict[str, Any]]
        if msg.content is None:
            content = template_content = ""
        elif isinstance(msg.content, str):
            content = template_content = msg.content
        elif isinstance(msg.content, ChatCompletionMessageText):
            content = template_content = msg.content.text
        else:
            template_content, content, message_images = message_content(
                [
                    part.text
                    if isinstance(part, ChatCompletionMessageText)
                    else image_url(part.url)
                    for part in msg.content
                ],
                msg.role,
            )
            images += message_images

        # Extract system message as instructions
        if msg.role == "system":
            if instructions is None:
                instructions = content
            else:
                # Append additional system messages
                instructions = f"{instructions}\n{content}"
            chat_template_messages.append({"role": "system", "content": content})
        else:
            # Skip messages with no meaningful content
            if (
                msg.content is None
                and msg.reasoning_content is None
                and msg.tool_calls is None
            ):
                continue

            if msg.role in ("user", "assistant", "developer"):
                input_messages.append(
                    InputMessage(role=msg.role, content=InputMessageContent(content))
                )

            # Build full message dict for chat template (preserves tool_calls etc.)
            msg_copy = msg.model_copy(update={"content": content})
            dumped: dict[str, Any] = msg_copy.model_dump(exclude_none=True)
            dumped["content"] = template_content
            chat_template_messages.append(dumped)

    resolved_effort, resolved_thinking = resolve_reasoning_params(
        request.reasoning_effort, request.enable_thinking
    )

    return TextGenerationTaskParams(
        model=request.model,
        input=input_messages
        or [InputMessage(role="user", content=InputMessageContent(""))],
        instructions=InputMessageContent(instructions) if instructions else None,
        max_output_tokens=request.max_completion_tokens
        if request.max_completion_tokens is not None
        else request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stop=request.stop,
        seed=request.seed,
        stream=request.stream,
        # tool_choice "none": the model is not shown the tools, so it can't call one
        tools=None if request.tool_choice == "none" else request.tools,
        reasoning_effort=resolved_effort,
        enable_thinking=resolved_thinking,
        chat_template_messages=chat_template_messages or None,
        images=images or None,
        logprobs=request.logprobs or False,
        top_logprobs=request.top_logprobs,
        min_p=request.min_p,
        repetition_penalty=request.repetition_penalty,
        repetition_context_size=request.repetition_context_size,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
    )


def chunk_to_response(
    chunk: TokenChunk, command_id: CommandId, model: str
) -> ChatCompletionResponse:
    """Convert a TokenChunk to a streaming ChatCompletionResponse, of the model as the
    request named it."""
    # Build logprobs if available
    logprobs: Logprobs | None = None
    if chunk.logprob is not None:
        logprobs = Logprobs(
            content=[
                LogprobsContentItem(
                    token=chunk.text,
                    logprob=chunk.logprob,
                    top_logprobs=chunk.top_logprobs or [],
                )
            ]
        )

    if chunk.is_thinking:
        delta = ChatCompletionMessage(role="assistant", reasoning_content=chunk.text)
    else:
        delta = ChatCompletionMessage(role="assistant", content=chunk.text)

    return ChatCompletionResponse(
        id=command_id,
        created=int(time.time()),
        model=model,
        choices=[
            StreamingChoiceResponse(
                index=0,
                delta=delta,
                logprobs=logprobs,
                finish_reason=chunk.finish_reason,
            )
        ],
    )


def _usage_only(command_id: CommandId, model: str, usage: Usage | None) -> str | None:
    """The chunk a stream asked to `include_usage` ends with: no choices, only the usage"""
    if usage is None:
        return None
    response = ChatCompletionResponse(
        id=command_id, created=int(time.time()), model=model, choices=[], usage=usage
    )
    return f"data: {response.model_dump_json(exclude_none=True)}\n\n"


async def generate_chat_stream(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk
    ],
    *,
    include_usage: bool = False,
) -> AsyncGenerator[str]:
    """Generate Chat Completions API streaming events from chunks, for the model as the
    request named it. The usage is on the chunk
    with the finish_reason either way; with `include_usage` it is also, as OpenAI has it, on a
    last chunk of its own."""
    last_usage: Usage | None = None

    async for chunk in chunk_stream:
        match chunk:
            case PrefillProgressChunk():
                # Use SSE comment so third-party clients ignore it
                progress = json.dumps(
                    {
                        "processed_tokens": chunk.processed_tokens,
                        "total_tokens": chunk.total_tokens,
                    }
                )
                yield f": prefill_progress {progress}\n\n"

            case ErrorChunk():
                error_response = ErrorResponse(
                    error=request_error(chunk.error)
                    or ErrorInfo(
                        message=chunk.error_message,
                        type="InternalServerError",
                        code=chunk.code,
                    )
                )
                yield f"data: {error_response.model_dump_json(exclude_none=True)}\n\n"
                yield "data: [DONE]\n\n"
                return

            case ToolCallChunk():
                last_usage = chunk.usage or last_usage

                tool_call_deltas = [
                    ToolCall(
                        id=tool.id,
                        index=i,
                        function=tool,
                    )
                    for i, tool in enumerate(chunk.tool_calls)
                ]
                tool_response = ChatCompletionResponse(
                    id=command_id,
                    created=int(time.time()),
                    model=model,
                    choices=[
                        StreamingChoiceResponse(
                            index=0,
                            delta=ChatCompletionMessage(
                                role="assistant",
                                tool_calls=tool_call_deltas,
                            ),
                            finish_reason="tool_calls",
                        )
                    ],
                    usage=last_usage,
                )
                yield f"data: {tool_response.model_dump_json(exclude_none=True)}\n\n"
                if include_usage and (
                    usage_only := _usage_only(command_id, model, last_usage)
                ):
                    yield usage_only
                if chunk.stats is not None:
                    yield f": generation_stats {chunk.stats.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
                return

            case TokenChunk():
                last_usage = chunk.usage or last_usage

                chunk_response = chunk_to_response(chunk, command_id, model)
                if chunk.finish_reason is not None:
                    chunk_response = chunk_response.model_copy(
                        update={"usage": last_usage}
                    )
                yield f"data: {chunk_response.model_dump_json(exclude_none=True)}\n\n"

                if chunk.finish_reason is not None:
                    if include_usage and (
                        usage_only := _usage_only(command_id, model, last_usage)
                    ):
                        yield usage_only
                    if chunk.stats is not None:
                        yield f": generation_stats {chunk.stats.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"
                    return


async def collect_chat_response(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk
    ],
) -> AsyncGenerator[str]:
    """The whole reply as one ChatCompletionResponse, for a CollectedResponse: raises
    GenerationFailedError if the generation fails."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    logprobs_content: list[LogprobsContentItem] = []
    finish_reason: FinishReason | None = None
    error: ErrorChunk | None = None
    last_usage: Usage | None = None

    async for chunk in chunk_stream:
        match chunk:
            case PrefillProgressChunk():
                continue

            case ErrorChunk():
                error = chunk
                break

            case TokenChunk():
                last_usage = chunk.usage or last_usage
                if chunk.is_thinking:
                    thinking_parts.append(chunk.text)
                else:
                    text_parts.append(chunk.text)
                if chunk.logprob is not None:
                    logprobs_content.append(
                        LogprobsContentItem(
                            token=chunk.text,
                            logprob=chunk.logprob,
                            top_logprobs=chunk.top_logprobs or [],
                        )
                    )
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason

            case ToolCallChunk():
                last_usage = chunk.usage or last_usage
                tool_calls.extend(
                    ToolCall(
                        id=tool.id,
                        index=i,
                        function=tool,
                    )
                    for i, tool in enumerate(chunk.tool_calls)
                )
                finish_reason = chunk.finish_reason

    if error is not None:
        raise GenerationFailedError(error.error)

    combined_text = "".join(text_parts)
    combined_thinking = "".join(thinking_parts) if thinking_parts else None

    yield ChatCompletionResponse(
        id=command_id,
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionMessage(
                    role="assistant",
                    content=combined_text,
                    reasoning_content=combined_thinking,
                    tool_calls=tool_calls or None,
                ),
                logprobs=Logprobs(content=logprobs_content)
                if logprobs_content
                else None,
                finish_reason=finish_reason,
            )
        ],
        usage=last_usage,
    ).model_dump_json(exclude_none=True)
    return
