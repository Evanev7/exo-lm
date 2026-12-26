"""Claude Messages API adapter for converting requests/responses."""

import json
import re
from collections.abc import AsyncGenerator
from http import HTTPStatus
from typing import Any, Literal

from fastapi import HTTPException

from exo.api.adapters.media import base64_image, image_url, message_content
from exo.api.collected_response import GenerationFailedError, request_error
from exo.api.types import FinishReason, Usage
from exo.api.types.claude_api import (
    ClaudeContentBlock,
    ClaudeContentBlockDeltaEvent,
    ClaudeContentBlockStartEvent,
    ClaudeContentBlockStopEvent,
    ClaudeErrorDetail,
    ClaudeErrorEvent,
    ClaudeImageBlock,
    ClaudeInputJsonDelta,
    ClaudeMessageDelta,
    ClaudeMessageDeltaEvent,
    ClaudeMessageDeltaUsage,
    ClaudeMessagesRequest,
    ClaudeMessagesResponse,
    ClaudeMessageStart,
    ClaudeMessageStartEvent,
    ClaudeMessageStopEvent,
    ClaudeStopReason,
    ClaudeTextBlock,
    ClaudeTextDelta,
    ClaudeThinkingBlock,
    ClaudeThinkingDelta,
    ClaudeToolResultBlock,
    ClaudeToolUseBlock,
    ClaudeUsage,
)
from exo.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.types.common import CommandId
from exo.types.text_generation import (
    ChatTemplateValue,
    ImageUrl,
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)


def finish_reason_to_claude_stop_reason(
    finish_reason: FinishReason | None,
) -> ClaudeStopReason | None:
    """Map OpenAI finish_reason to Claude stop_reason."""
    if finish_reason is None:
        return None
    mapping: dict[FinishReason, ClaudeStopReason] = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "content_filter": "end_turn",
        "function_call": "tool_use",
    }
    return mapping.get(finish_reason, "end_turn")


def _image(block: ClaudeImageBlock) -> ImageUrl:
    """An image block's image, as the data URL every API's images become."""
    source = block.source
    if source.type == "url":
        return image_url(source.url or "")
    if source.data is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="An image block's base64 source needs its data",
        )
    return base64_image(source.data, source.media_type or "image/png")


def _tool_result_parts(block: ClaudeToolResultBlock) -> list[str | ImageUrl]:
    """The text and images of a tool_result in order, marked as an error where the tool
    failed: chat templates have no field for that."""
    parts: list[str | ImageUrl]
    if block.content is None:
        parts = [""]
    elif isinstance(block.content, str):
        parts = [block.content]
    else:
        parts = [
            sub.text if isinstance(sub, ClaudeTextBlock) else _image(sub)
            for sub in block.content
        ]
    return ["Error: ", *parts] if block.is_error else parts


# Matches "x-anthropic-billing-header: ...;" (with optional trailing newline)
# or similar telemetry headers that change every request and break KV prefix caching.
_VOLATILE_HEADER_RE = re.compile(r"^x-anthropic-[^\n]*;\n?", re.MULTILINE)


def _strip_volatile_headers(text: str) -> str:
    """Remove Anthropic billing/telemetry headers from system prompt text.

    Claude Code prepends headers like 'x-anthropic-billing-header: cc_version=...;
    cc_entrypoint=...; cch=...;' that contain per-request content hashes. These
    change every request and break KV prefix caching (the prefix diverges at ~20
    tokens instead of matching thousands of conversation tokens).
    """
    return _VOLATILE_HEADER_RE.sub("", text)


def claude_request_to_text_generation(
    request: ClaudeMessagesRequest,
) -> TextGenerationTaskParams:
    if request.tool_choice is not None and request.tool_choice.type in ("any", "tool"):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="This server cannot make the model call a tool: tool_choice must be auto or none",
        )
    # Handle system message
    instructions: str | None = None
    chat_template_messages: list[dict[str, ChatTemplateValue]] = []

    if request.system:
        if isinstance(request.system, str):
            instructions = request.system
        else:
            instructions = "".join(block.text for block in request.system)

        instructions = _strip_volatile_headers(instructions)
        chat_template_messages.append(
            {"role": "system", "content": InputMessageContent(instructions)}
        )

    # Convert messages to input
    input_messages: list[InputMessage] = []
    images: list[ImageUrl] = []
    for msg in request.messages:
        if isinstance(msg.content, str):
            input_messages.append(
                InputMessage(role=msg.role, content=InputMessageContent(msg.content))
            )
            chat_template_messages.append(
                {"role": msg.role, "content": InputMessageContent(msg.content)}
            )
            continue

        # Process structured content blocks
        text_parts: list[str] = []
        # The message's text and images, in order
        parts: list[str | ImageUrl] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[ClaudeToolResultBlock] = []

        for block in msg.content:
            if isinstance(block, ClaudeTextBlock):
                text_parts.append(block.text)
                parts.append(block.text)
            elif isinstance(block, ClaudeImageBlock):
                parts.append(_image(block))
            elif isinstance(block, ClaudeThinkingBlock):
                thinking_parts.append(block.thinking)
            elif isinstance(block, ClaudeToolUseBlock):
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input),
                        },
                    }
                )
            else:
                tool_results.append(block)

        content = "".join(text_parts)
        reasoning_content = "".join(thinking_parts) if thinking_parts else None
        # For the chat template: the same text, or the parts when one is an image. With
        # tool results the message's own images follow them, as its text does.
        template_content, _, message_images = message_content(
            parts, msg.role, joined_by=""
        )
        if not tool_results:
            images += message_images

        # Build InputMessage from text content
        if msg.role in ("user", "assistant"):
            input_messages.append(
                InputMessage(role=msg.role, content=InputMessageContent(content))
            )

        # Build chat_template_messages preserving tool structure
        if tool_calls:
            chat_msg: dict[str, Any] = {
                "role": "assistant",
                "content": template_content,
                "tool_calls": tool_calls,
            }
            if reasoning_content:
                chat_msg["reasoning_content"] = reasoning_content
            chat_template_messages.append(chat_msg)
        elif tool_results:
            for tr in tool_results:
                result_content, _, result_images = message_content(
                    _tool_result_parts(tr), "tool", joined_by=""
                )
                images += result_images
                tool_msg: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": tr.tool_use_id,
                    "content": result_content,
                }
                chat_template_messages.append(tool_msg)
            # Text and images sent beside the results follow them, as the user's
            if parts:
                images += message_images
                beside: dict[str, Any] = {
                    "role": msg.role,
                    "content": template_content,
                }
                chat_template_messages.append(beside)
        else:
            chat_msg = {"role": msg.role, "content": template_content}
            if reasoning_content:
                chat_msg["reasoning_content"] = reasoning_content
            chat_template_messages.append(chat_msg)

    # Convert Claude tool definitions to OpenAI-style function tools
    tools: list[dict[str, Any]] | None = None
    # tool_choice "none": the model is not shown the tools, so it can't call one
    if request.tools and (
        request.tool_choice is None or request.tool_choice.type != "none"
    ):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
            for tool in request.tools
        ]

    enable_thinking: bool | None = None
    if request.thinking is not None:
        enable_thinking = request.thinking.type in ("enabled", "adaptive")

    return TextGenerationTaskParams(
        model=request.model,
        input=input_messages
        or [InputMessage(role="user", content=InputMessageContent(""))],
        instructions=InputMessageContent(instructions) if instructions else None,
        max_output_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stop=request.stop_sequences,
        stream=request.stream,
        tools=tools,
        enable_thinking=enable_thinking,
        chat_template_messages=chat_template_messages or None,
        images=images or None,
    )


def _usage_counts(usage: Usage | None, *, output_tokens: int) -> dict[str, int]:
    """Claude's counts of a generation's usage, which keep the prompt's tokens read from the
    prefix cache apart from the rest of it. `output_tokens` stands in where there is no usage."""
    if usage is None:
        return {"input_tokens": 0, "output_tokens": output_tokens}
    cached = usage.prompt_tokens_details.cached_tokens
    return {
        "input_tokens": usage.prompt_tokens - cached,
        "output_tokens": usage.completion_tokens,
        "cache_read_input_tokens": cached,
    }


async def collect_claude_response(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk
    ],
) -> AsyncGenerator[str]:
    """The whole reply as one ClaudeMessagesResponse, for a CollectedResponse: raises
    GenerationFailedError if the generation fails."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_use_blocks: list[ClaudeToolUseBlock] = []
    stop_reason: ClaudeStopReason | None = None
    last_usage: Usage | None = None
    error: ErrorChunk | None = None

    async for chunk in chunk_stream:
        if isinstance(chunk, PrefillProgressChunk):
            continue

        if isinstance(chunk, ErrorChunk):
            error = chunk
            break

        last_usage = chunk.usage or last_usage

        if isinstance(chunk, ToolCallChunk):
            for tool in chunk.tool_calls:
                tool_use_blocks.append(
                    ClaudeToolUseBlock(
                        id=f"toolu_{tool.id}",
                        name=tool.name,
                        input=tool.arguments_object(),
                    )
                )
            stop_reason = "tool_use"
            continue

        if chunk.is_thinking:
            thinking_parts.append(chunk.text)
        else:
            text_parts.append(chunk.text)

        if chunk.finish_reason is not None:
            stop_reason = finish_reason_to_claude_stop_reason(chunk.finish_reason)

    if error is not None:
        raise GenerationFailedError(error.error)

    combined_text = "".join(text_parts)
    combined_thinking = "".join(thinking_parts)

    # Build content blocks
    content: list[ClaudeContentBlock] = []
    if combined_thinking:
        content.append(ClaudeThinkingBlock(thinking=combined_thinking))
    if combined_text:
        content.append(ClaudeTextBlock(text=combined_text))
    content.extend(tool_use_blocks)

    # If no content at all, include empty text block
    if not content:
        content.append(ClaudeTextBlock(text=""))

    yield ClaudeMessagesResponse(
        id=f"msg_{command_id}",
        model=model,
        content=content,
        stop_reason=stop_reason,
        usage=ClaudeUsage(**_usage_counts(last_usage, output_tokens=0)),
    ).model_dump_json()
    return


async def generate_claude_stream(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk
    ],
) -> AsyncGenerator[str]:
    """Generate Claude Messages API streaming events from TokenChunks."""
    # Initial message_start event
    initial_message = ClaudeMessageStart(
        id=f"msg_{command_id}",
        model=model,
        content=[],
        stop_reason=None,
        # The prompt isn't counted yet: message_delta has the usage
        usage=ClaudeUsage(input_tokens=0, output_tokens=0),
    )
    start_event = ClaudeMessageStartEvent(message=initial_message)
    yield f"event: message_start\ndata: {start_event.model_dump_json()}\n\n"

    # Counted a chunk at a time, for a stream that ends without the model's own count
    output_tokens = 0
    stop_reason: ClaudeStopReason | None = None
    last_usage: Usage | None = None
    # Blocks are numbered in order, and each is stopped before the next starts
    next_block_index = 0
    # The text or thinking block being streamed, if one is open
    open_block: tuple[Literal["text", "thinking"], int] | None = None

    def start_block(
        block: ClaudeTextBlock | ClaudeThinkingBlock | ClaudeToolUseBlock,
    ) -> str:
        nonlocal next_block_index
        event = ClaudeContentBlockStartEvent(
            index=next_block_index, content_block=block
        )
        next_block_index += 1
        return f"event: content_block_start\ndata: {event.model_dump_json()}\n\n"

    def stop_block(index: int) -> str:
        event = ClaudeContentBlockStopEvent(index=index)
        return f"event: content_block_stop\ndata: {event.model_dump_json()}\n\n"

    async for chunk in chunk_stream:
        if isinstance(chunk, PrefillProgressChunk):
            continue

        if isinstance(chunk, ErrorChunk):
            # The stream ends with the error, as a Claude Messages stream does: no message_stop
            error_event = ClaudeErrorEvent(
                error=ClaudeErrorDetail(
                    type="invalid_request_error"
                    if request_error(chunk.error) is not None
                    else "api_error",
                    message=chunk.error_message,
                    code=chunk.code,
                )
            )
            yield f"event: error\ndata: {error_event.model_dump_json()}\n\n"
            return

        last_usage = chunk.usage or last_usage

        if isinstance(chunk, ToolCallChunk):
            stop_reason = "tool_use"
            if open_block is not None:
                yield stop_block(open_block[1])
                open_block = None

            for tool in chunk.tool_calls:
                index = next_block_index
                yield start_block(
                    ClaudeToolUseBlock(id=f"toolu_{tool.id}", name=tool.name, input={})
                )
                # The input as the non-streaming response has it
                tool_delta_event = ClaudeContentBlockDeltaEvent(
                    index=index,
                    delta=ClaudeInputJsonDelta(
                        partial_json=json.dumps(tool.arguments_object())
                    ),
                )
                yield f"event: content_block_delta\ndata: {tool_delta_event.model_dump_json()}\n\n"
                yield stop_block(index)
            continue

        output_tokens += 1  # Count each chunk as one token

        # A chunk with no text (the one that only carries the finish) opens no block
        if chunk.text:
            kind: Literal["text", "thinking"] = (
                "thinking" if chunk.is_thinking else "text"
            )
            if open_block is None or open_block[0] != kind:
                if open_block is not None:
                    yield stop_block(open_block[1])
                open_block = (kind, next_block_index)
                yield start_block(
                    ClaudeThinkingBlock(thinking="")
                    if chunk.is_thinking
                    else ClaudeTextBlock(text="")
                )

            delta_event = ClaudeContentBlockDeltaEvent(
                index=open_block[1],
                delta=ClaudeThinkingDelta(thinking=chunk.text)
                if chunk.is_thinking
                else ClaudeTextDelta(text=chunk.text),
            )
            yield f"event: content_block_delta\ndata: {delta_event.model_dump_json()}\n\n"

        if chunk.finish_reason is not None:
            stop_reason = finish_reason_to_claude_stop_reason(chunk.finish_reason)

    if open_block is not None:
        yield stop_block(open_block[1])

    # A reply with no content at all has an empty text block, as the non-streaming one does
    if next_block_index == 0:
        yield start_block(ClaudeTextBlock(text=""))
        yield stop_block(0)

    # message_delta
    message_delta = ClaudeMessageDeltaEvent(
        delta=ClaudeMessageDelta(stop_reason=stop_reason),
        usage=ClaudeMessageDeltaUsage(
            **_usage_counts(last_usage, output_tokens=output_tokens)
        ),
    )
    yield f"event: message_delta\ndata: {message_delta.model_dump_json()}\n\n"

    # message_stop
    message_stop = ClaudeMessageStopEvent()
    yield f"event: message_stop\ndata: {message_stop.model_dump_json()}\n\n"
