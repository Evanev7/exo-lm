"""OpenAI Responses API adapter for converting requests/responses."""

from collections.abc import AsyncGenerator
from http import HTTPStatus
from itertools import count
from typing import Any

from fastapi import HTTPException

from exo.api.adapters.media import image_url, message_content
from exo.api.collected_response import GenerationFailedError
from exo.api.types import ToolCallItem, Usage
from exo.api.types.openai_responses import (
    BuiltInToolInputItem,
    FunctionCallInputItem,
    FunctionCallOutputInputItem,
    InputTokensDetails,
    ItemReferenceInputItem,
    OutputTokensDetails,
    ReasoningInputItem,
    ResponseCompletedEvent,
    ResponseContentPart,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseError,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionCallItem,
    ResponseIncompleteDetails,
    ResponseInProgressEvent,
    ResponseInputImagePart,
    ResponseInputMessage,
    ResponseItem,
    ResponseMessageItem,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseReasoningSummaryPartAddedEvent,
    ResponseReasoningSummaryPartDoneEvent,
    ResponseReasoningSummaryText,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningSummaryTextDoneEvent,
    ResponsesRequest,
    ResponsesResponse,
    ResponsesStreamEvent,
    ResponseStatus,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
    ResponseUsage,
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


def _status(
    finish_reason: str | None,
) -> tuple[ResponseStatus, ResponseIncompleteDetails | None]:
    """A finished response's status, from the reason its generation ended"""
    if finish_reason == "length":
        return "incomplete", ResponseIncompleteDetails(reason="max_output_tokens")
    if finish_reason == "content_filter":
        return "incomplete", ResponseIncompleteDetails(reason="content_filter")
    return "completed", None


def _function_call_item(tool: ToolCallItem) -> ResponseFunctionCallItem:
    """A tool call as an output item, with the same ids whether or not the response streams"""
    return ResponseFunctionCallItem(
        id=f"fc_{tool.id}",
        call_id=f"call_{tool.id}",
        name=tool.name,
        arguments=tool.arguments,
    )


def _build_response_usage(usage: Usage) -> ResponseUsage:
    """Build a ResponseUsage from the internal Usage type."""
    return ResponseUsage(
        input_tokens=usage.prompt_tokens,
        input_tokens_details=InputTokensDetails(
            cached_tokens=usage.prompt_tokens_details.cached_tokens,
        ),
        output_tokens=usage.completion_tokens,
        output_tokens_details=OutputTokensDetails(
            reasoning_tokens=usage.completion_tokens_details.reasoning_tokens,
        ),
        total_tokens=usage.total_tokens,
    )


def _format_sse(event: ResponsesStreamEvent) -> str:
    """Format a streaming event as an SSE message."""
    return f"event: {event.type}\ndata: {event.model_dump_json(exclude_none=True)}\n\n"


def _content_parts(content: str | list[ResponseContentPart]) -> list[str | ImageUrl]:
    """A content field, a string or a list of parts, as its text and images in order."""
    if isinstance(content, str):
        return [content]
    parts: list[str | ImageUrl] = []
    for part in content:
        if not isinstance(part, ResponseInputImagePart):
            parts.append(part.text)
        elif part.image_url is None:
            raise _refuse(
                "This server keeps no files: an input_image needs its image_url, a base64 data URL"
            )
        else:
            parts.append(image_url(part.image_url))
    return parts


def _append_tool_call(
    chat_template_messages: list[dict[str, Any]], tool_call: dict[str, Any]
) -> dict[str, Any]:
    """Add a call to the assistant turn just before, or to a new one; returns that turn"""
    if chat_template_messages:
        prev = chat_template_messages[-1]
        if prev.get("role") == "assistant" and isinstance(prev.get("content"), str):
            existing: list[dict[str, Any]] | None = prev.get("tool_calls")
            if existing is None:
                prev["tool_calls"] = [tool_call]
            else:
                existing.append(tool_call)
            return prev
    turn: dict[str, Any] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [tool_call],
    }
    chat_template_messages.append(turn)
    return turn


def _reasoning_text(item: ReasoningInputItem) -> str:
    entries = item.content or item.summary or []
    return "".join(str(entry.get("text", "")) for entry in entries)


def _function_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The request's tools in the Chat Completions format the chat templates take. The
    Responses API gives a function's fields at the top level; Chat Completions' nested form
    is taken too. Only function tools: this server runs none of OpenAI's own."""
    normalised: list[dict[str, Any]] = []
    for tool in tools:
        if "function" in tool:
            normalised.append(tool)
            continue
        if tool.get("type") != "function":
            raise _refuse(
                f"This server takes function tools only: the request has a {tool.get('type')!r} tool"
            )
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise _refuse("A function tool needs a name")
        normalised.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {}),
                    **({"strict": tool["strict"]} if "strict" in tool else {}),
                },
            }
        )
    return normalised


def responses_request_to_text_generation(
    request: ResponsesRequest,
) -> TextGenerationTaskParams:
    if request.previous_response_id is not None:
        raise _refuse(
            "This server keeps no responses: send the whole conversation as input, not previous_response_id"
        )
    output_format = request.text.format if request.text is not None else None
    if output_format and output_format.get("type") != "text":
        raise _refuse(
            "This server does not constrain a reply's format: text.format must be text"
        )
    if request.tool_choice not in (None, "auto", "none"):
        raise _refuse(
            "This server cannot make the model call a tool: tool_choice must be auto or none"
        )
    input_value: list[InputMessage]
    built_chat_template: list[dict[str, Any]] | None = None
    images: list[ImageUrl] = []
    if isinstance(request.input, str):
        input_value = [
            InputMessage(role="user", content=InputMessageContent(request.input))
        ]
    else:
        input_messages: list[InputMessage] = []
        chat_template_messages: list[dict[str, Any]] = []
        # Reasoning items come before the assistant turn they belong to
        pending_reasoning = ""

        def take_reasoning(turn: dict[str, Any]) -> None:
            nonlocal pending_reasoning
            if pending_reasoning and "reasoning_content" not in turn:
                turn["reasoning_content"] = pending_reasoning
            pending_reasoning = ""

        if request.instructions is not None:
            chat_template_messages.append(
                {"role": "system", "content": request.instructions}
            )

        for item in request.input:
            match item:
                case ResponseInputMessage():
                    template_content, content, message_images = message_content(
                        _content_parts(item.content), item.role, joined_by=""
                    )
                    images += message_images
                    if item.role in ("user", "assistant", "developer"):
                        input_messages.append(
                            InputMessage(
                                role=item.role, content=InputMessageContent(content)
                            )
                        )
                    turn: dict[str, Any] = {
                        "role": item.role,
                        "content": template_content,
                    }
                    if item.role == "assistant":
                        take_reasoning(turn)
                    chat_template_messages.append(turn)
                case FunctionCallInputItem():
                    take_reasoning(
                        _append_tool_call(
                            chat_template_messages,
                            {
                                "id": item.call_id,
                                "type": "function",
                                "function": {
                                    "name": item.name,
                                    "arguments": item.arguments,
                                },
                            },
                        )
                    )
                case FunctionCallOutputInputItem():
                    chat_template_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": item.call_id,
                            "content": item.output,
                        }
                    )
                case ReasoningInputItem():
                    pending_reasoning += _reasoning_text(item)
                case BuiltInToolInputItem():
                    raise _refuse(
                        f"This server runs function tools only: the input has a {item.type!r} item"
                    )
                case ItemReferenceInputItem():
                    raise _refuse(
                        "This server keeps no responses: the input can't refer to an item of one"
                    )

        input_value = input_messages or [
            InputMessage(role="user", content=InputMessageContent(""))
        ]
        built_chat_template = chat_template_messages or None

    effort_from_reasoning = request.reasoning.effort if request.reasoning else None
    resolved_effort, resolved_thinking = resolve_reasoning_params(
        effort_from_reasoning, request.enable_thinking
    )

    # tool_choice "none": the model is not shown the tools, so it can't call one
    tools = (
        _function_tools(request.tools)
        if request.tools and request.tool_choice != "none"
        else None
    )

    return TextGenerationTaskParams(
        model=request.model,
        input=input_value,
        instructions=InputMessageContent(request.instructions)
        if request.instructions
        else None,
        max_output_tokens=request.max_output_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stream=request.stream,
        tools=tools or None,
        top_k=request.top_k,
        stop=request.stop,
        seed=request.seed,
        chat_template_messages=built_chat_template,
        images=images or None,
        reasoning_effort=resolved_effort,
        enable_thinking=resolved_thinking,
    )


async def collect_responses_response(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk
    ],
) -> AsyncGenerator[str]:
    """The whole reply as one ResponsesResponse, for a CollectedResponse: raises
    GenerationFailedError if the generation fails."""
    response_id = f"resp_{command_id}"
    item_id = f"item_{command_id}"
    reasoning_id = f"rs_{command_id}"
    accumulated_text = ""
    thinking_parts: list[str] = []
    function_call_items: list[ResponseFunctionCallItem] = []
    last_usage: Usage | None = None
    finish_reason: str | None = None
    error: ErrorChunk | None = None

    async for chunk in chunk_stream:
        if isinstance(chunk, PrefillProgressChunk):
            continue

        if isinstance(chunk, ErrorChunk):
            error = chunk
            break

        last_usage = chunk.usage or last_usage
        finish_reason = chunk.finish_reason or finish_reason

        if isinstance(chunk, ToolCallChunk):
            function_call_items.extend(map(_function_call_item, chunk.tool_calls))
            continue

        if chunk.is_thinking:
            thinking_parts.append(chunk.text)
            continue

        accumulated_text += chunk.text

    if error is not None:
        raise GenerationFailedError(error.error)

    # Create usage from usage data if available
    usage = _build_response_usage(last_usage) if last_usage is not None else None
    status, incomplete_details = _status(finish_reason)

    output: list[ResponseItem] = []
    if thinking_parts:
        output.append(
            ResponseReasoningItem(
                id=reasoning_id,
                summary=[ResponseReasoningSummaryText(text="".join(thinking_parts))],
            )
        )
    output.append(
        ResponseMessageItem(
            id=item_id,
            content=[ResponseOutputText(text=accumulated_text)],
            status=status,
        )
    )
    output.extend(function_call_items)

    yield ResponsesResponse(
        id=response_id,
        model=model,
        status=status,
        incomplete_details=incomplete_details,
        output=output,
        output_text=accumulated_text,
        usage=usage,
    ).model_dump_json(exclude_none=True)
    return


async def generate_responses_stream(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk
    ],
) -> AsyncGenerator[str]:
    """Generate OpenAI Responses API streaming events from TokenChunks. The output items
    are numbered in the order response.completed lists them: the reasoning, the message,
    then the function calls."""
    response_id = f"resp_{command_id}"
    item_id = f"item_{command_id}"
    reasoning_id = f"rs_{command_id}"
    seq = count(1)

    # response.created
    initial_response = ResponsesResponse(
        id=response_id,
        model=model,
        status="in_progress",
        output=[],
        output_text="",
    )
    created_event = ResponseCreatedEvent(
        sequence_number=next(seq), response=initial_response
    )
    yield _format_sse(created_event)

    # response.in_progress
    in_progress_event = ResponseInProgressEvent(
        sequence_number=next(seq), response=initial_response
    )
    yield _format_sse(in_progress_event)

    accumulated_text = ""
    accumulated_thinking = ""
    # A reply's tool calls end it: they are sent after the message
    tool_calls: list[ToolCallItem] = []
    last_usage: Usage | None = None
    finish_reason: str | None = None
    next_output_index = 0

    # Track dynamic block creation
    reasoning_started = False
    reasoning_done = False
    reasoning_output_index = -1
    message_started = False
    message_output_index = -1

    def close_reasoning() -> list[str]:
        nonlocal reasoning_done
        reasoning_done = True
        summary = ResponseReasoningSummaryText(text=accumulated_thinking)
        return [
            _format_sse(
                ResponseReasoningSummaryTextDoneEvent(
                    sequence_number=next(seq),
                    item_id=reasoning_id,
                    output_index=reasoning_output_index,
                    summary_index=0,
                    text=accumulated_thinking,
                )
            ),
            _format_sse(
                ResponseReasoningSummaryPartDoneEvent(
                    sequence_number=next(seq),
                    item_id=reasoning_id,
                    output_index=reasoning_output_index,
                    summary_index=0,
                    part=summary,
                )
            ),
            _format_sse(
                ResponseOutputItemDoneEvent(
                    sequence_number=next(seq),
                    output_index=reasoning_output_index,
                    item=ResponseReasoningItem(id=reasoning_id, summary=[summary]),
                )
            ),
        ]

    def start_message() -> list[str]:
        nonlocal message_started, message_output_index, next_output_index
        message_started = True
        message_output_index = next_output_index
        next_output_index += 1
        return [
            _format_sse(
                ResponseOutputItemAddedEvent(
                    sequence_number=next(seq),
                    output_index=message_output_index,
                    item=ResponseMessageItem(
                        id=item_id,
                        content=[ResponseOutputText(text="")],
                        status="in_progress",
                    ),
                )
            ),
            _format_sse(
                ResponseContentPartAddedEvent(
                    sequence_number=next(seq),
                    item_id=item_id,
                    output_index=message_output_index,
                    content_index=0,
                    part=ResponseOutputText(text=""),
                )
            ),
        ]

    async for chunk in chunk_stream:
        if isinstance(chunk, PrefillProgressChunk):
            continue

        if isinstance(chunk, ErrorChunk):
            # The response fails with the error instead of completing
            failed_event = ResponseFailedEvent(
                sequence_number=next(seq),
                response=initial_response.model_copy(
                    update={
                        "status": "failed",
                        "output_text": accumulated_text,
                        "error": ResponseError(
                            code=chunk.code,
                            message=chunk.error_message,
                        ),
                    }
                ),
            )
            yield _format_sse(failed_event)
            return

        last_usage = chunk.usage or last_usage
        finish_reason = chunk.finish_reason or finish_reason

        if isinstance(chunk, ToolCallChunk):
            tool_calls.extend(chunk.tool_calls)
            continue

        if chunk.is_thinking and message_started:
            # Thinking after the message's text: the reasoning item before the message can
            # take no more deltas, so it is in response.completed's reasoning only
            accumulated_thinking += chunk.text
            continue

        if chunk.is_thinking:
            # Start reasoning block on first thinking token
            if not reasoning_started:
                reasoning_started = True
                reasoning_output_index = next_output_index
                next_output_index += 1

                # response.output_item.added for reasoning
                reasoning_item = ResponseReasoningItem(
                    id=reasoning_id,
                    summary=[],
                    status="in_progress",
                )
                rs_added = ResponseOutputItemAddedEvent(
                    sequence_number=next(seq),
                    output_index=reasoning_output_index,
                    item=reasoning_item,
                )
                yield _format_sse(rs_added)

                # response.reasoning_summary_part.added
                part_added = ResponseReasoningSummaryPartAddedEvent(
                    sequence_number=next(seq),
                    item_id=reasoning_id,
                    output_index=reasoning_output_index,
                    summary_index=0,
                    part=ResponseReasoningSummaryText(text=""),
                )
                yield _format_sse(part_added)

            accumulated_thinking += chunk.text

            # response.reasoning_summary_text.delta
            rs_delta = ResponseReasoningSummaryTextDeltaEvent(
                sequence_number=next(seq),
                item_id=reasoning_id,
                output_index=reasoning_output_index,
                summary_index=0,
                delta=chunk.text,
            )
            yield _format_sse(rs_delta)
            continue

        if reasoning_started and not reasoning_done:
            for event in close_reasoning():
                yield event

        # Start message block on first text token
        if not message_started:
            for event in start_message():
                yield event

        accumulated_text += chunk.text

        # response.output_text.delta
        delta_event = ResponseTextDeltaEvent(
            sequence_number=next(seq),
            item_id=item_id,
            output_index=message_output_index,
            content_index=0,
            delta=chunk.text,
        )
        yield _format_sse(delta_event)

    # Close reasoning block if it was never followed by text
    if reasoning_started and not reasoning_done:
        for event in close_reasoning():
            yield event

    # If no message block was started, create one now (empty text)
    if not message_started:
        for event in start_message():
            yield event

    status, incomplete_details = _status(finish_reason)

    # response.output_text.done
    text_done = ResponseTextDoneEvent(
        sequence_number=next(seq),
        item_id=item_id,
        output_index=message_output_index,
        content_index=0,
        text=accumulated_text,
    )
    yield _format_sse(text_done)

    # response.content_part.done
    final_part = ResponseOutputText(text=accumulated_text)
    part_done = ResponseContentPartDoneEvent(
        sequence_number=next(seq),
        item_id=item_id,
        output_index=message_output_index,
        content_index=0,
        part=final_part,
    )
    yield _format_sse(part_done)

    # response.output_item.done
    final_message_item = ResponseMessageItem(
        id=item_id,
        content=[ResponseOutputText(text=accumulated_text)],
        status=status,
    )
    item_done = ResponseOutputItemDoneEvent(
        sequence_number=next(seq),
        output_index=message_output_index,
        item=final_message_item,
    )
    yield _format_sse(item_done)

    function_call_items: list[ResponseFunctionCallItem] = []
    for tool in tool_calls:
        fc_done_item = _function_call_item(tool)
        fc_index = next_output_index
        next_output_index += 1

        # response.output_item.added for function_call
        fc_added = ResponseOutputItemAddedEvent(
            sequence_number=next(seq),
            output_index=fc_index,
            item=fc_done_item.model_copy(
                update={"arguments": "", "status": "in_progress"}
            ),
        )
        yield _format_sse(fc_added)

        # response.function_call_arguments.delta
        args_delta = ResponseFunctionCallArgumentsDeltaEvent(
            sequence_number=next(seq),
            item_id=fc_done_item.id,
            output_index=fc_index,
            delta=tool.arguments,
        )
        yield _format_sse(args_delta)

        # response.function_call_arguments.done
        args_done = ResponseFunctionCallArgumentsDoneEvent(
            sequence_number=next(seq),
            item_id=fc_done_item.id,
            output_index=fc_index,
            name=tool.name,
            arguments=tool.arguments,
        )
        yield _format_sse(args_done)

        # response.output_item.done
        fc_item_done = ResponseOutputItemDoneEvent(
            sequence_number=next(seq),
            output_index=fc_index,
            item=fc_done_item,
        )
        yield _format_sse(fc_item_done)
        function_call_items.append(fc_done_item)

    # Create usage from usage data if available
    usage = _build_response_usage(last_usage) if last_usage is not None else None

    # response.completed
    output: list[ResponseItem] = []
    if reasoning_started:
        output.append(
            ResponseReasoningItem(
                id=reasoning_id,
                summary=[ResponseReasoningSummaryText(text=accumulated_thinking)],
            )
        )
    output.append(final_message_item)
    output.extend(function_call_items)
    final_response = ResponsesResponse(
        id=response_id,
        model=model,
        status=status,
        incomplete_details=incomplete_details,
        output=output,
        output_text=accumulated_text,
        usage=usage,
    )
    completed_event = ResponseCompletedEvent(
        sequence_number=next(seq), response=final_response
    )
    yield _format_sse(completed_event)
