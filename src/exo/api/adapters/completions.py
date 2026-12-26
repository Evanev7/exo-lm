"""The completions API (OpenAI's legacy /v1/completions, as vLLM serves it) adapter: a prompt
taken as it is, with no chat template, and what the model makes of it.

Its use here is to compare exo-lm with another server running the same weights: both are sent
the same token ids, and both report, at every position of the prompt, how likely the model
found the token there (prompt_logprobs). That checks every position of a long prompt, where
comparing generated text would check only up to the first token where the two differ.
"""

import time
from collections.abc import AsyncGenerator
from http import HTTPStatus

from fastapi import HTTPException

from exo.api.collected_response import GenerationFailedError, request_error
from exo.api.types import ErrorInfo, ErrorResponse, FinishReason, Usage
from exo.api.types.completions import (
    DEFAULT_MAX_TOKENS,
    MAX_LOGPROBS,
    CompletionChoice,
    CompletionLogprobs,
    CompletionRequest,
    CompletionResponse,
    PromptLogprob,
)
from exo.types.chunks import ErrorChunk, PrefillProgressChunk, TokenChunk, ToolCallChunk
from exo.types.common import CommandId
from exo.types.prompt_logprobs import PromptPositionLogprobs, TokenLogprob
from exo.types.text_generation import TextGenerationTaskParams

# What vLLM reports for a log-probability of minus infinity, which JSON can't hold
_LOWEST_LOGPROB = -9999.0


def _refuse(detail: str) -> HTTPException:
    return HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=detail)


def _check_logprobs(name: str, value: int | None) -> None:
    if value is None:
        return
    if value == -1:
        # vLLM's -1 is the whole vocabulary
        raise _refuse(
            f"{name} must be between 0 and {MAX_LOGPROBS}: this server does not report "
            "the whole vocabulary (-1)"
        )
    if not 0 <= value <= MAX_LOGPROBS:
        raise _refuse(f"{name} must be between 0 and {MAX_LOGPROBS}")


def completion_request_to_text_generation(
    request: CompletionRequest,
) -> TextGenerationTaskParams:
    """The request as the engine runs it; raises a 400 for what this server doesn't do, and
    for what vLLM refuses too."""
    if request.n != 1:
        raise _refuse("This server makes one choice per request: n must be 1")
    if request.echo:
        raise _refuse("echo is not supported: ask for prompt_logprobs instead")
    if request.suffix is not None:
        raise _refuse("suffix is not supported")
    if request.response_format and request.response_format.get("type") != "text":
        raise _refuse(
            "This server does not constrain a reply's format: response_format must be text"
        )
    if request.logit_bias:
        raise _refuse("logit_bias is not supported")
    if isinstance(request.prompt, list) and not request.prompt:
        raise _refuse("The prompt has no tokens")
    if request.max_tokens is not None and request.max_tokens < 0:
        raise _refuse("max_tokens must be at least 0")
    _check_logprobs("logprobs", request.logprobs)
    _check_logprobs("prompt_logprobs", request.prompt_logprobs)
    if request.stream and request.prompt_logprobs is not None:
        # As vLLM, which reports them only once the whole reply is done
        raise _refuse("prompt_logprobs are not available when stream is true")
    if request.stream_options is not None and not request.stream:
        raise _refuse("stream_options can only be given when stream is true")

    return TextGenerationTaskParams(
        model=request.model,
        # No chat: the prompt is all there is
        input=[],
        prompt=request.prompt,
        max_output_tokens=request.max_tokens
        if request.max_tokens is not None
        else DEFAULT_MAX_TOKENS,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        min_p=request.min_p,
        seed=request.seed,
        stop=request.stop,
        stream=request.stream,
        logprobs=request.logprobs is not None,
        top_logprobs=request.logprobs,
        prompt_logprobs=request.prompt_logprobs,
        repetition_penalty=request.repetition_penalty,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
    )


def _prompt_logprob(token: TokenLogprob) -> PromptLogprob:
    return PromptLogprob(
        logprob=token.logprob, rank=token.rank, decoded_token=token.text
    )


def prompt_logprobs_response(
    rows: list[PromptPositionLogprobs],
) -> list[dict[int, PromptLogprob] | None]:
    """The prompt's log-probabilities as vLLM reports them: None for the first position,
    then by token id the prompt's own token and the likeliest. The prompt's token comes
    first; when it is among the likeliest it is there once, with its place among them as its
    rank, as vLLM's dict ends up holding it."""
    positions: list[dict[int, PromptLogprob] | None] = [None]
    for row in rows:
        position = {row.token.token_id: _prompt_logprob(row.token)}
        for top in row.top:
            position[top.token_id] = _prompt_logprob(top)
        positions.append(position)
    return positions


class _GeneratedLogprobs:
    """The generated tokens' log-probabilities, gathered into OpenAI's legacy shape as vLLM
    does: a token's text is the text it added to the reply, or with `tokens_as_ids` its id,
    as "token_id:N". The offsets are into the text either way."""

    def __init__(self, *, tokens_as_ids: bool = False) -> None:
        self.logprobs = CompletionLogprobs(
            text_offset=[], token_logprobs=[], tokens=[], top_logprobs=[]
        )
        self._offset = 0
        self._tokens_as_ids = tokens_as_ids

    def _name(self, text: str, token_id: int | None) -> str:
        if self._tokens_as_ids and token_id is not None:
            return f"token_id:{token_id}"
        return text

    def add(self, chunk: TokenChunk) -> None:
        if chunk.logprob is None:
            return
        logprob = max(chunk.logprob, _LOWEST_LOGPROB)
        token = self._name(chunk.text, chunk.token_id)
        # The token itself first, then the likeliest; one entry per name, the highest kept
        top = {token: logprob}
        for item in chunk.top_logprobs or []:
            name = self._name(item.token, item.token_id)
            item_logprob = max(item.logprob, _LOWEST_LOGPROB)
            if name not in top or item_logprob > top[name]:
                top[name] = item_logprob
        self.logprobs.text_offset.append(self._offset)
        self.logprobs.token_logprobs.append(logprob)
        self.logprobs.tokens.append(token)
        self.logprobs.top_logprobs.append(top)
        self._offset += len(chunk.text)


def _error_event(chunk: ErrorChunk) -> str:
    error = ErrorResponse(
        error=request_error(chunk.error)
        or ErrorInfo(
            message=chunk.error_message, type="InternalServerError", code=chunk.code
        )
    )
    return f"data: {error.model_dump_json(exclude_none=True)}\n\n"


async def generate_completion_stream(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk
    ],
    *,
    include_usage: bool = False,
    tokens_as_ids: bool = False,
) -> AsyncGenerator[str]:
    """The reply as server-sent events, a text_completion chunk a token, for the model as
    the request named it. As the chat completions stream: the usage is on the chunk with the
    finish_reason, and with `include_usage` also on a last chunk of its own."""
    async for chunk in chunk_stream:
        match chunk:
            case PrefillProgressChunk() | ToolCallChunk():
                # A completion's text is not parsed for tool calls: there are none
                continue
            case ErrorChunk():
                yield _error_event(chunk)
                yield "data: [DONE]\n\n"
                return
            case TokenChunk():
                logprobs: CompletionLogprobs | None = None
                if chunk.logprob is not None:
                    generated = _GeneratedLogprobs(tokens_as_ids=tokens_as_ids)
                    generated.add(chunk)
                    logprobs = generated.logprobs
                finished = chunk.finish_reason is not None
                response = CompletionResponse(
                    id=command_id,
                    created=int(time.time()),
                    model=model,
                    choices=[
                        CompletionChoice(
                            index=0,
                            text=chunk.text,
                            logprobs=logprobs,
                            finish_reason=chunk.finish_reason,
                        )
                    ],
                    usage=chunk.usage if finished else None,
                )
                yield f"data: {response.model_dump_json(exclude_none=True)}\n\n"
                if finished:
                    if include_usage and chunk.usage is not None:
                        usage_only = CompletionResponse(
                            id=command_id,
                            created=int(time.time()),
                            model=model,
                            choices=[],
                            usage=chunk.usage,
                        )
                        yield f"data: {usage_only.model_dump_json(exclude_none=True)}\n\n"
                    yield "data: [DONE]\n\n"
                    return


async def collect_completion_response(
    command_id: CommandId,
    model: str,
    chunk_stream: AsyncGenerator[
        PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk
    ],
    *,
    wants_logprobs: bool,
    tokens_as_ids: bool = False,
) -> AsyncGenerator[str]:
    """The whole reply as one CompletionResponse, for a CollectedResponse: raises
    GenerationFailedError if the generation fails."""
    text_parts: list[str] = []
    generated = _GeneratedLogprobs(tokens_as_ids=tokens_as_ids)
    prompt_logprobs: list[PromptPositionLogprobs] | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None

    async for chunk in chunk_stream:
        match chunk:
            case PrefillProgressChunk() | ToolCallChunk():
                continue
            case ErrorChunk():
                raise GenerationFailedError(chunk.error)
            case TokenChunk():
                text_parts.append(chunk.text)
                generated.add(chunk)
                if chunk.prompt_logprobs is not None:
                    prompt_logprobs = chunk.prompt_logprobs
                usage = chunk.usage or usage
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason

    yield CompletionResponse(
        id=command_id,
        created=int(time.time()),
        model=model,
        choices=[
            CompletionChoice(
                index=0,
                text="".join(text_parts),
                logprobs=generated.logprobs if wants_logprobs else None,
                finish_reason=finish_reason,
                prompt_logprobs=None
                if prompt_logprobs is None
                else prompt_logprobs_response(prompt_logprobs),
            )
        ],
        usage=usage,
    ).model_dump_json()
