"""The HTTP API of one served model: OpenAI Chat Completions, Completions and Responses,
Claude Messages and Ollama, each an adapter (exo.api.adapters) over the same stream of chunks
from the model.
"""

import secrets
import time
from collections.abc import AsyncGenerator
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from exo.api.adapters.chat_completions import (
    chat_request_to_text_generation,
    collect_chat_response,
    generate_chat_stream,
)
from exo.api.adapters.claude import (
    claude_request_to_text_generation,
    collect_claude_response,
    generate_claude_stream,
)
from exo.api.adapters.completions import (
    collect_completion_response,
    completion_request_to_text_generation,
    generate_completion_stream,
)
from exo.api.adapters.ollama import (
    collect_ollama_chat_response,
    collect_ollama_generate_response,
    generate_ollama_chat_stream,
    generate_ollama_generate_stream,
    ollama_generate_request_to_text_generation,
    ollama_request_to_text_generation,
)
from exo.api.adapters.responses import (
    collect_responses_response,
    generate_responses_stream,
    responses_request_to_text_generation,
)
from exo.api.collected_response import CollectedResponse, GenerationFailedError
from exo.api.keepalive import with_sse_keepalive
from exo.api.streams import Streams, TokenStream
from exo.api.types import (
    BenchChatCompletionRequest,
    BenchChatCompletionResponse,
    CancelCommandResponse,
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ErrorInfo,
    ErrorResponse,
    FinishReason,
    GenerationStats,
    ModelList,
    ModelListModel,
    ToolCall,
)
from exo.api.types.claude_api import ClaudeMessagesRequest
from exo.api.types.completions import CompletionRequest
from exo.api.types.ollama_api import (
    OllamaCapability,
    OllamaChatRequest,
    OllamaGenerateRequest,
    OllamaModelDetails,
    OllamaModelTag,
    OllamaPsModel,
    OllamaPsResponse,
    OllamaShowRequest,
    OllamaShowResponse,
    OllamaTagsResponse,
)
from exo.api.types.openai_responses import ResponsesRequest
from exo.request_errors import message
from exo.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.types.common import CommandId
from exo.types.model import ModelSpec
from exo.types.text_generation import TextGenerationTaskParams

_STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "close",
    "X-Accel-Buffering": "no",
}


# What answers without the key: whether the model is up says nothing of what it is or does
_OPEN_PATHS = frozenset({"/health"})


class RequireApiKey:
    """Refuses a request that doesn't carry the key, as `Authorization: Bearer KEY` (OpenAI's
    clients) or `x-api-key: KEY` (Claude's). A CORS preflight carries neither, and passes."""

    def __init__(self, app: ASGIApp, api_key: str) -> None:
        self.app = app
        self.expected = (f"Bearer {api_key}".encode(), api_key.encode())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] == "OPTIONS"
            or scope["path"] in _OPEN_PATHS
        ):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        given = (
            headers.get("authorization", "").encode(),
            headers.get("x-api-key", "").encode(),
        )
        # Both are compared, whichever was sent, in the time it takes to compare either
        matches = [
            secrets.compare_digest(one, expected)
            for one, expected in zip(given, self.expected, strict=True)
        ]
        if any(matches):
            await self.app(scope, receive, send)
            return
        status = HTTPStatus.UNAUTHORIZED
        error = ErrorResponse(
            error=ErrorInfo(
                message="This server needs its API key: Authorization: Bearer KEY, or x-api-key: KEY",
                type=status.phrase,
                code=status,
            )
        )
        response = JSONResponse(
            error.model_dump(),
            status_code=status,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)


def create_app(
    streams: Streams,
    spec: ModelSpec,
    served_names: list[str],
    *,
    context_length: int,
    takes_images: bool = False,
    api_key: str | None = None,
) -> FastAPI:
    """The API for the model `spec`, which requests name by any of `served_names`, and which
    answers only requests that carry `api_key`, if there is one. `takes_images` is whether
    the loaded model does, which the model lists say (a request with images is refused by
    the model's rank otherwise)."""
    app = FastAPI(title="exo")
    # Added before CORS, so inside it: a refusal has the CORS headers a browser needs to read it
    if api_key is not None:
        app.add_middleware(RequireApiKey, api_key=api_key)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    name = served_names[0]

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        error = ErrorResponse(
            error=ErrorInfo(
                message=str(exc.detail),
                type=HTTPStatus(exc.status_code).phrase,
                code=exc.status_code,
            )
        )
        return JSONResponse(
            error.model_dump(), status_code=exc.status_code, headers=exc.headers
        )

    def start(task_params: TextGenerationTaskParams) -> TokenStream:
        if task_params.model not in served_names:
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND,
                detail=f"No model {str(task_params.model)!r} here: this server serves {name!r}",
            )
        if streams.failure is not None:
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                detail=message(streams.failure),
            )
        return streams.start(
            task_params.model_copy(
                update={"model": spec.model_id}
            ).with_sampling_defaults(spec.sampling_defaults)
        )

    def sse(body: AsyncGenerator[str]) -> StreamingResponse:
        return StreamingResponse(
            with_sse_keepalive(body),
            media_type="text/event-stream",
            headers=_STREAM_HEADERS,
        )

    def ndjson(body: AsyncGenerator[str]) -> StreamingResponse:
        return StreamingResponse(
            body, media_type="application/x-ndjson", headers=_STREAM_HEADERS
        )

    def collected(body: AsyncGenerator[str]) -> CollectedResponse:
        return CollectedResponse(body, media_type="application/json")

    # --- the server ---------------------------------------------------------------------------

    @app.get("/health")
    async def health() -> JSONResponse:
        """200 while the model takes requests (the server starts once it is loaded)"""
        if streams.failure is not None:
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                detail=message(streams.failure),
            )
        return JSONResponse({"status": "ok"})

    @app.get("/models")
    @app.get("/v1/models")
    async def list_models() -> ModelList:
        return ModelList(
            data=[
                ModelListModel(
                    id=served_name,
                    hugging_face_id=spec.model_id,
                    name=spec.model_id.short(),
                    context_length=context_length,
                    storage_size_megabytes=round(spec.storage_size / 1024**2),
                    capabilities=["text", "vision"] if takes_images else ["text"],
                )
                for served_name in served_names
            ]
        )

    @app.post("/v1/cancel/{command_id}")
    async def cancel(command_id: CommandId) -> CancelCommandResponse:
        if not streams.cancel(command_id):
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND,
                detail="Command not found or already completed",
            )
        return CancelCommandResponse(
            message="Command cancelled.", command_id=command_id
        )

    # --- OpenAI -------------------------------------------------------------------------------

    def include_usage(payload: ChatCompletionRequest | CompletionRequest) -> bool:
        return (
            payload.stream_options is not None and payload.stream_options.include_usage
        )

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        payload: ChatCompletionRequest,
    ) -> StreamingResponse | CollectedResponse:
        stream = start(chat_request_to_text_generation(payload))
        chunks = streams.chunks(stream)
        if payload.stream:
            return sse(
                generate_chat_stream(
                    stream.command_id,
                    payload.model,
                    chunks,
                    include_usage=include_usage(payload),
                )
            )
        return collected(
            collect_chat_response(stream.command_id, payload.model, chunks)
        )

    @app.post("/v1/completions", response_model=None)
    async def completions(
        payload: CompletionRequest,
    ) -> StreamingResponse | CollectedResponse:
        """A prompt completed as it is, with no chat template, and with prompt_logprobs
        scored at every position of the prompt (see exo.api.adapters.completions)"""
        stream = start(completion_request_to_text_generation(payload))
        chunks = streams.chunks(stream)
        if payload.stream:
            return sse(
                generate_completion_stream(
                    stream.command_id,
                    payload.model,
                    chunks,
                    include_usage=include_usage(payload),
                    tokens_as_ids=payload.return_tokens_as_token_ids,
                )
            )
        return collected(
            collect_completion_response(
                stream.command_id,
                payload.model,
                chunks,
                wants_logprobs=payload.logprobs is not None,
                tokens_as_ids=payload.return_tokens_as_token_ids,
            )
        )

    @app.post("/bench/chat/completions", response_model=None)
    async def bench_chat_completions(
        payload: BenchChatCompletionRequest,
    ) -> StreamingResponse | CollectedResponse:
        """A chat completion whose text isn't parsed (no tool calls, no thinking), answered
        with the generation's statistics"""
        task_params = chat_request_to_text_generation(payload)
        stream = start(
            task_params.model_copy(
                update={
                    "stream": False,
                    "bench": True,
                    "use_prefix_cache": payload.use_prefix_cache,
                }
            )
        )
        if payload.stream:
            return sse(
                generate_chat_stream(
                    stream.command_id,
                    payload.model,
                    streams.chunks(stream),
                    include_usage=include_usage(payload),
                )
            )
        return collected(collect_bench_response(stream, payload.model))

    async def collect_bench_response(
        stream: TokenStream, model: str
    ) -> AsyncGenerator[str]:
        """The whole reply as one BenchChatCompletionResponse, for a CollectedResponse:
        raises GenerationFailedError if the generation fails."""
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        finish_reason: FinishReason | None = None
        stats: GenerationStats | None = None

        async for chunk in streams.chunks(stream):
            if isinstance(chunk, PrefillProgressChunk):
                continue
            if isinstance(chunk, ErrorChunk):
                raise GenerationFailedError(chunk.error)
            if isinstance(chunk, TokenChunk):
                text_parts.append(chunk.text)
            if isinstance(chunk, ToolCallChunk):
                tool_calls.extend(
                    ToolCall(id=tool.id, index=i, function=tool)
                    for i, tool in enumerate(chunk.tool_calls)
                )
            stats = chunk.stats or stats
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason

        yield BenchChatCompletionResponse(
            id=stream.command_id,
            created=int(time.time()),
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content="".join(text_parts),
                        tool_calls=tool_calls or None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            generation_stats=stats,
        ).model_dump_json()

    @app.post("/v1/responses", response_model=None)
    async def openai_responses(
        payload: ResponsesRequest,
    ) -> StreamingResponse | CollectedResponse:
        stream = start(responses_request_to_text_generation(payload))
        chunks = streams.chunks(stream)
        if payload.stream:
            return sse(
                generate_responses_stream(stream.command_id, payload.model, chunks)
            )
        return collected(
            collect_responses_response(stream.command_id, payload.model, chunks)
        )

    # --- Claude -------------------------------------------------------------------------------

    @app.post("/v1/messages", response_model=None)
    async def claude_messages(
        payload: ClaudeMessagesRequest,
    ) -> StreamingResponse | CollectedResponse:
        stream = start(claude_request_to_text_generation(payload))
        chunks = streams.chunks(stream)
        if payload.stream:
            return sse(generate_claude_stream(stream.command_id, payload.model, chunks))
        return collected(
            collect_claude_response(stream.command_id, payload.model, chunks)
        )

    # --- Ollama: the request is read from the body whatever its Content-Type ---------------

    async def ollama_body[T: BaseModel](request: Request, model: type[T]) -> T:
        try:
            return model.model_validate_json(await request.body())
        except ValidationError as error:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST, detail=str(error)
            ) from error

    @app.post("/ollama/api/chat", response_model=None)
    @app.post("/ollama/api/api/chat", response_model=None)
    @app.post("/ollama/api/v1/chat", response_model=None)
    @app.post("/ollama/v1/chat/completions", response_model=None)
    async def ollama_chat(
        request: Request,
    ) -> StreamingResponse | CollectedResponse:
        payload = await ollama_body(request, OllamaChatRequest)
        stream = start(ollama_request_to_text_generation(payload))
        chunks = streams.chunks(stream)
        if payload.stream:
            return ndjson(generate_ollama_chat_stream(payload.model, chunks))
        return collected(collect_ollama_chat_response(payload.model, chunks))

    @app.post("/ollama/api/generate", response_model=None)
    async def ollama_generate(
        request: Request,
    ) -> StreamingResponse | CollectedResponse:
        payload = await ollama_body(request, OllamaGenerateRequest)
        stream = start(ollama_generate_request_to_text_generation(payload))
        chunks = streams.chunks(stream)
        if payload.stream:
            return ndjson(generate_ollama_generate_stream(payload.model, chunks))
        return collected(collect_ollama_generate_response(payload.model, chunks))

    @app.get("/ollama/api/tags")
    @app.get("/ollama/api/api/tags")
    @app.get("/ollama/api/v1/tags")
    async def ollama_tags() -> OllamaTagsResponse:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return OllamaTagsResponse(
            models=[
                OllamaModelTag(
                    name=served_name,
                    model=served_name,
                    modified_at=now,
                    size=spec.storage_size,
                    digest="sha256:000000000000",
                    details=OllamaModelDetails(),
                )
                for served_name in served_names
            ]
        )

    @app.post("/ollama/api/show")
    async def ollama_show(request: Request) -> OllamaShowResponse:
        payload = await ollama_body(request, OllamaShowRequest)
        model_name = payload.name or payload.model
        if not model_name:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST, detail="name or model is required"
            )
        if model_name not in served_names:
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND,
                detail=f"Model not found: {model_name}",
            )
        capabilities: list[OllamaCapability] = ["completion", "tools"]
        if takes_images:
            capabilities.append("vision")
        model_info: dict[str, Any] = {
            "general.architecture": "unknown",
            "general.basename": str(spec.model_id),
        }
        if context_length > 0:
            model_info["unknown.context_length"] = context_length
        return OllamaShowResponse(
            modelfile=f"FROM {spec.model_id}",
            template="{{ .Prompt }}",
            details=OllamaModelDetails(),
            model_info=model_info,
            capabilities=capabilities,
        )

    @app.get("/ollama/api/ps")
    async def ollama_ps() -> OllamaPsResponse:
        return OllamaPsResponse(
            models=[
                OllamaPsModel(name=served_name, model=served_name, size=0)
                for served_name in served_names
            ]
        )

    @app.head("/ollama/")
    @app.head("/ollama/api/version")
    @app.get("/ollama/api/version")
    async def ollama_version() -> dict[str, str]:
        return {"version": "1.0.0"}

    return app
