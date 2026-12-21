"""What the model's thread hands the API for a request: the pieces of its reply."""

from dataclasses import dataclass
from typing import Literal

from exo import request_errors
from exo.api.types import GenerationStats, ToolCallItem, TopLogprobItem, Usage
from exo.request_errors import GenerationErrorCode, RequestError
from exo.types.common import ModelId
from exo.types.prompt_logprobs import PromptPositionLogprobs


@dataclass(frozen=True, kw_only=True)
class TokenChunk:
    model: ModelId
    text: str
    token_id: int
    usage: Usage | None
    finish_reason: Literal["stop", "length", "content_filter"] | None = None
    stats: GenerationStats | None = None
    logprob: float | None = None
    top_logprobs: list[TopLogprobItem] | None = None
    is_thinking: bool = False
    # On the first chunk of a reply whose request asked for them (see GenerationResponse)
    prompt_logprobs: list[PromptPositionLogprobs] | None = None


@dataclass(frozen=True, kw_only=True)
class ErrorChunk:
    model: ModelId
    error: RequestError
    finish_reason: Literal["error"] = "error"

    @property
    def error_message(self) -> str:
        """One short sentence for the user; details go to the logs"""
        return request_errors.message(self.error)

    @property
    def code(self) -> GenerationErrorCode:
        return request_errors.code(self.error)


@dataclass(frozen=True, kw_only=True)
class ToolCallChunk:
    model: ModelId
    tool_calls: list[ToolCallItem]
    usage: Usage | None
    finish_reason: Literal["tool_calls"] = "tool_calls"
    stats: GenerationStats | None = None


@dataclass(frozen=True, kw_only=True)
class PrefillProgressChunk:
    """How far the model is through reading a request's prompt"""

    model: ModelId
    # Of the total_tokens to prefill, processed_tokens are done
    processed_tokens: int
    total_tokens: int
    # Tokens before those, which the prefix cache already held
    cached_tokens: int = 0


# The chunks of a reply; the last has a finish_reason
GenerationChunk = TokenChunk | ToolCallChunk | ErrorChunk
Chunk = PrefillProgressChunk | GenerationChunk
