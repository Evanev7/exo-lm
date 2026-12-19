"""What the model's thread hands the API for a request: the pieces of its reply."""

from dataclasses import dataclass
from typing import Literal

from exo.api.types import GenerationStats, ToolCallItem, TopLogprobItem, Usage
from exo.shared.types.common import ModelId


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


@dataclass(frozen=True, kw_only=True)
class ErrorChunk:
    model: ModelId
    # One short sentence for the user (see exo.shared.request_errors); details go to the logs
    error_message: str
    finish_reason: Literal["error"] = "error"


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
    processed_tokens: int
    total_tokens: int


# The chunks of a reply; the last has a finish_reason
GenerationChunk = TokenChunk | ToolCallChunk | ErrorChunk
Chunk = PrefillProgressChunk | GenerationChunk
