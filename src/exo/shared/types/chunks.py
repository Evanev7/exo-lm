from typing import Annotated, Literal

from exo.api.types import (
    GenerationStats,
    ToolCallItem,
    TopLogprobItem,
    Usage,
)
from exo.shared.types.common import ModelId
from exo.utils.pydantic_ext import ByTag, TaggedModel


class BaseChunk(TaggedModel):
    model: ModelId


class TokenChunk(BaseChunk):
    text: str
    token_id: int
    usage: Usage | None
    finish_reason: Literal["stop", "length", "content_filter"] | None = None
    stats: GenerationStats | None = None
    logprob: float | None = None
    top_logprobs: list[TopLogprobItem] | None = None
    is_thinking: bool = False


class ErrorChunk(BaseChunk):
    # One short sentence for the user (see exo.shared.request_errors); details go to the logs
    error_message: str
    finish_reason: Literal["error"] = "error"


class ToolCallChunk(BaseChunk):
    tool_calls: list[ToolCallItem]
    usage: Usage | None
    finish_reason: Literal["tool_calls"] = "tool_calls"
    stats: GenerationStats | None = None


class PrefillProgressChunk(BaseChunk):
    """Data class for prefill progress events during streaming."""

    processed_tokens: int
    total_tokens: int


StatusChunk = PrefillProgressChunk
GenerationChunk = TokenChunk | ToolCallChunk | ErrorChunk
# Validated by tag (see ByTag): every token of a reply is one
Chunk = Annotated[StatusChunk | GenerationChunk, ByTag()]
