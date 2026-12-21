"""What the model produces before it is a chunk of a reply: each token as generated, which the
output parsers (thinking, tool calls) turn into chunks."""

from dataclasses import dataclass, replace
from typing import Any, Self

from exo.api.types import (
    FinishReason,
    GenerationStats,
    ToolCallItem,
    TopLogprobItem,
    Usage,
)
from exo.types.prompt_logprobs import PromptPositionLogprobs


@dataclass(frozen=True, kw_only=True)
class _Response:
    def model_copy(self, *, update: dict[str, Any]) -> Self:
        """This response with some fields changed. Named as pydantic names it, which is what
        the model families' parsers call."""
        return replace(self, **update)


# The token of a reply that ends without generating one (a completion of max_tokens 0)
NO_TOKEN = -1


@dataclass(frozen=True, kw_only=True)
class GenerationResponse(_Response):
    text: str
    # The token generated; NO_TOKEN for none
    token: int
    logprob: float | None = None
    top_logprobs: list[TopLogprobItem] | None = None
    finish_reason: FinishReason | None = None
    stats: GenerationStats | None = None
    usage: Usage | None
    is_thinking: bool = False
    # On a request's first response, if it asked for them: one per position of its prompt
    # after the first
    prompt_logprobs: list[PromptPositionLogprobs] | None = None


@dataclass(frozen=True, kw_only=True)
class ToolCallResponse(_Response):
    tool_calls: list[ToolCallItem]
    usage: Usage | None
    stats: GenerationStats | None = None

    def __post_init__(self) -> None:
        # Its own list: the parsers go on to clear and refill the one they pass in
        object.__setattr__(self, "tool_calls", list(self.tool_calls))


@dataclass(frozen=True, kw_only=True)
class ModelLoadingResponse:
    layers_loaded: int
    total: int
