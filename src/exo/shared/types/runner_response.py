from exo.api.types import (
    FinishReason,
    GenerationStats,
    ToolCallItem,
    TopLogprobItem,
    Usage,
)
from exo.utils.pydantic_ext import TaggedModel


class BaseRunnerResponse(TaggedModel):
    pass


class GenerationResponse(BaseRunnerResponse):
    text: str
    token: int
    logprob: float | None = None
    top_logprobs: list[TopLogprobItem] | None = None
    finish_reason: FinishReason | None = None
    stats: GenerationStats | None = None
    usage: Usage | None
    is_thinking: bool = False


class ToolCallResponse(BaseRunnerResponse):
    tool_calls: list[ToolCallItem]
    usage: Usage | None
    stats: GenerationStats | None = None


class FinishedResponse(BaseRunnerResponse):
    pass


class ModelLoadingResponse(BaseRunnerResponse):
    layers_loaded: int
    total: int


class CancelledResponse(BaseRunnerResponse):
    pass
