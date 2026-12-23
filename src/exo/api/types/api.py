import json
import time
from typing import Any, Literal, cast
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel, Field

from exo.types.common import CommandId, ModelId
from exo.types.text_generation import ReasoningEffort

FinishReason = Literal[
    "stop", "length", "tool_calls", "content_filter", "function_call", "error"
]


class ErrorInfo(BaseModel):
    message: str
    type: str
    param: str | None = None
    # The HTTP status, or for a generation that failed, a stable code saying why (as
    # OpenAI's "context_length_exceeded"): see GenerationErrorCode
    code: int | str


class ErrorResponse(BaseModel):
    error: ErrorInfo


class ModelListModel(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "exo-lm"
    # openwebui fields
    hugging_face_id: str = Field(default="")
    name: str = Field(default="")
    context_length: int = Field(default=0)
    storage_size_megabytes: int = Field(default=0)
    capabilities: list[str] = Field(default_factory=list)


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelListModel]


class ChatCompletionMessageText(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImageUrlObject(BaseModel):
    url: str
    # OpenAI's hint of how closely to look: accepted, and not used
    detail: str | None = None


class ChatCompletionMessageImage(BaseModel):
    type: Literal["image_url"]
    # A base64 data URL: the server fetches nothing
    image_url: ImageUrlObject | str

    @property
    def url(self) -> str:
        image_url = self.image_url
        return image_url if isinstance(image_url, str) else image_url.url


class ToolCallItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    arguments: str

    def arguments_object(self) -> dict[str, Any]:
        """The arguments as a JSON object, for the APIs that send them as one: {} if the
        model's text isn't one."""
        try:
            arguments = cast(object, json.loads(self.arguments))
        except json.JSONDecodeError:
            arguments = None
        if not isinstance(arguments, dict):
            logger.warning(
                f"The arguments of a call to {self.name!r} are not a JSON object: sent as {{}}"
            )
            return {}
        return cast(dict[str, Any], arguments)


class ToolCall(BaseModel):
    id: str
    index: int | None = None
    type: Literal["function"] = "function"
    function: ToolCallItem


class ChatCompletionMessage(BaseModel):
    role: Literal["system", "user", "assistant", "developer", "tool", "function"]
    # Text and images: a part of any other type fails validation
    content: (
        str
        | ChatCompletionMessageText
        | list[ChatCompletionMessageText | ChatCompletionMessageImage]
        | None
    ) = None
    reasoning_content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    function_call: dict[str, Any] | None = None


class TopLogprobItem(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None
    # Not in the chat API's answer: for the completions API's return_tokens_as_token_ids
    token_id: int | None = Field(default=None, exclude=True)


class LogprobsContentItem(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[TopLogprobItem]


class Logprobs(BaseModel):
    content: list[LogprobsContentItem] | None = None


class PromptTokensDetails(BaseModel):
    cached_tokens: int = 0
    audio_tokens: int = 0


class CompletionTokensDetails(BaseModel):
    reasoning_tokens: int = 0
    audio_tokens: int = 0
    accepted_prediction_tokens: int = 0
    rejected_prediction_tokens: int = 0


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: PromptTokensDetails
    completion_tokens_details: CompletionTokensDetails


class StreamingChoiceResponse(BaseModel):
    index: int
    delta: ChatCompletionMessage
    logprobs: Logprobs | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionMessage
    logprobs: Logprobs | None = None
    finish_reason: FinishReason | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice | StreamingChoiceResponse]
    usage: Usage | None = None


class GenerationStats(BaseModel):
    prompt_tps: float
    generation_tps: float
    prompt_tokens: int
    generation_tokens: int
    # Bytes
    peak_memory_usage: int
    prefix_cache_hit: Literal["none", "partial", "exact"] = "none"


class BenchChatCompletionResponse(ChatCompletionResponse):
    generation_stats: GenerationStats | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: ModelId
    frequency_penalty: float | None = None
    messages: list[ChatCompletionMessage]
    logit_bias: dict[str, int] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    max_tokens: int | None = None
    # What OpenAI now calls max_tokens; it wins where both are given
    max_completion_tokens: int | None = None
    n: int | None = None
    presence_penalty: float | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    tools: list[dict[str, Any]] | None = None
    reasoning_effort: ReasoningEffort | None = None
    enable_thinking: bool | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    repetition_context_size: int | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    user: str | None = None


class BenchChatCompletionRequest(ChatCompletionRequest):
    use_prefix_cache: bool = False


class CancelCommandResponse(BaseModel):
    message: str
    command_id: CommandId
