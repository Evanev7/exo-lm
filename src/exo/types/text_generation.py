"""Canonical internal type for text generation task parameters.

All external API formats (Chat Completions, Claude Messages, OpenAI Responses, Ollama)
are converted to TextGenerationTaskParams at the API boundary via adapters.
"""

from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, WrapValidator

from exo.types.common import ModelId, TruncatingString

if TYPE_CHECKING:
    from exo.types.model import SamplingDefaults

MessageRole = Literal["user", "assistant", "system", "developer", "tool"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]


def resolve_reasoning_params(
    reasoning_effort: ReasoningEffort | None,
    enable_thinking: bool | None,
) -> tuple[ReasoningEffort | None, bool | None]:
    """
    enable_thinking=True  -> reasoning_effort stays unset (the model's default)
    enable_thinking=False -> reasoning_effort="none"
    reasoning_effort="none" -> enable_thinking=False
    reasoning_effort=<anything else> -> enable_thinking=True
    """
    resolved_effort: ReasoningEffort | None = reasoning_effort
    resolved_thinking: bool | None = enable_thinking

    if reasoning_effort is None and enable_thinking is False:
        resolved_effort = "none"

    if enable_thinking is None and reasoning_effort is not None:
        resolved_thinking = reasoning_effort != "none"

    return resolved_effort, resolved_thinking


class InputMessageContent(TruncatingString):
    truncate_length = 100


class ImageUrl(TruncatingString):
    """An image as it came: a base64 data URL, megabytes long, of which a log shows the
    start."""

    truncate_length = 48


class InputMessage(BaseModel, frozen=True):
    """Internal message for text generation pipelines."""

    role: MessageRole
    content: InputMessageContent


def _wrap_chat_value(x: Any) -> Any:
    if isinstance(x, InputMessageContent):
        return x
    if isinstance(x, str):
        return InputMessageContent(x)
    if isinstance(x, dict):
        return {k: _wrap_chat_value(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_wrap_chat_value(i) for i in x]
    return x


type ChatTemplateValue = Annotated[
    InputMessageContent
    | dict[str, ChatTemplateValue]
    | list[ChatTemplateValue]
    | str
    | int
    | float
    | MessageRole
    | bool,
    WrapValidator(lambda a, b: b(_wrap_chat_value(a))),
]


class TextGenerationTaskParams(BaseModel, frozen=True):
    """Canonical internal task params for text generation.

    Every API adapter converts its wire type into this before handing
    off to the engine.
    """

    model: ModelId
    input: list[InputMessage]
    instructions: InputMessageContent | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    bench: bool = False
    use_prefix_cache: bool = False
    top_k: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    chat_template_messages: list[dict[str, ChatTemplateValue]] | None = None
    # The images of the messages, as the base64 data URLs they came as, in the order
    # their parts are in chat_template_messages (each an `{"type": "image"}` part of a
    # message's content, for the model's chat template to write its placeholder for)
    images: list[ImageUrl] | None = None
    reasoning_effort: ReasoningEffort | None = None
    enable_thinking: bool | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    repetition_context_size: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    # A prompt taken as it is, with no chat template (the completions API): text, which is
    # tokenized as the tokenizer does by default, or the token ids themselves. With one,
    # `input` and everything else that would go into a chat template is not read, the text
    # the model generates is not parsed (no thinking, no tool calls), and a
    # max_output_tokens of 0 asks for the prompt to be scored and nothing generated.
    prompt: str | list[int] | None = None
    # How many of the likeliest tokens to report at each position of the prompt, with the
    # prompt's own token there (vLLM's prompt_logprobs)
    prompt_logprobs: int | None = None

    def with_sampling_defaults(
        self, defaults: "SamplingDefaults"
    ) -> "TextGenerationTaskParams":
        """This request, with the server's value for each sampling parameter it doesn't set"""
        updates = {
            name: value
            for name, value in defaults.model_dump().items()
            if value is not None and getattr(self, name) is None
        }
        return self.model_copy(update=updates) if updates else self
