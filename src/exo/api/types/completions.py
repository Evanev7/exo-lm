"""The completions API's wire types: OpenAI's legacy /v1/completions, as vLLM serves it.

A request is the part of vLLM's CompletionRequest this server runs, with vLLM's own extension
prompt_logprobs, so that one request can be sent to exo-lm and to a vLLM-compatible server
alike and their answers compared. The shapes follow vLLM v0.35.0's
vllm/entrypoints/openai/completion/protocol.py; for the canonical internal task params type
see ``exo.types.text_generation.TextGenerationTaskParams``.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from exo.api.types.api import FinishReason, StreamOptions, Usage
from exo.types.common import ModelId

# vLLM's default, which OpenAI's was too
DEFAULT_MAX_TOKENS = 16
# The most likeliest tokens a position reports, for generated tokens and the prompt's
# alike: vLLM's default max_logprobs, and the most the decode batch keeps (decode_batch._TOP_K)
MAX_LOGPROBS = 20


class CompletionRequest(BaseModel):
    model: ModelId
    # One prompt: text, or its token ids. (vLLM also takes a list of prompts, one choice each.)
    prompt: str | list[Annotated[int, Field(ge=0)]]
    # 0 scores the prompt and generates nothing: vLLM refuses it unless the request echoes
    # the prompt, so a request meant for both servers asks for at least one token
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    # How many of the likeliest tokens to report with each generated one
    logprobs: int | None = None
    # How many of the likeliest tokens to report at each position of the prompt, with the
    # prompt's own token there
    prompt_logprobs: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    # vLLM's: the generated tokens' logprobs name each token "token_id:N", not by its text,
    # which two tokens can share
    return_tokens_as_token_ids: bool = False
    # Taken so that they can be refused for what they ask, not dropped
    n: int = 1
    echo: bool | None = False
    suffix: str | None = None
    response_format: dict[str, Any] | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None


class CompletionLogprobs(BaseModel):
    """The generated tokens' log-probabilities, in OpenAI's legacy shape: one entry a token"""

    # Where each token's text starts in the choice's text
    text_offset: list[int]
    token_logprobs: list[float | None]
    tokens: list[str]
    # Each token's text and the likeliest tokens', with their log-probabilities. Tokens with
    # the same text share an entry, which keeps the highest.
    top_logprobs: list[dict[str, float] | None]


class PromptLogprob(BaseModel):
    """A token at a position of the prompt, as vLLM's Logprob"""

    logprob: float
    # Its place among the whole vocabulary at the position, from 1 for the likeliest
    rank: int
    decoded_token: str


class CompletionChoice(BaseModel):
    index: int
    text: str
    logprobs: CompletionLogprobs | None = None
    finish_reason: FinishReason | None = None
    # One entry per position of the prompt: None for the first, which nothing predicts; then,
    # by token id, the prompt's own token there and the likeliest tokens
    prompt_logprobs: list[dict[int, PromptLogprob] | None] | None = None


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: Usage | None = None
