"""What the APIs take in a request and this server doesn't do is a 400, not dropped: a reply
that isn't the JSON it was asked for looks like the model's mistake."""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi import HTTPException

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.adapters.claude import claude_request_to_text_generation
from exo.api.adapters.completions import completion_request_to_text_generation
from exo.api.adapters.ollama import (
    ollama_generate_request_to_text_generation,
    ollama_request_to_text_generation,
)
from exo.api.adapters.responses import responses_request_to_text_generation
from exo.api.types import ChatCompletionRequest
from exo.api.types.claude_api import ClaudeMessagesRequest
from exo.api.types.completions import CompletionRequest
from exo.api.types.ollama_api import OllamaChatRequest, OllamaGenerateRequest
from exo.api.types.openai_responses import ResponsesRequest
from exo.types.text_generation import TextGenerationTaskParams

type Ask = Callable[[dict[str, Any]], TextGenerationTaskParams]

MESSAGES = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
SCHEMA = {"type": "object"}


def _chat(options: dict[str, Any]) -> TextGenerationTaskParams:
    return chat_request_to_text_generation(
        ChatCompletionRequest.model_validate({**MESSAGES, **options})
    )


def _completion(options: dict[str, Any]) -> TextGenerationTaskParams:
    return completion_request_to_text_generation(
        CompletionRequest.model_validate({"model": "m", "prompt": "hi", **options})
    )


def _responses(options: dict[str, Any]) -> TextGenerationTaskParams:
    return responses_request_to_text_generation(
        ResponsesRequest.model_validate({"model": "m", "input": "hi", **options})
    )


def _claude(options: dict[str, Any]) -> TextGenerationTaskParams:
    return claude_request_to_text_generation(
        ClaudeMessagesRequest.model_validate({**MESSAGES, "max_tokens": 1, **options})
    )


def _ollama_chat(options: dict[str, Any]) -> TextGenerationTaskParams:
    return ollama_request_to_text_generation(
        OllamaChatRequest.model_validate({**MESSAGES, **options})
    )


def _ollama_generate(options: dict[str, Any]) -> TextGenerationTaskParams:
    return ollama_generate_request_to_text_generation(
        OllamaGenerateRequest.model_validate({"model": "m", "prompt": "hi", **options})
    )


@pytest.mark.parametrize(
    ("ask", "options", "named"),
    [
        (_chat, {"response_format": {"type": "json_object"}}, "response_format"),
        (_chat, {"response_format": {"type": "json_schema"}}, "response_format"),
        (_chat, {"logit_bias": {"5": -100}}, "logit_bias"),
        (_chat, {"tool_choice": "required"}, "tool_choice"),
        (
            _chat,
            {"tool_choice": {"type": "function", "function": {"name": "f"}}},
            "tool_choice",
        ),
        (_completion, {"response_format": {"type": "json_object"}}, "response_format"),
        (_completion, {"logit_bias": {"5": -100}}, "logit_bias"),
        (
            _responses,
            {"text": {"format": {"type": "json_schema", "schema": SCHEMA}}},
            "text.format",
        ),
        (_responses, {"tool_choice": "required"}, "tool_choice"),
        (
            _responses,
            {"tool_choice": {"type": "function", "name": "f"}},
            "tool_choice",
        ),
        (_claude, {"tool_choice": {"type": "any"}}, "tool_choice"),
        (_claude, {"tool_choice": {"type": "tool", "name": "f"}}, "tool_choice"),
        (_ollama_chat, {"format": "json"}, "format"),
        (_ollama_chat, {"format": SCHEMA}, "format"),
        (_ollama_generate, {"format": "json"}, "format"),
    ],
)
def test_an_option_the_server_does_not_do_is_a_bad_request(
    ask: Ask, options: dict[str, Any], named: str
) -> None:
    with pytest.raises(HTTPException) as refused:
        ask(options)
    assert refused.value.status_code == 400
    assert named in refused.value.detail


@pytest.mark.parametrize(
    ("ask", "options"),
    [
        (_chat, {"response_format": {"type": "text"}, "logit_bias": {}}),
        (_chat, {"tool_choice": "auto"}),
        (_chat, {"tool_choice": "none"}),
        (_completion, {"response_format": {"type": "text"}, "logit_bias": {}}),
        # Codex sends its text's verbosity
        (_responses, {"text": {"verbosity": "low"}}),
        (_responses, {"text": {"format": {"type": "text"}}, "tool_choice": "auto"}),
        (_claude, {"tool_choice": {"type": "auto"}}),
        (_claude, {"tool_choice": {"type": "none"}}),
        (_ollama_chat, {"format": None}),
        (_ollama_generate, {}),
    ],
)
def test_the_same_option_asking_for_nothing_more_is_taken(
    ask: Ask, options: dict[str, Any]
) -> None:
    assert ask(options).model == "m"
