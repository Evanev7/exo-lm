"""What each API's images become in a request: the same thing from all four. A message
with an image keeps its parts for the chat template, an `{"type": "image"}` where each
image is; the images are the request's, in the order of those parts."""

from typing import Any

import pytest
from fastapi import HTTPException

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.adapters.claude import claude_request_to_text_generation
from exo.api.adapters.ollama import (
    ollama_generate_request_to_text_generation,
    ollama_request_to_text_generation,
)
from exo.api.adapters.responses import responses_request_to_text_generation
from exo.api.types import ChatCompletionRequest
from exo.api.types.claude_api import ClaudeMessagesRequest
from exo.api.types.ollama_api import OllamaChatRequest, OllamaGenerateRequest
from exo.api.types.openai_responses import ResponsesRequest
from exo.types.text_generation import TextGenerationTaskParams

# Not images: the API reads a data URL's start, and the model's rank the rest
ONE, TWO, THREE = (f"data:image/png;base64,{name}" for name in ("AAAA", "BBBB", "CCCC"))
IMAGE = {"type": "image"}


def _text(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def _chat(messages: list[dict[str, Any]]) -> TextGenerationTaskParams:
    return chat_request_to_text_generation(
        ChatCompletionRequest.model_validate({"model": "m", "messages": messages})
    )


def _messages(params: TextGenerationTaskParams) -> list[dict[str, Any]]:
    assert params.chat_template_messages is not None
    return [
        {"role": message["role"], "content": message["content"]}
        for message in params.chat_template_messages
    ]


def test_chat_completions_keep_a_messages_parts_and_the_images_order() -> None:
    params = _chat(
        [
            {"role": "system", "content": "be brief"},
            {
                "role": "user",
                "content": [
                    _text("compare "),
                    {"type": "image_url", "image_url": {"url": ONE, "detail": "low"}},
                    _text(" with "),
                    {"type": "image_url", "image_url": TWO},
                ],
            },
            {"role": "assistant", "content": "they differ"},
            {"role": "user", "content": [_text("and this?")]},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": THREE}}],
            },
        ]
    )
    assert params.images == [ONE, TWO, THREE]
    assert _messages(params) == [
        {"role": "system", "content": "be brief"},
        {
            "role": "user",
            "content": [_text("compare "), IMAGE, _text(" with "), IMAGE],
        },
        {"role": "assistant", "content": "they differ"},
        # No image: its text, as it always was
        {"role": "user", "content": "and this?"},
        {"role": "user", "content": [IMAGE]},
    ]
    assert "AAAA" not in repr(params.chat_template_messages)


def test_a_request_without_images_has_none() -> None:
    params = _chat([{"role": "user", "content": [_text("a"), _text("b")]}])
    assert params.images is None
    assert _messages(params) == [{"role": "user", "content": "a\nb"}]


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": "https://example.com/a.png"}
                ],
            },
            "does not fetch",
        ),
        (
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": "data:image/png,raw"}],
            },
            "does not fetch",
        ),
        (
            {
                "role": "assistant",
                "content": [{"type": "image_url", "image_url": ONE}],
            },
            "'assistant' cannot have an image",
        ),
        (
            {"role": "system", "content": [{"type": "image_url", "image_url": ONE}]},
            "'system' cannot have an image",
        ),
    ],
)
def test_chat_completions_refuse_what_is_not_a_users_data_url(
    message: dict[str, Any], reason: str
) -> None:
    with pytest.raises(HTTPException) as refused:
        _chat([message])
    assert refused.value.status_code == 400
    assert reason in refused.value.detail


def test_the_responses_api_takes_input_images() -> None:
    params = responses_request_to_text_generation(
        ResponsesRequest.model_validate(
            {
                "model": "m",
                "instructions": "be brief",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": ONE},
                            {"type": "input_text", "text": "what is it?"},
                        ],
                    },
                    {"role": "user", "content": "in one word"},
                ],
            }
        )
    )
    assert params.images == [ONE]
    assert _messages(params) == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [IMAGE, _text("what is it?")]},
        {"role": "user", "content": "in one word"},
    ]


def test_the_responses_api_keeps_no_files() -> None:
    request = ResponsesRequest.model_validate(
        {
            "model": "m",
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "file_id": "file-1"}],
                }
            ],
        }
    )
    with pytest.raises(HTTPException, match="keeps no files"):
        responses_request_to_text_generation(request)


def _claude_image(data: str) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
    }


def test_the_messages_api_takes_image_blocks_in_messages_and_tool_results() -> None:
    params = claude_request_to_text_generation(
        ClaudeMessagesRequest.model_validate(
            {
                "model": "m",
                "max_tokens": 8,
                "messages": [
                    {
                        "role": "user",
                        "content": [_claude_image("AAAA"), _text("read the chart")],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "call_1",
                                "name": "screenshot",
                                "input": {},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "call_1",
                                "content": [
                                    _text("the screen: "),
                                    _claude_image("BBBB"),
                                ],
                            },
                            _text("and compare with "),
                            {"type": "image", "source": {"type": "url", "url": THREE}},
                        ],
                    },
                ],
            }
        )
    )
    # The tool result's image, then the one sent beside it
    assert params.images == [
        "data:image/jpeg;base64,AAAA",
        "data:image/jpeg;base64,BBBB",
        THREE,
    ]
    assert _messages(params) == [
        {"role": "user", "content": [IMAGE, _text("read the chart")]},
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": [_text("the screen: "), IMAGE]},
        {"role": "user", "content": [_text("and compare with "), IMAGE]},
    ]


def test_the_messages_api_fetches_no_image() -> None:
    request = ClaudeMessagesRequest.model_validate(
        {
            "model": "m",
            "max_tokens": 8,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.com/a"},
                        }
                    ],
                }
            ],
        }
    )
    with pytest.raises(HTTPException, match="does not fetch"):
        claude_request_to_text_generation(request)


def test_ollamas_images_are_shown_before_the_text() -> None:
    params = ollama_request_to_text_generation(
        OllamaChatRequest.model_validate(
            {
                "model": "m",
                "messages": [
                    {
                        "role": "user",
                        "content": "what are these?",
                        "images": ["AAAA", "BBBB"],
                    },
                    {"role": "assistant", "content": "two things"},
                    {"role": "user", "content": "sure?"},
                ],
            }
        )
    )
    prefix = "data:application/octet-stream;base64,"
    assert params.images == [f"{prefix}AAAA", f"{prefix}BBBB"]
    assert _messages(params) == [
        {"role": "user", "content": [IMAGE, IMAGE, _text("what are these?")]},
        {"role": "assistant", "content": "two things"},
        {"role": "user", "content": "sure?"},
    ]

    generate = ollama_generate_request_to_text_generation(
        OllamaGenerateRequest.model_validate(
            {"model": "m", "system": "be brief", "prompt": "what?", "images": ["CCCC"]}
        )
    )
    assert generate.images == [f"{prefix}CCCC"]
    assert _messages(generate) == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [IMAGE, _text("what?")]},
    ]


def test_ollamas_system_message_cannot_have_an_image() -> None:
    request = OllamaChatRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "system", "content": "x", "images": ["AAAA"]}],
        }
    )
    with pytest.raises(HTTPException, match="'system' cannot have an image"):
        ollama_request_to_text_generation(request)
