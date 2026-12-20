"""What exo-lm answers over HTTP, asked of the real server on a real model (tests/server.py).

Every request is greedy (temperature 0) and short, so that what one request was answered is
what the next must be: the APIs are four faces of one engine, and a stream is the same answer
in pieces.
"""

import json
from collections.abc import Iterator
from typing import Any, Literal

import httpx
import pytest

from tests.server import ExoServer

pytestmark = pytest.mark.server

MAX_TOKENS = 16
MESSAGES = [{"role": "user", "content": "Name one colour."}]


def _chat_request(model: str, **changes: object) -> dict[str, object]:
    return {
        "model": model,
        "messages": MESSAGES,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        **changes,
    }


def _ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == httpx.codes.OK, response.text
    return response.json()


def _said(message: dict[str, Any]) -> tuple[str, str]:
    """What a chat message or delta holds: its thinking, and its answer."""
    return message.get("reasoning_content") or "", message.get("content") or ""


def _events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """The JSON of each server-sent event, to the end of the stream."""
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            yield json.loads(line.removeprefix("data: "))


@pytest.fixture(scope="session")
def whole(server: ExoServer, model: str) -> dict[str, Any]:
    """The chat completion every other answer is held against."""
    return _ok(server.client.post("/v1/chat/completions", json=_chat_request(model)))


def test_the_model_is_listed_under_the_name_it_was_given(
    server: ExoServer, model: str
) -> None:
    listed = _ok(server.client.get("/v1/models"))["data"]

    assert model in [entry["id"] for entry in listed]
    assert {entry["owned_by"] for entry in listed} == {"exo-lm"}


def test_a_chat_completion_is_counted_and_named_as_asked(
    whole: dict[str, Any], model: str
) -> None:
    [choice] = whole["choices"]
    usage = whole["usage"]

    assert "".join(_said(choice["message"])) != ""
    assert whole["model"] == model
    assert usage["prompt_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    if choice["finish_reason"] == "length":
        assert usage["completion_tokens"] == MAX_TOKENS
    else:
        assert choice["finish_reason"] == "stop"
        assert 0 < usage["completion_tokens"] <= MAX_TOKENS


def test_the_same_request_again_is_answered_the_same_from_the_prefix_cache(
    server: ExoServer, whole: dict[str, Any], model: str
) -> None:
    again = _ok(server.client.post("/v1/chat/completions", json=_chat_request(model)))

    assert _said(again["choices"][0]["message"]) == _said(
        whole["choices"][0]["message"]
    )
    assert again["usage"]["prompt_tokens"] == whole["usage"]["prompt_tokens"]
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] > 0


def test_a_stream_is_the_whole_answer_in_pieces(
    server: ExoServer, whole: dict[str, Any], model: str
) -> None:
    request = _chat_request(model, stream=True, stream_options={"include_usage": True})
    with server.client.stream("POST", "/v1/chat/completions", json=request) as response:
        assert response.status_code == httpx.codes.OK
        chunks = list(_events(response))

    deltas = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
    pieces = [_said(choice["delta"]) for choice in deltas]
    streamed = (
        "".join(thinking for thinking, _ in pieces),
        "".join(answer for _, answer in pieces),
    )
    assert streamed == _said(whole["choices"][0]["message"])
    # A chunk that does not end the answer has no finish_reason at all
    assert [c["finish_reason"] for c in deltas if c.get("finish_reason")] == [
        whole["choices"][0]["finish_reason"]
    ]
    # include_usage: the stream ends with a chunk of the usage alone
    assert chunks[-1]["choices"] == []
    assert (
        chunks[-1]["usage"]["completion_tokens"]
        == (whole["usage"]["completion_tokens"])
    )


def test_claude_messages_is_the_same_answer(
    server: ExoServer, whole: dict[str, Any], model: str
) -> None:
    request = {
        "model": model,
        "messages": MESSAGES,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    }
    message = _ok(server.client.post("/v1/messages", json=request))

    blocks = message["content"]
    said = (
        "".join(block["thinking"] for block in blocks if block["type"] == "thinking"),
        "".join(block["text"] for block in blocks if block["type"] == "text"),
    )
    assert said == _said(whole["choices"][0]["message"])
    usage = message["usage"]
    # Claude counts the prompt's tokens read from the prefix cache apart from the rest
    assert (
        usage["input_tokens"] + usage["cache_read_input_tokens"]
        == (whole["usage"]["prompt_tokens"])
    )
    assert usage["output_tokens"] == whole["usage"]["completion_tokens"]


def test_ollama_chat_is_the_same_answer(
    server: ExoServer, whole: dict[str, Any], model: str
) -> None:
    request = {
        "model": model,
        "messages": MESSAGES,
        "stream": False,
        "options": {"num_predict": MAX_TOKENS, "temperature": 0},
    }
    answer = _ok(server.client.post("/ollama/api/chat", json=request))

    message = answer["message"]
    assert (message.get("thinking") or "", message["content"]) == _said(
        whole["choices"][0]["message"]
    )
    assert answer["done"] is True
    assert answer["prompt_eval_count"] == whole["usage"]["prompt_tokens"]
    assert answer["eval_count"] == whole["usage"]["completion_tokens"]


def test_openai_responses_is_the_same_answer(
    server: ExoServer, whole: dict[str, Any], model: str
) -> None:
    request = {
        "model": model,
        "input": MESSAGES[0]["content"],
        "max_output_tokens": MAX_TOKENS,
        "temperature": 0,
    }
    answer = _ok(server.client.post("/v1/responses", json=request))

    thinking = "".join(
        part["text"]
        for item in answer["output"]
        if item["type"] == "reasoning"
        for part in item["summary"]
    )
    assert (thinking, answer["output_text"]) == _said(whole["choices"][0]["message"])
    usage = answer["usage"]
    assert usage["input_tokens"] == whole["usage"]["prompt_tokens"]
    assert usage["output_tokens"] == whole["usage"]["completion_tokens"]
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]


@pytest.mark.parametrize("sharding", ["tensor", "pipeline"])
def test_two_ranks_give_the_answer_one_does(
    whole: dict[str, Any], model: str, sharding: Literal["tensor", "pipeline"]
) -> None:
    """The model split across two processes on this machine, over the TCP ring: its family's
    sharding, the ring, and the broadcast of a request from rank 0 are all between the
    question and this answer. On a model with a mixture of experts, so are the wrappers
    tensor sharding puts around those (replace_layer); the default model has none."""
    with ExoServer(model, ranks=2, sharding=sharding) as group:
        split = _ok(
            group.client.post("/v1/chat/completions", json=_chat_request(model))
        )

    assert _said(split["choices"][0]["message"]) == _said(
        whole["choices"][0]["message"]
    )
    assert split["usage"]["completion_tokens"] == whole["usage"]["completion_tokens"]
    assert split["usage"]["prompt_tokens"] == whole["usage"]["prompt_tokens"]


@pytest.fixture(scope="module")
def locked_server(model: str) -> Iterator[ExoServer]:
    with ExoServer(model, env={"EXO_LM_API_KEY": "the-key"}) as running:
        yield running


def test_with_a_key_set_only_health_is_open(locked_server: ExoServer) -> None:
    client = locked_server.client

    assert client.get("/health").status_code == httpx.codes.OK
    assert client.get("/v1/models").status_code == httpx.codes.UNAUTHORIZED
    wrong = {"Authorization": "Bearer another-key"}
    assert client.get("/v1/models", headers=wrong).status_code == (
        httpx.codes.UNAUTHORIZED
    )


@pytest.mark.parametrize(
    "headers",
    [{"Authorization": "Bearer the-key"}, {"x-api-key": "the-key"}],
    ids=["bearer", "x-api-key"],
)
def test_the_key_is_taken_as_a_bearer_token_or_as_x_api_key(
    locked_server: ExoServer, headers: dict[str, str]
) -> None:
    assert locked_server.client.get("/v1/models", headers=headers).status_code == (
        httpx.codes.OK
    )
