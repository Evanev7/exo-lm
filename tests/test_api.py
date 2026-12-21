"""What exo-lm answers over HTTP, asked of the real server on a real model (tests/server.py).

Every request is greedy (temperature 0) and short, so that what one request was answered is
what the next must be: the APIs are four faces of one engine, and a stream is the same answer
in pieces. The completions API, which takes a prompt as it is, is held to vLLM's shape and
to the model's tokenizer.
"""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from transformers import AutoTokenizer

from tests.asking import (
    COMPLETION_LOGPROBS,
    MAX_TOKENS,
    MESSAGES,
    chat_request,
    completion_request,
    ok,
    said,
)
from tests.server import ExoServer

pytestmark = pytest.mark.server


def _events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """The JSON of each server-sent event, to the end of the stream."""
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            yield json.loads(line.removeprefix("data: "))


@pytest.fixture(scope="session")
def whole(server: ExoServer, model: str) -> dict[str, Any]:
    """The chat completion every other answer is held against."""
    return ok(server.client.post("/v1/chat/completions", json=chat_request(model)))


def test_the_model_is_listed_under_the_name_it_was_given(
    server: ExoServer, model: str
) -> None:
    listed = ok(server.client.get("/v1/models"))["data"]

    assert model in [entry["id"] for entry in listed]
    assert {entry["owned_by"] for entry in listed} == {"exo-lm"}


def test_a_chat_completion_is_counted_and_named_as_asked(
    whole: dict[str, Any], model: str
) -> None:
    [choice] = whole["choices"]
    usage = whole["usage"]

    assert "".join(said(choice["message"])) != ""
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
    again = ok(server.client.post("/v1/chat/completions", json=chat_request(model)))

    assert said(again["choices"][0]["message"]) == said(whole["choices"][0]["message"])
    assert again["usage"]["prompt_tokens"] == whole["usage"]["prompt_tokens"]
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] > 0


def test_a_stream_is_the_whole_answer_in_pieces(
    server: ExoServer, whole: dict[str, Any], model: str
) -> None:
    request = chat_request(model, stream=True, stream_options={"include_usage": True})
    with server.client.stream("POST", "/v1/chat/completions", json=request) as response:
        assert response.status_code == httpx.codes.OK
        chunks = list(_events(response))

    deltas = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
    pieces = [said(choice["delta"]) for choice in deltas]
    streamed = (
        "".join(thinking for thinking, _ in pieces),
        "".join(answer for _, answer in pieces),
    )
    assert streamed == said(whole["choices"][0]["message"])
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
    message = ok(server.client.post("/v1/messages", json=request))

    blocks = message["content"]
    in_blocks = (
        "".join(block["thinking"] for block in blocks if block["type"] == "thinking"),
        "".join(block["text"] for block in blocks if block["type"] == "text"),
    )
    assert in_blocks == said(whole["choices"][0]["message"])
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
    answer = ok(server.client.post("/ollama/api/chat", json=request))

    message = answer["message"]
    assert (message.get("thinking") or "", message["content"]) == said(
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
    answer = ok(server.client.post("/v1/responses", json=request))

    thinking = "".join(
        part["text"]
        for item in answer["output"]
        if item["type"] == "reasoning"
        for part in item["summary"]
    )
    assert (thinking, answer["output_text"]) == said(whole["choices"][0]["message"])
    usage = answer["usage"]
    assert usage["input_tokens"] == whole["usage"]["prompt_tokens"]
    assert usage["output_tokens"] == whole["usage"]["completion_tokens"]
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]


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


# --- the completions API -------------------------------------------------------------------

PROMPT = "The colours of the rainbow are red, orange,"


def _complete(server: ExoServer, request: dict[str, object]) -> dict[str, Any]:
    return ok(server.client.post("/v1/completions", json=request))


@pytest.fixture(scope="session")
def scored(server: ExoServer, model: str) -> dict[str, Any]:
    """The completion of PROMPT, as text, with the log-probabilities of its prompt and of
    the tokens it generates."""
    return _complete(server, completion_request(model, PROMPT))


def test_a_completion_of_text_is_the_completion_of_its_tokens(
    server: ExoServer, model: str, scored: dict[str, Any]
) -> None:
    """Text is tokenized as vLLM tokenizes a completion's prompt: as the tokenizer does by
    default, with its own special tokens (a BOS, for a tokenizer that adds one) and no chat
    template. The scored positions are those tokens', and the token ids themselves are
    answered the same."""
    tokens: list[int] = AutoTokenizer.from_pretrained(model).encode(PROMPT)
    [choice] = scored["choices"]

    assert scored["usage"]["prompt_tokens"] == len(tokens)
    for token, position in zip(tokens[1:], choice["prompt_logprobs"][1:], strict=True):
        assert str(token) in position
    of_tokens = _complete(server, completion_request(model, tokens))
    assert of_tokens["choices"] == scored["choices"]
    assert of_tokens["usage"] == scored["usage"]


def test_a_completion_reports_every_position_of_its_prompt(
    scored: dict[str, Any],
) -> None:
    """vLLM's prompt_logprobs: None at the first position, then by token id the prompt's own
    token and the likeliest, each likeliest ranked by its place among them."""
    [choice] = scored["choices"]
    positions = choice["prompt_logprobs"]

    assert scored["object"] == "text_completion"
    assert len(positions) == scored["usage"]["prompt_tokens"]
    assert positions[0] is None
    for position in positions[1:]:
        ranks = sorted(entry["rank"] for entry in position.values())
        assert ranks[:COMPLETION_LOGPROBS] == list(range(1, COMPLETION_LOGPROBS + 1))
        assert len(position) in (COMPLETION_LOGPROBS, COMPLETION_LOGPROBS + 1)
        for entry in position.values():
            assert entry["logprob"] <= 0
            assert isinstance(entry["decoded_token"], str)


def test_a_completions_generated_logprobs_are_in_the_legacy_shape(
    scored: dict[str, Any],
) -> None:
    """OpenAI's legacy logprobs, as vLLM gives them: a token's text, where it starts in the
    text, its log-probability, and the likeliest texts with it among them."""
    [choice] = scored["choices"]
    logprobs = choice["logprobs"]
    tokens = logprobs["tokens"]

    assert len(tokens) == scored["usage"]["completion_tokens"]
    assert "".join(tokens) == choice["text"]
    assert logprobs["text_offset"] == [
        sum(len(token) for token in tokens[:at]) for at in range(len(tokens))
    ]
    for token, logprob, top in zip(
        tokens, logprobs["token_logprobs"], logprobs["top_logprobs"], strict=True
    ):
        assert top[token] >= logprob
        assert len(top) <= COMPLETION_LOGPROBS + 1


def test_a_completions_text_is_what_its_tokens_add_to_the_prompt(
    server: ExoServer, model: str
) -> None:
    """A completion continues its prompt: its text is what its tokens add to the prompt's,
    the space its first token starts with too (" yellow" after "orange,"), as vLLM's. With
    vLLM's return_tokens_as_token_ids its logprobs name each token by its id."""
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompt: list[int] = tokenizer.encode(PROMPT)
    answer = _complete(
        server,
        completion_request(model, prompt, return_tokens_as_token_ids=True),
    )
    [choice] = answer["choices"]
    logprobs = choice["logprobs"]
    for top in logprobs["top_logprobs"]:
        assert all(name.startswith("token_id:") for name in top)
    generated = [int(name.removeprefix("token_id:")) for name in logprobs["tokens"]]

    def decode(tokens: list[int]) -> str:
        # An end of sequence adds no text to the completion
        return str(tokenizer.decode(tokens, skip_special_tokens=True))

    before = decode(prompt)
    after = decode(prompt + generated)
    assert after.startswith(before)
    assert choice["text"] == after[len(before) :]


def test_max_tokens_0_scores_the_prompt_and_generates_nothing(
    server: ExoServer, model: str, scored: dict[str, Any]
) -> None:
    """The prompt's scores are the same whether or not anything is generated after it."""
    alone = _complete(server, completion_request(model, PROMPT, max_tokens=0))
    [choice] = alone["choices"]

    assert choice["text"] == ""
    assert choice["finish_reason"] == "length"
    assert alone["usage"]["completion_tokens"] == 0
    assert alone["usage"]["prompt_tokens"] == scored["usage"]["prompt_tokens"]
    assert choice["prompt_logprobs"] == scored["choices"][0]["prompt_logprobs"]


def test_a_scored_prompt_is_never_read_from_the_prefix_cache(
    server: ExoServer, model: str, scored: dict[str, Any]
) -> None:
    """A position the prefix cache held would have no logits: the whole prompt is run, the
    same way, every time."""
    again = _complete(server, completion_request(model, PROMPT))

    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert again["choices"] == scored["choices"]


def test_a_streamed_completion_is_the_whole_completion_in_pieces(
    server: ExoServer, model: str
) -> None:
    whole = _complete(server, {"model": model, "prompt": PROMPT, "temperature": 0})
    request = {
        "model": model,
        "prompt": PROMPT,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with server.client.stream("POST", "/v1/completions", json=request) as response:
        assert response.status_code == httpx.codes.OK
        chunks = list(_events(response))

    choices = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
    assert "".join(choice["text"] for choice in choices) == whole["choices"][0]["text"]
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == [
        whole["choices"][0]["finish_reason"]
    ]
    assert chunks[-1]["choices"] == []
    for count in ("prompt_tokens", "completion_tokens"):
        assert chunks[-1]["usage"][count] == whole["usage"][count]


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"prompt_logprobs": 21}, httpx.codes.BAD_REQUEST),
        # vLLM's whole vocabulary
        ({"prompt_logprobs": -1}, httpx.codes.BAD_REQUEST),
        ({"logprobs": -2}, httpx.codes.BAD_REQUEST),
        # As vLLM: the prompt's scores are only reported once the reply is done
        ({"stream": True, "prompt_logprobs": 1}, httpx.codes.BAD_REQUEST),
        ({"n": 2}, httpx.codes.BAD_REQUEST),
        ({"echo": True}, httpx.codes.BAD_REQUEST),
        ({"max_tokens": -1}, httpx.codes.BAD_REQUEST),
        ({"prompt": []}, httpx.codes.BAD_REQUEST),
        # Not one of the tokenizer's: refused as the engine reads the prompt
        ({"prompt": [10**9]}, httpx.codes.BAD_REQUEST),
        # A list of prompts, which vLLM takes and this server doesn't
        ({"prompt": ["red", "orange"]}, httpx.codes.UNPROCESSABLE_ENTITY),
        ({"prompt": [-1]}, httpx.codes.UNPROCESSABLE_ENTITY),
    ],
    ids=[
        "prompt_logprobs-too-many",
        "prompt_logprobs-whole-vocabulary",
        "logprobs-negative",
        "stream-with-prompt_logprobs",
        "n",
        "echo",
        "max_tokens-negative",
        "no-tokens",
        "unknown-token",
        "several-prompts",
        "negative-token",
    ],
)
def test_a_completion_the_server_cant_run_is_refused(
    server: ExoServer, model: str, changes: dict[str, object], status: int
) -> None:
    request = {"model": model, "prompt": PROMPT, "max_tokens": 1, **changes}
    response = server.client.post("/v1/completions", json=request)

    assert response.status_code == status, response.text
