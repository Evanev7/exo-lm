"""Images over the API, on the tiny checkpoint of tests/tiny_vision.py: exo-lm as its users
meet it, in processes of its own, on one rank and split across two.

Two ranks must answer what one does. Only rank 0 has the vision tower: the other is sent
its rows, and works out an image's tokens and positions itself. A fault in that shows as
another answer, as it does when the image is left out, which the tests check they can
tell.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pytest
from PIL import Image

from tests.asking import ok
from tests.server import ExoServer, ServerStartError
from tests.tiny_vision import (
    data_url,
    picture,
    write_tiny_vision_checkpoint,
    write_tiny_vision_tower,
)

MAX_TOKENS = 8
TOP_LOGPROBS = 5
# How far a token's log-probability may be on two ranks from what it is on one, as
# tests/test_sharding.py's: tensor sharding sums a layer's halves, which rounds
# differently from the whole
LOGPROB_TOLERANCE = 1e-3

# 6 tokens by 4, 3 by 5, 2 by 2
WIDE, TALL, SMALL = picture(48, 32, 1), picture(24, 40, 2), picture(16, 16, 3)
# As WIDE, another picture
OTHER_WIDE = picture(48, 32, 4)
# Long enough for the prefix cache to keep (its least is 1,000 tokens)
SYSTEM = "You are shown pictures. " * 50


def _content(*parts: str | Image.Image) -> list[dict[str, Any]]:
    return [
        {"type": "text", "text": part}
        if isinstance(part, str)
        else {"type": "image_url", "image_url": {"url": data_url(part)}}
        for part in parts
    ]


def _request(
    model: str, *parts: str | Image.Image, system: str | None = None
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": _content(*parts)}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return {
        "model": model,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }


# What every server is asked, in this order: the later ones start from what the prefix
# cache kept of the earlier
QUESTIONS: dict[str, tuple[tuple[str | Image.Image, ...], str | None]] = {
    "one image": (("what is this? ", WIDE), None),
    "another of its size": (("what is this? ", OTHER_WIDE), None),
    "three images": (("first ", TALL, " then ", WIDE, " and ", SMALL, " ok"), None),
    "no image": (("only words",), None),
    "a long prompt": (("look: ", WIDE, " what is it?"), SYSTEM),
    "with another image": (("look: ", OTHER_WIDE, " what is it?"), SYSTEM),
}
# ... and then the long prompt's next turn: the same messages, an answer, and a question.
# Not the model's own answer: random weights can say an image's placeholder, which is then
# one more than the prompt's images
SECOND_TURN = "its second turn"
SECOND_TURN_MESSAGES = [
    {"role": "assistant", "content": "a picture"},
    {"role": "user", "content": "in one word"},
]

Answers = dict[str, dict[str, Any]]


def _ask(server: ExoServer) -> Answers:
    answers = {
        name: ok(
            server.client.post(
                "/v1/chat/completions",
                json=_request(server.model, *parts, system=system),
            )
        )
        for name, (parts, system) in QUESTIONS.items()
    }
    parts, system = QUESTIONS["a long prompt"]
    second = _request(server.model, *parts, system=system)
    second["messages"] += SECOND_TURN_MESSAGES
    answers[SECOND_TURN] = ok(server.client.post("/v1/chat/completions", json=second))
    return answers


def _tokens(completion: dict[str, Any]) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = completion["choices"][0]["logprobs"]["content"]
    return tokens


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    directory = tmp_path_factory.mktemp("vision") / "checkpoint"
    write_tiny_vision_checkpoint(directory)
    return str(directory)


@pytest.fixture(scope="module")
def server(checkpoint: str) -> Iterator[ExoServer]:
    with ExoServer(checkpoint) as running:
        yield running


@pytest.fixture(scope="module")
def one_rank(server: ExoServer) -> Answers:
    return _ask(server)


def test_a_chat_with_images_is_answered(one_rank: Answers) -> None:
    for name, answer in one_rank.items():
        assert len(_tokens(answer)) == MAX_TOKENS, name
        assert answer["choices"][0]["finish_reason"] == "length", name
    # The image's tokens are the prompt's: 24 for the image, where the template wrote one
    with_image = one_rank["one image"]["usage"]["prompt_tokens"]
    assert with_image > 24


def _differ(one: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether two answers differ by more than two ranks may differ from one."""
    ours, theirs = _tokens(one), _tokens(other)
    return any(
        a["token"] != b["token"] or abs(a["logprob"] - b["logprob"]) > LOGPROB_TOLERANCE
        for a, b in zip(ours, theirs, strict=True)
    )


def test_the_image_decides_the_answer(one_rank: Answers) -> None:
    """Two images of one size have the same tokens: only the tower's rows tell the two
    prompts apart."""
    assert _differ(one_rank["one image"], one_rank["another of its size"])


def _assert_two_ranks_answer(
    checkpoint: str, one_rank: Answers, sharding: Literal["tensor", "pipeline"]
) -> None:
    with ExoServer(checkpoint, ranks=2, sharding=sharding) as two_ranks:
        answers = _ask(two_ranks)
    for name, expected in one_rank.items():
        got = _tokens(answers[name])
        for at, (a, b) in enumerate(zip(got, _tokens(expected), strict=True)):
            assert a["token"] == b["token"], (name, at)
            assert a["logprob"] == pytest.approx(b["logprob"], abs=LOGPROB_TOLERANCE), (
                name,
                at,
            )
        assert answers[name]["usage"] == expected["usage"], name
    # ... and on two ranks too it is the image that decides
    assert _differ(answers["one image"], answers["another of its size"])


@pytest.mark.parametrize("sharding", ["tensor", "pipeline"])
def test_two_ranks_answer_what_one_does(
    checkpoint: str, one_rank: Answers, sharding: Literal["tensor", "pipeline"]
) -> None:
    _assert_two_ranks_answer(checkpoint, one_rank, sharding)


def _assert_second_turn_is_cached(one_rank: Answers) -> None:
    """The second turn's prompt starts as the first's, image and all, and is taken from
    the cache up to where the first ended. Another image of the same size makes the same
    tokens, and nothing of that prompt is taken: the model's state cannot be cut back to
    the image, and past it the prompt is another."""

    def cached(name: str) -> int:
        details = one_rank[name]["usage"].get("prompt_tokens_details") or {}
        return int(details.get("cached_tokens") or 0)

    first = one_rank["a long prompt"]["usage"]["prompt_tokens"]
    assert first > 1000 + 24
    assert cached("a long prompt") == 0
    assert cached("with another image") == 0
    assert first - 2 <= cached(SECOND_TURN) <= first


def test_a_second_turn_takes_its_image_from_the_prefix_cache(one_rank: Answers) -> None:
    _assert_second_turn_is_cached(one_rank)


@pytest.fixture(scope="module")
def qwen4_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    directory = tmp_path_factory.mktemp("qwen4") / "checkpoint"
    write_tiny_vision_checkpoint(directory, model_type="qwen4_moe")
    return str(directory)


@pytest.fixture(scope="module")
def qwen4_one_rank(qwen4_checkpoint: str) -> Answers:
    with ExoServer(qwen4_checkpoint) as running:
        return _ask(running)


def test_qwen4_answers_a_chat_with_images(qwen4_one_rank: Answers) -> None:
    for name, answer in qwen4_one_rank.items():
        assert len(_tokens(answer)) == MAX_TOKENS, name
    assert _differ(qwen4_one_rank["one image"], qwen4_one_rank["another of its size"])
    _assert_second_turn_is_cached(qwen4_one_rank)


@pytest.mark.parametrize("sharding", ["tensor", "pipeline"])
def test_two_ranks_of_qwen4_answer_what_one_does(
    qwen4_checkpoint: str,
    qwen4_one_rank: Answers,
    sharding: Literal["tensor", "pipeline"],
) -> None:
    """Its indexer's positions are each rank's own, and its n-gram embedding hashes the
    prompt's tokens on every stage that has one."""
    _assert_two_ranks_answer(qwen4_checkpoint, qwen4_one_rank, sharding)


def test_qwen4_answers_a_second_turn_as_it_does_uncached(
    qwen4_checkpoint: str, qwen4_one_rank: Answers
) -> None:
    """The positions of the first turn's tokens come out of the prefix cache with it: a
    server that has seen nothing before gives the second turn the same answer."""
    parts, system = QUESTIONS["a long prompt"]
    with ExoServer(qwen4_checkpoint) as fresh:
        second = _request(fresh.model, *parts, system=system)
        second["messages"] += SECOND_TURN_MESSAGES
        answer = ok(fresh.client.post("/v1/chat/completions", json=second))
    details = answer["usage"].get("prompt_tokens_details") or {}
    assert not details.get("cached_tokens")
    assert not _differ(answer, qwen4_one_rank[SECOND_TURN])


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/cat.png"},
                    }
                ],
            },
            "does not fetch",
        ),
        (
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": "data:image/png;base64,aGVsbG8="}
                ],
            },
            "could not be read",
        ),
        (
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url(picture(2000, 4, 0))},
                    }
                ],
            },
            "200 times",
        ),
        (
            {"role": "system", "content": _content("see ", SMALL)},
            "cannot have an image",
        ),
    ],
)
def test_an_image_the_server_cannot_take_is_a_bad_request(
    server: ExoServer, message: dict[str, Any], reason: str
) -> None:
    messages = [message]
    if message["role"] != "user":
        messages.append({"role": "user", "content": "hello"})
    response = server.client.post(
        "/v1/chat/completions",
        json={"model": server.model, "messages": messages, "max_tokens": 2},
    )
    assert response.status_code == 400, response.text
    assert reason in response.text
    # ... and the server goes on answering
    after = _request(server.model, "what is this? ", SMALL)
    assert len(_tokens(ok(server.client.post("/v1/chat/completions", json=after))))


def test_a_checkpoint_without_its_tower_takes_text_and_refuses_images(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "checkpoint"
    write_tiny_vision_checkpoint(directory, tower=False)
    with ExoServer(str(directory)) as text_only:
        refused = text_only.client.post(
            "/v1/chat/completions",
            json=_request(text_only.model, "what is this? ", SMALL),
        )
        assert refused.status_code == 400, refused.text
        assert "does not take images" in refused.text
        words = _request(text_only.model, "only words")
        assert len(
            _tokens(ok(text_only.client.post("/v1/chat/completions", json=words)))
        )


def _base64(image: Image.Image) -> str:
    return data_url(image).partition(",")[2]


def _chat_text(server: ExoServer, *parts: str | Image.Image) -> str:
    answer = ok(
        server.client.post("/v1/chat/completions", json=_request(server.model, *parts))
    )
    text: str = answer["choices"][0]["message"]["content"]
    return text


def test_the_responses_api_takes_an_image(server: ExoServer) -> None:
    answer = ok(
        server.client.post(
            "/v1/responses",
            json={
                "model": server.model,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "what is this? "},
                            {"type": "input_image", "image_url": data_url(WIDE)},
                        ],
                    }
                ],
                "max_output_tokens": MAX_TOKENS,
                "temperature": 0,
            },
        )
    )
    assert answer["output_text"] == _chat_text(server, "what is this? ", WIDE)
    assert answer["output_text"] != _chat_text(server, "what is this? ", OTHER_WIDE)


def test_the_messages_api_takes_an_image(server: ExoServer) -> None:
    answer = ok(
        server.client.post(
            "/v1/messages",
            json={
                "model": server.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this? "},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": _base64(WIDE),
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": MAX_TOKENS,
                "temperature": 0,
            },
        )
    )
    [block] = answer["content"]
    assert block["text"] == _chat_text(server, "what is this? ", WIDE)


def test_ollamas_apis_take_images(server: ExoServer) -> None:
    """Ollama's images come beside a message's text, and are shown before it."""
    expected = _chat_text(server, WIDE, "what is this?")
    options = {"num_predict": MAX_TOKENS, "temperature": 0}
    chat = ok(
        server.client.post(
            "/ollama/api/chat",
            json={
                "model": server.model,
                "messages": [
                    {
                        "role": "user",
                        "content": "what is this?",
                        "images": [_base64(WIDE)],
                    }
                ],
                "stream": False,
                "options": options,
            },
        )
    )
    assert chat["message"]["content"] == expected
    generate = ok(
        server.client.post(
            "/ollama/api/generate",
            json={
                "model": server.model,
                "prompt": "what is this?",
                "images": [_base64(WIDE)],
                "stream": False,
                "options": options,
            },
        )
    )
    assert generate["response"] == expected


def test_the_model_lists_say_whether_it_takes_images(
    server: ExoServer, tmp_path: Path
) -> None:
    # One entry for each name the model is served by
    listed = ok(server.client.get("/v1/models"))["data"]
    assert [entry["capabilities"] for entry in listed] == [["text", "vision"]] * len(
        listed
    )
    shown = ok(server.client.post("/ollama/api/show", json={"model": server.model}))
    assert "vision" in shown["capabilities"]

    directory = tmp_path / "checkpoint"
    write_tiny_vision_checkpoint(directory, tower=False)
    with ExoServer(str(directory)) as text_only:
        listed = ok(text_only.client.get("/v1/models"))["data"]
        assert [entry["capabilities"] for entry in listed] == [["text"]] * len(listed)


@pytest.mark.parametrize("ranks", [1, 2])
def test_a_tower_from_another_directory_answers_as_the_checkpoints_own(
    one_rank: Answers, tmp_path: Path, ranks: int
) -> None:
    """--vision-weights: a conversion that left the tower and its configs out, and the
    tower in a directory of its own."""
    stripped, tower = tmp_path / "checkpoint", tmp_path / "tower"
    write_tiny_vision_checkpoint(stripped, tower=False, text_only_configs=True)
    write_tiny_vision_tower(tower)
    with ExoServer(
        str(stripped), "--vision-weights", str(tower), ranks=ranks
    ) as server:
        parts, system = QUESTIONS["one image"]
        answer = ok(
            server.client.post(
                "/v1/chat/completions",
                json=_request(server.model, *parts, system=system),
            )
        )
    assert not _differ(answer, one_rank["one image"])
    assert _differ(answer, one_rank["another of its size"])


def test_vision_weights_without_a_tower_do_not_start(tmp_path: Path) -> None:
    stripped, empty = tmp_path / "checkpoint", tmp_path / "tower"
    write_tiny_vision_checkpoint(stripped, tower=False, text_only_configs=True)
    empty.mkdir()
    (empty / "config.json").write_text("{}")
    with (
        pytest.raises(ServerStartError) as failed,
        ExoServer(str(stripped), "--vision-weights", str(empty)),
    ):
        pass
    assert "gave the model no vision tower" in str(failed.value)
