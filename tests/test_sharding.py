"""Two ranks give the answer one does, for every architecture a family registers.

Each architecture is run as its tiny checkpoint (tests/tiny.py): random weights, so nothing
to have on the machine, and every kind of layer its sharding handles. An architecture is in
these tests by being registered.

Each server is asked a chat completion, and a completion of token ids that reports the
log-probabilities at every position of its prompt (prompt_logprobs). The prompt is long enough
to cross every threshold of the tiny checkpoint (tests/test_batching.py), so every position on
either side of one is held against one rank's.

One rank is also asked the next token after each of the prompt's first tokens, a request each,
and what it generates is held against what the whole prompt's prefill scored at that place.

The models of the server tests (EXO_LM_TEST_MODELS) are run the same way under `-m server`:
real weights, quantised as they are served.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from exo.engine.models.family import Architecture
from exo.engine.models.registry import FAMILIES
from exo.engine.utils_mlx import load_checkpoint_tokenizer
from exo.types.model import resolve_model
from tests.asking import COMPLETION_LOGPROBS, chat_request, completion_request, ok
from tests.batching import device_tolerance
from tests.reference import natural_text
from tests.server import ExoServer, ServerStartError, models_under_test
from tests.test_batching import LATE_THRESHOLD_MARGIN, THRESHOLDS_BELOW
from tests.tiny import MODEL_VOCABULARY_SIZE, tiny_marks, write_tiny_checkpoint

TOP_LOGPROBS = 5
# How far a token's log-probability may be on two ranks of a tiny checkpoint from what it is
# on one. Tensor sharding sums a layer's halves, which rounds differently from the whole:
# about 1e-5 in the tiny checkpoints' float32. A fault in the sharding moves it by far more.
TINY_LOGPROB_TOLERANCE = 1e-3
# Architectures whose tiny checkpoint is expected not to start under pipeline sharding, by
# model_type, and why. Strict: one that starts after all fails its test until taken out.
PIPELINE_XFAIL = {
    "gemma4": "Gemma 4 refuses a split across ranks (gemma/sharding.py pipeline_parallel)",
}
# How far past a tiny checkpoint's last threshold its scored prompt goes
SCORED_PROMPT_MARGIN = 2 * LATE_THRESHOLD_MARGIN
# A served model's scored prompt: past the sliding windows of most. Its own text
# (tests/reference.py's), as its tokenizer encodes it with its BOS, not random tokens: on
# those a real model's first places are all but undetermined, and one rounding at the first
# grows to another distribution by the last layer (NemoChonk Nano: its generated token
# outside the prefill's five likeliest), where on text its two paths agree.
SERVED_SCORED_PROMPT_TOKENS = 1024
# How far a generated token's log-probability may be from what the prompt's prefill scored at
# its place, in a tiny checkpoint. The prefill and the decode step that generates it run
# kernels of other shapes, which round differently: in the last places on the CPU, more on an
# Apple GPU (tests/batching.py), and a log-probability moves by a few times a logit's error.
TINY_NEXT_TOKEN_TOLERANCE = 5 * device_tolerance()
# The places whose next token is generated, shortest prompt first. The first ones leave a
# cache of no tokens or one (the last two of a prompt go to the decode batch); then each
# prompt starts as the one before it did, so that it starts from what the prefix cache kept
# of that one, a sliding window's cache restored from a snapshot.
NEXT_TOKEN_SHORT_PLACES = 12
NEXT_TOKEN_PLACES = 8


@dataclass(frozen=True)
class Checkpoint:
    # As the command line names it
    model: str
    # How far a log-probability may move under tensor sharding; None asks nothing of it. A
    # served model computes in bfloat16, whose steps at a logit of 16 are an eighth: Qwen3-0.6B
    # and Trinity Nano move by a quarter, and that is rounding.
    logprob_tolerance: float | None
    # The token ids of the completion every server is asked to score
    scored_prompt: list[int]


def _scored_prompt(length: int) -> list[int]:
    """Random tokens, the same every time, of those every tiny checkpoint has"""
    rng = np.random.default_rng(0)
    tokens: list[int] = rng.integers(0, MODEL_VOCABULARY_SIZE, length).tolist()
    return tokens


def _served_scored_prompt(model: str) -> list[int]:
    """The start of the natural text, as the served model's tokenizer encodes it"""
    _, path = resolve_model(model)
    tokens: list[int] = load_checkpoint_tokenizer(path).encode(
        natural_text(), add_special_tokens=True
    )
    return tokens[:SERVED_SCORED_PROMPT_TOKENS]


def _checkpoints() -> list[Any]:
    tiny = [
        pytest.param(
            architecture,
            id=architecture.model_type,
            marks=tiny_marks(architecture),
        )
        for family in FAMILIES
        for architecture in family.architectures
    ]
    real = [
        pytest.param(model, id=model, marks=pytest.mark.server)
        for model in models_under_test()
    ]
    return [*tiny, *real]


@pytest.fixture(scope="session", params=_checkpoints())
def checkpoint(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Checkpoint:
    """An architecture's tiny checkpoint, written to a directory, or one of the server
    tests' models."""
    under_test: Architecture | str = request.param
    if isinstance(under_test, str):
        return Checkpoint(
            under_test,
            logprob_tolerance=None,
            scored_prompt=_served_scored_prompt(under_test),
        )
    # A directory whose name says nothing of the model: it is its config.json's model_type
    # that makes it its family's (tests/test_identification.py)
    directory = tmp_path_factory.mktemp(under_test.model_type) / "checkpoint"
    write_tiny_checkpoint(under_test, directory)
    last_threshold = max(THRESHOLDS_BELOW, under_test.tiny_late_threshold or 0)
    return Checkpoint(
        str(directory),
        logprob_tolerance=TINY_LOGPROB_TOLERANCE,
        scored_prompt=_scored_prompt(last_threshold + SCORED_PROMPT_MARGIN),
    )


@dataclass(frozen=True)
class Answers:
    """What a server answers the questions every server is asked"""

    chat: dict[str, Any]
    # The completion of the checkpoint's scored prompt
    completion: dict[str, Any]
    # The token generated after the scored prompt's first tokens, by how many there are
    next_tokens: dict[int, dict[str, Any]]


def _next_token_places(prompt: list[int]) -> list[int]:
    """Every short prompt, then a few longer ones spread out to the whole prompt's end"""
    short = list(range(1, min(NEXT_TOKEN_SHORT_PLACES, len(prompt) - 1) + 1))
    spread = np.linspace(short[-1], len(prompt) - 1, NEXT_TOKEN_PLACES + 1)
    return sorted({*short, *(int(place) for place in spread)})


def _ask(server: ExoServer, checkpoint: Checkpoint) -> Answers:
    chat = chat_request(server.model, logprobs=True, top_logprobs=TOP_LOGPROBS)
    completion = completion_request(server.model, checkpoint.scored_prompt)
    return Answers(
        chat=ok(server.client.post("/v1/chat/completions", json=chat)),
        completion=ok(server.client.post("/v1/completions", json=completion)),
        next_tokens={
            place: ok(
                server.client.post(
                    "/v1/completions",
                    json=completion_request(
                        server.model,
                        checkpoint.scored_prompt[:place],
                        max_tokens=1,
                        # A prompt scored is not read from the prefix cache, nor kept in it
                        prompt_logprobs=None,
                        return_tokens_as_token_ids=True,
                    ),
                )
            )
            for place in _next_token_places(checkpoint.scored_prompt)
        },
    )


@pytest.fixture(scope="session")
def one_rank(checkpoint: Checkpoint) -> Answers:
    """What the whole model, in one process, answers."""
    with ExoServer(checkpoint.model) as server:
        answers = _ask(server, checkpoint)
    _assert_scores_the_prompt(answers.completion, checkpoint.scored_prompt)
    return answers


def _assert_scores_the_prompt(completion: dict[str, Any], prompt: list[int]) -> None:
    """The completion reports every position of the prompt: nothing at the first, then the
    prompt's own token and the likeliest, each likeliest ranked by its place."""
    [choice] = completion["choices"]
    positions: list[dict[str, Any] | None] = choice["prompt_logprobs"]
    assert len(positions) == len(prompt)
    assert positions[0] is None
    for token, position in zip(prompt[1:], positions[1:], strict=True):
        assert position is not None
        assert str(token) in position
        likeliest = [
            entry for entry in position.values() if entry["rank"] <= COMPLETION_LOGPROBS
        ]
        assert len(likeliest) == COMPLETION_LOGPROBS
        assert sorted(entry["rank"] for entry in likeliest) == list(
            range(1, COMPLETION_LOGPROBS + 1)
        )
        assert all(entry["logprob"] <= 0 for entry in position.values())
    assert completion["usage"]["prompt_tokens"] == len(prompt)


def _tokens(completion: dict[str, Any]) -> list[dict[str, Any]]:
    """Each token of a chat completion asked for logprobs: the token, and the likeliest."""
    tokens: list[dict[str, Any]] = completion["choices"][0]["logprobs"]["content"]
    return tokens


def _likeliest(token: dict[str, Any]) -> dict[str, float]:
    return {top["token"]: top["logprob"] for top in token["top_logprobs"]}


def _scores(position: dict[str, Any]) -> dict[str, float]:
    """A prompt position's tokens, by id, and their log-probabilities"""
    return {token: entry["logprob"] for token, entry in position.items()}


def _likeliest_scores(position: dict[str, Any]) -> dict[str, float]:
    """A prompt position's likeliest tokens (not the prompt's own token, unless it is one)"""
    return {
        token: entry["logprob"]
        for token, entry in position.items()
        if entry["rank"] <= COMPLETION_LOGPROBS
    }


def _assert_prompt_scored_alike(
    one: dict[str, Any], other: dict[str, Any], prompt: list[int], tolerance: float
) -> None:
    """Two completions' prompt log-probabilities, the same up to rounding: within the
    tolerance of each other, and the likeliest tokens and the prompt token's rank the same
    unless two tokens were all but tied (as _assert_same_up_to_a_near_tie). A token among
    one's likeliest and not the other's fell off the other's list in a near tie at its end."""
    positions_one = one["choices"][0]["prompt_logprobs"]
    positions_other = other["choices"][0]["prompt_logprobs"]
    assert len(positions_one) == len(positions_other) == len(prompt)
    for at, (token, a, b) in enumerate(
        zip(prompt[1:], positions_one[1:], positions_other[1:], strict=True), start=1
    ):
        scores_a, scores_b = _scores(a), _scores(b)
        for shared in scores_a.keys() & scores_b.keys():
            assert scores_a[shared] == pytest.approx(scores_b[shared], abs=tolerance), (
                at,
                shared,
                a,
                b,
            )
        for these, others in ((a, b), (b, a)):
            likeliest = _likeliest_scores(others)
            for only_here in _likeliest_scores(these).keys() - likeliest.keys():
                assert these[only_here]["logprob"] <= min(likeliest.values()) + (
                    tolerance
                ), (at, only_here, a, b)
        own = str(token)
        if a[own]["rank"] != b[own]["rank"]:
            near = [
                other
                for other, logprob in (scores_a | scores_b).items()
                if other != own and abs(logprob - scores_a[own]) <= tolerance
            ]
            assert near, (at, own, a, b)


def _assert_same_up_to_a_near_tie(
    one: list[dict[str, Any]],
    other: list[dict[str, Any]],
    logprob_tolerance: float | None,
) -> None:
    """The same tokens or, up to a place where each chose a token the other also held among
    its likeliest, the same: two that were all but tied, told apart by rounding. After such
    a place the two are different texts, and nothing more is asked of them. (vLLM's
    check_logprobs_close.) With a tolerance, the likeliest tokens' log-probabilities are
    within it of each other as well, up to that place."""
    for position, (a, b) in enumerate(zip(one, other, strict=False)):
        likeliest_a, likeliest_b = _likeliest(a), _likeliest(b)
        if logprob_tolerance is not None:
            for token in likeliest_a.keys() & likeliest_b.keys():
                assert likeliest_a[token] == pytest.approx(
                    likeliest_b[token], abs=logprob_tolerance
                ), (position, token, likeliest_a, likeliest_b)
        if a["token"] == b["token"]:
            continue
        assert b["token"] in likeliest_a, (
            position,
            a["token"],
            likeliest_a,
            b["token"],
        )
        assert a["token"] in likeliest_b, (
            position,
            b["token"],
            likeliest_b,
            a["token"],
        )
        return
    assert len(one) == len(other)


def _as_chat_token(token: str, top: dict[str, float]) -> dict[str, Any]:
    """A token and its likeliest, as a chat completion's logprobs name them"""
    return {
        "token": token,
        "top_logprobs": [
            {"token": other, "logprob": logprob} for other, logprob in top.items()
        ],
    }


def test_a_generated_token_is_scored_as_its_place_in_the_prompt(
    one_rank: Answers, checkpoint: Checkpoint
) -> None:
    """The token after the prompt's first tokens, generated (their prefill, then a decode
    step), is the likeliest that the whole prompt's prefill found at that place, as likely,
    up to rounding: the two paths of a model through a prompt are the same model."""
    scored = one_rank.completion["choices"][0]["prompt_logprobs"]
    tolerance = (
        None if checkpoint.logprob_tolerance is None else TINY_NEXT_TOKEN_TOLERANCE
    )
    for place, answer in one_rank.next_tokens.items():
        logprobs = answer["choices"][0]["logprobs"]
        [name] = logprobs["tokens"]
        [top] = logprobs["top_logprobs"]
        generated = {
            other.removeprefix("token_id:"): logprob for other, logprob in top.items()
        }
        likeliest = _likeliest_scores(scored[place])
        _assert_same_up_to_a_near_tie(
            [_as_chat_token(max(likeliest, key=likeliest.__getitem__), likeliest)],
            [_as_chat_token(name.removeprefix("token_id:"), generated)],
            tolerance,
        )


def test_two_ranks_by_pipeline_give_the_answer_one_does(
    one_rank: Answers, checkpoint: Checkpoint, request: pytest.FixtureRequest
) -> None:
    """The model's layers split across two processes on this machine, over the TCP ring: the
    same arithmetic in the same order, so the same answer, token for token, and the same
    prompt log-probabilities to the last bit. The ring and the broadcast of a request from
    rank 0 are between the question and it, and the last stage's prompt scores reach rank 0
    over it."""
    # The checkpoint is a parameter of a fixture, not of this test, so one test of one
    # architecture cannot be marked where the parameters are listed: it is marked here
    under_test: Architecture | str = request.node.callspec.params["checkpoint"]
    if isinstance(under_test, Architecture) and under_test.model_type in PIPELINE_XFAIL:
        request.applymarker(
            pytest.mark.xfail(
                reason=PIPELINE_XFAIL[under_test.model_type],
                raises=ServerStartError,
                strict=True,
            )
        )
    with ExoServer(checkpoint.model, ranks=2, sharding="pipeline") as group:
        split = _ask(group, checkpoint)

    assert [token["token"] for token in _tokens(split.chat)] == [
        token["token"] for token in _tokens(one_rank.chat)
    ]
    assert split.chat["choices"][0]["message"] == one_rank.chat["choices"][0]["message"]
    assert split.chat["usage"] == one_rank.chat["usage"]
    [scored], [scored_alone] = (
        split.completion["choices"],
        one_rank.completion["choices"],
    )
    assert scored["prompt_logprobs"] == scored_alone["prompt_logprobs"]
    assert scored["text"] == scored_alone["text"]
    assert split.completion["usage"] == one_rank.completion["usage"]


def test_two_ranks_by_tensor_give_the_answer_one_does_up_to_a_near_tie(
    one_rank: Answers, checkpoint: Checkpoint
) -> None:
    """Every layer split across two processes and its halves summed: the family's tensor
    sharding and, on a model with a mixture of experts, the wrappers put around those
    (replace_layer). A sum of halves rounds differently from the whole, so log-probabilities
    move in their last places and two tokens that were all but tied may swap; anything more
    is a fault in the sharding."""
    with ExoServer(checkpoint.model, ranks=2, sharding="tensor") as group:
        split = _ask(group, checkpoint)

    _assert_same_up_to_a_near_tie(
        _tokens(one_rank.chat), _tokens(split.chat), checkpoint.logprob_tolerance
    )
    assert (
        split.chat["usage"]["prompt_tokens"] == one_rank.chat["usage"]["prompt_tokens"]
    )
    if checkpoint.logprob_tolerance is not None:
        _assert_prompt_scored_alike(
            one_rank.completion,
            split.completion,
            checkpoint.scored_prompt,
            checkpoint.logprob_tolerance,
        )
    assert (
        split.completion["usage"]["prompt_tokens"]
        == one_rank.completion["usage"]["prompt_tokens"]
    )


def test_a_tiny_checkpoint_is_the_same_every_time(tmp_path: Path) -> None:
    """The weights are random and not left to chance: a failure can be run again."""
    architecture = FAMILIES[0].architectures[0]
    for name in ("first", "second"):
        write_tiny_checkpoint(architecture, tmp_path / name)

    assert (tmp_path / "first" / "model.safetensors").read_bytes() == (
        tmp_path / "second" / "model.safetensors"
    ).read_bytes()
