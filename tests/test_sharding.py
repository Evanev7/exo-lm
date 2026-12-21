"""Two ranks give the answer one does, for every architecture a family registers.

Each architecture is run as its tiny checkpoint (tests/tiny.py): random weights, so nothing
to have on the machine, and every kind of layer its sharding handles. An architecture is in
these tests by being registered.

The models of the server tests (EXO_LM_TEST_MODELS) are run the same way under `-m server`:
real weights, quantised as they are served.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from exo.engine.models.family import Architecture
from exo.engine.models.registry import FAMILIES
from tests.asking import chat_request, ok
from tests.server import ExoServer, ServerStartError, models_under_test
from tests.tiny import write_tiny_checkpoint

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
# Architectures mlx-lm runs only through its Metal kernels, with no other path, by
# model_type: without Metal they cannot run on one rank either, so every test of them is
# skipped.
NEEDS_METAL = frozenset({"muse_spark"})


@dataclass(frozen=True)
class Checkpoint:
    # As the command line names it
    model: str
    # How far a log-probability may move under tensor sharding; None asks nothing of it. A
    # served model computes in bfloat16, whose steps at a logit of 16 are an eighth: Qwen3-0.6B
    # and Trinity Nano move by a quarter, and that is rounding.
    logprob_tolerance: float | None


def _tiny_marks(architecture: Architecture) -> list[pytest.MarkDecorator]:
    if architecture.model_type in NEEDS_METAL:
        return [
            pytest.mark.skipif(
                not mx.metal.is_available(),
                reason="mlx-lm runs the architecture only through its Metal kernels",
            )
        ]
    return []


def _checkpoints() -> list[Any]:
    tiny = [
        pytest.param(
            architecture,
            id=architecture.model_type,
            marks=_tiny_marks(architecture),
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
        return Checkpoint(under_test, logprob_tolerance=None)
    # A directory whose name says nothing of the model: families know their models by
    # substrings of the id, which for a directory is its name
    directory = tmp_path_factory.mktemp(under_test.model_type) / "checkpoint"
    write_tiny_checkpoint(under_test, directory)
    return Checkpoint(str(directory), logprob_tolerance=TINY_LOGPROB_TOLERANCE)


def _ask(server: ExoServer) -> dict[str, Any]:
    request = chat_request(server.model, logprobs=True, top_logprobs=TOP_LOGPROBS)
    return ok(server.client.post("/v1/chat/completions", json=request))


@pytest.fixture(scope="session")
def one_rank(checkpoint: Checkpoint) -> dict[str, Any]:
    """What the whole model, in one process, answers."""
    with ExoServer(checkpoint.model) as server:
        return _ask(server)


def _tokens(completion: dict[str, Any]) -> list[dict[str, Any]]:
    """Each token of a chat completion asked for logprobs: the token, and the likeliest."""
    tokens: list[dict[str, Any]] = completion["choices"][0]["logprobs"]["content"]
    return tokens


def _likeliest(token: dict[str, Any]) -> dict[str, float]:
    return {top["token"]: top["logprob"] for top in token["top_logprobs"]}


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


def test_two_ranks_by_pipeline_give_the_answer_one_does(
    one_rank: dict[str, Any], checkpoint: Checkpoint, request: pytest.FixtureRequest
) -> None:
    """The model's layers split across two processes on this machine, over the TCP ring: the
    same arithmetic in the same order, so the same answer, token for token. The ring and the
    broadcast of a request from rank 0 are between the question and it."""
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
        split = _ask(group)

    assert [token["token"] for token in _tokens(split)] == [
        token["token"] for token in _tokens(one_rank)
    ]
    assert split["choices"][0]["message"] == one_rank["choices"][0]["message"]
    assert split["usage"] == one_rank["usage"]


def test_two_ranks_by_tensor_give_the_answer_one_does_up_to_a_near_tie(
    one_rank: dict[str, Any], checkpoint: Checkpoint
) -> None:
    """Every layer split across two processes and its halves summed: the family's tensor
    sharding and, on a model with a mixture of experts, the wrappers put around those
    (replace_layer). A sum of halves rounds differently from the whole, so log-probabilities
    move in their last places and two tokens that were all but tied may swap; anything more
    is a fault in the sharding."""
    with ExoServer(checkpoint.model, ranks=2, sharding="tensor") as group:
        split = _ask(group)

    _assert_same_up_to_a_near_tie(
        _tokens(one_rank), _tokens(split), checkpoint.logprob_tolerance
    )
    assert split["usage"]["prompt_tokens"] == one_rank["usage"]["prompt_tokens"]


def test_a_tiny_checkpoint_is_the_same_every_time(tmp_path: Path) -> None:
    """The weights are random and not left to chance: a failure can be run again."""
    architecture = FAMILIES[0].architectures[0]
    for name in ("first", "second"):
        write_tiny_checkpoint(architecture, tmp_path / name)

    assert (tmp_path / "first" / "model.safetensors").read_bytes() == (
        tmp_path / "second" / "model.safetensors"
    ).read_bytes()
