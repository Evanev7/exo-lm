"""tests/reference.py's comparison, proven with no other engine: exo-lm against exo-lm.

Two exo-lm servers on one tiny checkpoint (tests/tiny.py) must agree everywhere, whichever way
the reference is asked: every position at once (prompt_logprobs), or one position at a time
(per_position), the way a reference that refuses prompt_logprobs is asked. A third, on the same
checkpoint with one weight perturbed, must not: the comparison has to see a fault, not only
report agreement. These run in the default tests, so that the comparison cannot rot while
nothing runs it against a real reference.
"""

import json
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx
import mlx.core as mx
import pytest

from exo.engine.models.family import Architecture
from exo.engine.models.registry import FAMILIES
from exo.engine.utils_mlx import load_checkpoint_tokenizer
from tests.batching import device_tolerance
from tests.reference import (
    BANDS,
    DENSE_HEAD,
    WINDOW_ANCHORS,
    WINDOW_HALF_WIDTH,
    Endpoint,
    NextToken,
    Prompt,
    Report,
    check_tokenisation,
    compare,
    compare_position,
    is_near_tie,
    natural_prompts,
    natural_text,
    ordinary_token_ids,
    parse_top_logprobs,
    random_prompt,
    sample_positions,
)
from tests.server import ExoServer
from tests.tiny import MODEL_VOCABULARY_SIZE, write_tiny_checkpoint

# A tiny checkpoint's context is 512 tokens (its max_position_embeddings), one of which the
# token every request generates takes. The prompts reach the second band (BANDS).
NATURAL_LENGTHS = (96, 480)
RANDOM_LENGTH = 256
# Positions asked one at a time, of each prompt: fewer than the head and the windows ask for,
# so they are thinned evenly over them (sample_positions). A request a position takes tens of
# milliseconds on a tiny checkpoint, and these tests run by default.
MAX_POSITIONS = 24
# The prompts asked one position at a time: the longer natural text, and the random tokens
PER_POSITION_PROMPTS = ("natural-480", "random-256")
# The text both servers tokenise: shorter than the module's, as a tiny tokenizer's tokens
# are single characters
TOKENISATION_CHECK_TEXT = 200
# Extra fields merged into the reference's requests, which exo-lm ignores: they must reach it
EXTRA = {"user": "reference-self-test"}
# How far two exo-lm servers on one checkpoint may be apart. Scored in one prefill, or
# prefilled up to a position and its next token taken, a position goes through kernels of
# other shapes, which round differently: in the last places on the CPU, more on an Apple
# GPU (tests/batching.py), and a tiny checkpoint's logits are a few units, so a log-probability
# moves by a few times a logit's relative error.
LOGPROB_TOLERANCE = 5 * device_tolerance()
# The weight the perturbed reference adds noise to, as large as the weight itself: the last
# layer's attention output, through which every position passes, so every one is moved
PERTURBED_WEIGHT = "model.layers.3.self_attn.o_proj.weight"


def _architecture(model_type: str) -> Architecture:
    [architecture] = [
        architecture
        for family in FAMILIES
        for architecture in family.architectures
        if architecture.model_type == model_type
    ]
    return architecture


def _write_perturbed(checkpoint: Path, directory: Path, key: str) -> None:
    """A copy of the checkpoint, the weight at `key` with noise of its own size added"""
    shutil.copytree(checkpoint, directory)
    weights_file = directory / "model.safetensors"
    weights, metadata = cast(
        tuple[dict[str, mx.array], dict[str, str]],
        mx.load(str(weights_file), return_metadata=True),
    )
    weight = weights[key]
    mx.random.seed(1)
    noise = mx.random.normal(weight.shape, dtype=weight.dtype)
    weights[key] = weight + mx.sqrt(mx.mean(weight * weight)) * noise
    mx.save_safetensors(str(weights_file), weights, metadata=metadata)


@dataclass(frozen=True)
class Servers:
    exo: Endpoint
    reference: Endpoint
    perturbed: Endpoint
    prompts: list[Prompt]
    # The start of the natural text, as text, and the ids the tokenizer makes of it
    check_text: str
    check_ids: list[int]
    # Every request body that reached the reference through `refusing`
    seen: list[dict[str, Any]]
    # The perturbed reference, through a transport that refuses prompt_logprobs
    refusing: Endpoint

    def per_position_prompts(self) -> list[Prompt]:
        return [p for p in self.prompts if p.name in PER_POSITION_PROMPTS]


class _RefusingPromptLogprobs(httpx.BaseTransport):
    """A reference that refuses prompt_logprobs with a 400, as one that has none does, and
    passes everything else on: a record of each request body that reached it is kept."""

    def __init__(self, inner: httpx.BaseTransport, seen: list[dict[str, Any]]) -> None:
        self._inner = inner
        self._seen = seen

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = cast(dict[str, Any], json.loads(request.read() or b"{}"))
        self._seen.append(body)
        if body.get("prompt_logprobs") is not None:
            return httpx.Response(
                400, json={"error": {"message": "prompt_logprobs is not supported"}}
            )
        return self._inner.handle_request(request)


@pytest.fixture(scope="module")
def servers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Servers]:
    """exo-lm, a second exo-lm as the reference, and a third on the perturbed checkpoint"""
    root = tmp_path_factory.mktemp("reference")
    checkpoint = root / "checkpoint"
    write_tiny_checkpoint(_architecture("qwen3"), checkpoint)
    perturbed = root / "perturbed"
    _write_perturbed(checkpoint, perturbed, PERTURBED_WEIGHT)

    tokenizer = load_checkpoint_tokenizer(checkpoint)
    text = natural_text()
    prompts = [
        *natural_prompts(tokenizer.encode(text), NATURAL_LENGTHS),
        random_prompt(
            ordinary_token_ids(tokenizer, MODEL_VOCABULARY_SIZE), RANDOM_LENGTH
        ),
    ]
    check_text = text[:TOKENISATION_CHECK_TEXT]
    seen: list[dict[str, Any]] = []
    with (
        ExoServer(str(checkpoint)) as exo,
        ExoServer(str(checkpoint)) as reference,
        ExoServer(str(perturbed)) as wrong,
        httpx.Client(
            transport=_RefusingPromptLogprobs(
                httpx.HTTPTransport(uds=str(wrong.socket)), seen
            ),
            base_url="http://reference",
            timeout=120,
        ) as refusing,
    ):
        yield Servers(
            exo=Endpoint(exo.client, exo.model),
            reference=Endpoint(reference.client, reference.model, EXTRA),
            perturbed=Endpoint(wrong.client, wrong.model, EXTRA),
            prompts=prompts,
            check_text=check_text,
            check_ids=tokenizer.encode(check_text, add_special_tokens=True),
            seen=seen,
            refusing=Endpoint(refusing, wrong.model, EXTRA),
        )


def _assert_identical(report: Report) -> None:
    for result in report.prompts:
        summary = result.summary()
        assert summary["top1_agreement"] == 1.0, (result.prompt.name, summary)
        assert summary["abs_delta_max"] <= LOGPROB_TOLERANCE, (
            result.prompt.name,
            summary,
        )
        assert summary["kl_max"] <= LOGPROB_TOLERANCE, (result.prompt.name, summary)
        # The prompt's own token is reported by exo-lm at every position, and by the
        # reference wherever it is among its likeliest
        assert summary["own_compared"] > 0
        assert summary["own_abs_delta_max"] <= LOGPROB_TOLERANCE


def test_a_reference_with_prompt_logprobs_is_asked_every_position_and_agrees(
    servers: Servers,
) -> None:
    report = compare(servers.exo, servers.reference, servers.prompts)

    assert report.mode == "prompt_logprobs"
    for result in report.prompts:
        assert result.keys == "token_id"
        assert [r.position for r in result.positions] == list(
            range(1, len(result.prompt.tokens))
        )
        assert all(r.reference.own is not None for r in result.positions)
    _assert_identical(report)
    assert set(report.prompt("natural-480").bands()) == {"0-64", "64-512"}


def test_a_reference_asked_a_position_at_a_time_agrees(servers: Servers) -> None:
    """Forced, against a reference that has prompt_logprobs. Asked as vLLM is
    (return_tokens_as_token_ids), exo-lm names a generated token's likeliest by id."""
    report = compare(
        servers.exo,
        servers.reference,
        servers.per_position_prompts(),
        mode="per_position",
        max_positions=MAX_POSITIONS,
    )

    assert report.mode == "per_position"
    for result in report.prompts:
        assert result.keys == "token_id"
        assert [r.position for r in result.positions] == sample_positions(
            len(result.prompt.tokens), MAX_POSITIONS
        )
    _assert_identical(report)


def test_the_perturbed_reference_is_seen_to_differ(servers: Servers) -> None:
    report = compare(servers.exo, servers.perturbed, servers.prompts)

    assert report.mode == "prompt_logprobs"
    for result in report.prompts:
        summary = result.summary()
        assert summary["top1_agreement"] < 0.9, (result.prompt.name, summary)
        assert summary["disagreements"] > 0, (result.prompt.name, summary)
        assert summary["abs_delta_max"] > 0.5, (result.prompt.name, summary)
        assert summary["kl_mean"] > 0.01, (result.prompt.name, summary)


def test_a_reference_that_refuses_prompt_logprobs_is_asked_a_position_at_a_time(
    servers: Servers,
) -> None:
    """The perturbed reference, behind a refusal of prompt_logprobs: the mode is found by
    asking, and the difference is seen as it is with every position."""
    servers.seen.clear()
    report = compare(
        servers.exo,
        servers.refusing,
        servers.per_position_prompts(),
        max_positions=MAX_POSITIONS,
    )

    assert report.mode == "per_position"
    # One refused probe, the same probe without prompt_logprobs, then a request a position
    assert len(servers.seen) == 2 + sum(len(r.positions) for r in report.prompts)
    assert all(body["user"] == EXTRA["user"] for body in servers.seen)
    for result in report.prompts:
        summary = result.summary()
        assert summary["top1_agreement"] < 0.9, (result.prompt.name, summary)
        assert summary["abs_delta_max"] > 0.5, (result.prompt.name, summary)


def test_both_servers_tokenise_as_the_comparison_does(servers: Servers) -> None:
    for endpoint, name in ((servers.exo, "exo-lm"), (servers.reference, "reference")):
        check = check_tokenisation(
            endpoint, name, servers.check_text, servers.check_ids, prompt_logprobs=True
        )
        assert check.evidence == "prompt_logprobs"
        assert check.matches, check
    count_only = check_tokenisation(
        servers.reference,
        "reference",
        servers.check_text,
        servers.check_ids,
        prompt_logprobs=False,
    )
    assert count_only.evidence == "prompt_tokens"
    assert count_only.matches
    wrong = check_tokenisation(
        servers.reference,
        "reference",
        servers.check_text,
        [*servers.check_ids[:-1], (servers.check_ids[-1] + 1) % MODEL_VOCABULARY_SIZE],
        prompt_logprobs=True,
    )
    assert not wrong.matches


def test_the_report_holds_every_number(servers: Servers, tmp_path: Path) -> None:
    report = compare(servers.exo, servers.perturbed, servers.prompts[:2])
    path = tmp_path / "report.json"
    report.write(path)

    written = json.loads(path.read_text())
    assert written["mode"] == "prompt_logprobs"
    prompt = written["prompts"][1]
    assert prompt["summary"] == json.loads(json.dumps(report.prompts[1].summary()))
    assert set(prompt["bands"]) == {"0-64", "64-512"}
    assert len(prompt["positions"]) == len(report.prompts[1].positions)
    assert {"exo_top", "reference_top", "kl", "own"} <= set(prompt["positions"][0])
    table = report.table()
    assert "natural-96" in table and "64-512" in table


def test_sampled_positions_cover_the_head_the_windows_and_the_end() -> None:
    for length in (2, 65, 300, 1024, 8192, 20000):
        positions = sample_positions(length)
        assert positions == sorted(set(positions))
        assert positions[0] == 1 and positions[-1] == length - 1
        assert len(positions) == min(length - 1, 160)
        assert set(range(1, min(DENSE_HEAD, length - 1) + 1)) <= set(positions)
        for anchor in WINDOW_ANCHORS:
            window = range(anchor - WINDOW_HALF_WIDTH, anchor + WINDOW_HALF_WIDTH + 1)
            assert {p for p in window if p < length} <= set(positions)
    # Fewer places than the head and the windows ask for: thinned, still to the end
    thinned = sample_positions(8192, 50)
    assert len(thinned) == 50 and thinned[0] == 1 and thinned[-1] == 8191
    assert [name for name, _, _ in BANDS] == ["0-64", "64-512", "512-2048", "2048+"]


def test_tokens_named_by_id_are_read_as_ids() -> None:
    top: Mapping[str, float] = {
        "token_id:7": -0.1,
        "token_id:3": -2.5,
        "token_id:12": -3,
    }
    assert parse_top_logprobs(top, 2) == ({7: -0.1, 3: -2.5}, "token_id")
    assert parse_top_logprobs({"a": -1.0, "token_id:3": -0.5}, 5) == (
        {"token_id:3": -0.5, "a": -1.0},
        "text",
    )


def test_a_near_tie_is_told_from_a_disagreement() -> None:
    exo = NextToken({1: -0.70, 2: -0.75, 3: -3.0}, own=-0.75)
    tied = NextToken({2: -0.68, 1: -0.72, 3: -3.0}, own=-0.68)
    apart = NextToken({3: -0.1, 1: -4.0}, own=None)
    assert is_near_tie(exo, tied, margin=0.25)
    assert not is_near_tie(exo, apart, margin=0.25)
    same = compare_position(5, exo, exo, own=2)
    assert same.agree and same.kl == 0 and max(same.abs_deltas) == 0
    assert compare_position(5, exo, apart, own=2).kl > 1
