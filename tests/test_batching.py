"""Sequences decoding in one batch get what they get alone, for every architecture a family
registers.

Each architecture is run as its tiny checkpoint (tests/tiny.py), loaded as exo loads a
model, with its caches made as exo's generator makes them. Rows of different lengths join
and leave a running batch: first through the caches alone (tests/batching.py), which is the
arithmetic a cache must get right to be merged, extended and filtered, then through exo's own
decode batch, greedily, as requests do.

A tiny checkpoint's thresholds (its sliding windows, sparse-attention budgets and n-gram
sizes) sit below THRESHOLDS_BELOW, so the rows here start on either side of them and the
long ones run well past: the paths an architecture takes beyond one are in these tests. An
architecture with a threshold that cannot sit there (Architecture.tiny_late_threshold) has
one more row, which crosses it in the batch.

A prompt scored as it is prefilled (a completion's prompt_logprobs) is scored as the model's
own logits on the whole prompt at once say, in chunks that start on either side of the
thresholds, and the request decodes from that prefill as it does from any other.
"""

from collections.abc import Sequence
from typing import Any, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest

from exo.engine.cache import make_kv_cache
from exo.engine.generator.batch_generate import clamp_rotating_caches
from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.generator.generate import scored_prefill
from exo.engine.models.family import Architecture
from exo.engine.models.registry import FAMILIES
from exo.engine.types import Model
from exo.engine.utils_mlx import load_model_checked, run_post_load
from tests.batching import assert_batch_matches_alone, device_tolerance, random_rows
from tests.tiny import MODEL_VOCABULARY_SIZE, tiny_marks, write_tiny_checkpoint

# Every tiny_config's thresholds sit below this many tokens (Architecture.tiny_config): the
# rows below are built around it. Each set of rows has one whose cache is past it before it
# joins the batch, and one that starts under it and crosses it in the batch.
THRESHOLDS_BELOW = 40
# (length, tokens its own cache takes first, the step it joins the batch at)
ROWS_ONE_TOKEN_A_STEP = [
    # Its cache past every threshold before it joins
    (64, 41, 0),
    # Short, and leaves early
    (14, 1, 0),
    # Crosses every threshold in the batch
    (48, 2, 0),
    # An empty cache, joining a batch under way
    (52, 0, 3),
    # Joins late, leaves before the others
    (25, 10, 8),
]
ROWS_SEVERAL_TOKENS_A_STEP = [(64, 41, 0), (47, 5, 0), (58, 19, 1), (33, 0, 2)]
for _rows in (ROWS_ONE_TOKEN_A_STEP, ROWS_SEVERAL_TOKENS_A_STEP):
    assert any(prefilled > THRESHOLDS_BELOW for _, prefilled, _ in _rows)
    assert any(prefilled < THRESHOLDS_BELOW < n for n, prefilled, _ in _rows)
# How far a row with a late threshold (Architecture.tiny_late_threshold) runs on either
# side of it in the batch
LATE_THRESHOLD_MARGIN = 8
# The batch empties at step 7 and a row joins an empty batch at step 10
ROWS_THAT_EMPTY_THE_BATCH = [(20, 13, 0), (60, 50, 10)]
# Requests to exo's decode batch: (prompt length, tokens to generate, the step it joins
# at). The third's prompt is past every threshold; the first crosses them as it decodes.
REQUESTS = [(30, 40, 0), (9, 12, 0), (47, 25, 6), (3, 30, 15), (21, 8, 15)]

# A scored prefill's chunks: none a multiple of another threshold, so that its chunks start on
# either side of them
SCORED_CHUNK = 7
# The likeliest tokens a scored prefill reports at each position
SCORED_TOP_K = 5
# How far past the last threshold a scored prompt goes, and how many tokens its request
# generates after it
SCORED_MARGIN = 2 * LATE_THRESHOLD_MARGIN
SCORED_MAX_TOKENS = 6

# Architectures expected to get rows wrong when rows at different positions share a batch,
# by model_type, and why. Strict: one that gets them right after all fails until taken out.
RAGGED_BATCH_XFAIL = {
    "minimax_m3_vl": "mlx-lm's MiniMax M3 indexer cuts key blocks over the batch's cache "
    "slots, so a left-padded row is given other blocks than it is alone",
}


def _architectures() -> list[Any]:
    return [
        pytest.param(
            architecture, id=architecture.model_type, marks=tiny_marks(architecture)
        )
        for family in FAMILIES
        for architecture in family.architectures
    ]


def _expect_ragged_batches_to_fail(
    request: pytest.FixtureRequest, architecture: Architecture
) -> None:
    """Marks the test, which puts rows at different positions in one batch, as expected to
    fail for an architecture in RAGGED_BATCH_XFAIL."""
    reason = RAGGED_BATCH_XFAIL.get(architecture.model_type)
    if reason is not None:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.fixture(scope="module", params=_architectures())
def architecture(request: pytest.FixtureRequest) -> Architecture:
    under_test: Architecture = request.param
    return under_test


@pytest.fixture(scope="module")
def model(
    architecture: Architecture, tmp_path_factory: pytest.TempPathFactory
) -> Model:
    """The architecture's tiny checkpoint, loaded as exo loads a model on one rank: its
    sanitize and its family's post-load step run."""
    # A directory whose name says nothing of the model, as in tests/test_sharding.py:
    # its family is its config.json model_type's
    directory = tmp_path_factory.mktemp(architecture.model_type) / "checkpoint"
    write_tiny_checkpoint(architecture, directory)
    loaded = load_model_checked(directory)
    mx.eval(loaded.parameters())
    run_post_load(loaded, directory)
    return cast(Model, loaded)


def _late_row(architecture: Architecture) -> list[tuple[int, int, int]]:
    """The row (length, prefilled, joins_at) that crosses the architecture's late
    threshold in the batch, if it has one: its cache takes its tokens up to a little before
    the threshold, and it joins a batch under way."""
    threshold = architecture.tiny_late_threshold
    if threshold is None:
        return []
    assert threshold > THRESHOLDS_BELOW, (
        "a threshold below THRESHOLDS_BELOW is not late"
    )
    # The threshold's token, the threshold-th, is at index threshold - 1
    return [
        (threshold + LATE_THRESHOLD_MARGIN, threshold - 1 - LATE_THRESHOLD_MARGIN, 3)
    ]


def _assert_batch_matches_alone(
    model: Model, shapes: Sequence[tuple[int, int, int]], stride: int = 1
) -> int:
    return assert_batch_matches_alone(
        lambda inputs, cache: model(inputs, cache=cache),
        lambda: list(make_kv_cache(model)),
        random_rows(MODEL_VOCABULARY_SIZE, shapes),
        tolerance=device_tolerance(),
        stride=stride,
    )


def test_rows_join_and_leave_one_token_a_step(
    model: Model, architecture: Architecture, request: pytest.FixtureRequest
) -> None:
    """Rows at different positions, some with empty caches, joining a batch under way and
    leaving it, each fed its tokens one a step; their caches took their prompts in chunks.
    With a late threshold, one more row crosses it."""
    _expect_ragged_batches_to_fail(request, architecture)
    steps = _assert_batch_matches_alone(
        model, [*ROWS_ONE_TOKEN_A_STEP, *_late_row(architecture)]
    )
    assert steps > 0


def test_rows_join_and_leave_several_tokens_a_step(
    model: Model, architecture: Architecture, request: pytest.FixtureRequest
) -> None:
    """Rows at different positions fed three tokens in one call: in each row, windows
    slide and groups close at different tokens of the call."""
    _expect_ragged_batches_to_fail(request, architecture)
    steps = _assert_batch_matches_alone(model, ROWS_SEVERAL_TOKENS_A_STEP, stride=3)
    assert steps > 0


def test_a_batch_that_empties_takes_rows_again(model: Model) -> None:
    """One row at a time: the first leaves the batch before the second, whose cache is past
    every threshold, joins it."""
    _assert_batch_matches_alone(model, ROWS_THAT_EMPTY_THE_BATCH)


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def _alone(model: Model, prompt: list[int], max_tokens: int) -> list[int]:
    cache = make_kv_cache(model)
    logits = model(mx.array([prompt]), cache=cache)
    tokens: list[int] = []
    for _ in range(max_tokens):
        tokens.append(int(mx.argmax(logits[0, -1]).item()))
        logits = model(mx.array([tokens[-1:]]), cache=cache)
    return tokens


def test_requests_join_and_leave_exos_decode_batch(
    model: Model, architecture: Architecture, request: pytest.FixtureRequest
) -> None:
    """exo's decode batch, greedy: requests that join and leave a running batch get the
    tokens they get alone."""
    _expect_ragged_batches_to_fail(request, architecture)
    prompts = [
        row.tokens
        for row in random_rows(
            MODEL_VOCABULARY_SIZE, [(length, 0, 0) for length, _, _ in REQUESTS]
        )
    ]
    expected = [
        _alone(model, prompt, max_tokens)
        for prompt, (_, max_tokens, _) in zip(prompts, REQUESTS, strict=True)
    ]

    batch = DecodeBatch(model, frozenset())
    generated: dict[int, list[int]] = {}
    uids: dict[int, int] = {}
    most_rows = 0
    step = 0
    while len(batch) or step <= max(at for _, _, at in REQUESTS):
        for i, (_, max_tokens, at) in enumerate(REQUESTS):
            if at != step:
                continue
            # As exo.engine.generator.batch_generate: the request's own cache takes its
            # prompt but for the last two tokens
            cache = make_kv_cache(model)
            mx.eval(model(mx.array([prompts[i][:-2]]), cache=cache))
            clamp_rotating_caches(cache)
            uids[i] = batch.add(prompts[i][-2:], cache, _greedy, [], max_tokens, None)
            generated[uids[i]] = []
        most_rows = max(most_rows, len(batch))
        for token in batch.step(want_top_k=False):
            generated[token.uid].append(token.token)
        step += 1

    assert most_rows >= 3
    for i, tokens in enumerate(expected):
        assert generated[uids[i]] == tokens, f"request {i}"


def _scored_prompt(architecture: Architecture) -> list[int]:
    """Random tokens past the architecture's last threshold"""
    length = (
        max(THRESHOLDS_BELOW, architecture.tiny_late_threshold or 0) + SCORED_MARGIN
    )
    return random_rows(MODEL_VOCABULARY_SIZE, [(length, 0, 0)])[0].tokens


def _log_softmax(logits: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    logprobs: npt.NDArray[np.float64] = shifted - np.log(
        np.exp(shifted).sum(axis=-1, keepdims=True)
    )
    return logprobs


def test_a_scored_prefill_reports_the_models_own_logits(
    model: Model, architecture: Architecture
) -> None:
    """At every position of the prompt, the likeliest tokens and the next token's
    log-probability and rank are those of the model's logits on the whole prompt in one
    call, up to rounding: the prefill's chunks are a different sum of the same numbers.
    Where rounding could reorder two tokens (their log-probabilities within the tolerance of
    each other), either order is the model's."""
    prompt = _scored_prompt(architecture)
    logits = model(mx.array([prompt[:-1]]), cache=make_kv_cache(model))[0]
    expected_logits = np.array(logits.astype(mx.float32), dtype=np.float64)
    expected = _log_softmax(expected_logits)

    _, scores = scored_prefill(
        model,
        mx.array(prompt),
        make_kv_cache(model),
        None,
        SCORED_TOP_K,
        SCORED_CHUNK,
        None,
        None,
    )

    ids = np.array(scores.ids)
    logprobs = np.array(scores.logprobs)
    assert ids.shape == logprobs.shape == (len(prompt) - 1, SCORED_TOP_K + 1)
    for at, token in enumerate(prompt[1:]):
        row = expected[at]
        tolerance = device_tolerance() * max(
            float(np.abs(expected_logits[at]).max()), 1.0
        )
        top_ids, rank = ids[at, :SCORED_TOP_K], int(ids[at, SCORED_TOP_K])
        # The likeliest, in order: each as likely as the token the model puts there
        for got, want in zip(top_ids, np.argsort(-row)[:SCORED_TOP_K], strict=True):
            assert abs(row[got] - row[want]) <= tolerance, (at, top_ids)
        np.testing.assert_allclose(
            logprobs[at, :SCORED_TOP_K], row[top_ids], atol=tolerance
        )
        # The next token: its log-probability, and its rank as vLLM counts it (the tokens
        # at least as likely as it), give or take the tokens all but tied with it
        assert logprobs[at, SCORED_TOP_K] == pytest.approx(row[token], abs=tolerance)
        surely_ahead = int((row > row[token] + tolerance).sum())
        perhaps_ahead = int((row >= row[token] - tolerance).sum())
        assert surely_ahead + 1 <= rank <= perhaps_ahead, (at, token, rank)


def test_a_request_decodes_from_a_scored_prefill_as_it_does_alone(
    model: Model, architecture: Architecture
) -> None:
    """A scored prefill leaves the cache one token short of the prompt, not two as prefill
    does: the request joins exo's decode batch with its last token, and greedily generates
    what the model generates alone."""
    prompt = _scored_prompt(architecture)
    cache = make_kv_cache(model)
    scored_prefill(
        model, mx.array(prompt), cache, None, SCORED_TOP_K, SCORED_CHUNK, None, None
    )
    clamp_rotating_caches(cache)

    batch = DecodeBatch(model, frozenset())
    batch.add(prompt[-1:], cache, _greedy, [], SCORED_MAX_TOKENS, None)
    generated: list[int] = []
    while len(batch):
        generated.extend(step.token for step in batch.step(want_top_k=False))

    assert generated == _alone(model, prompt, SCORED_MAX_TOKENS)
