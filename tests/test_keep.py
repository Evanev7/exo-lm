"""A pass cut short leaves the caches as a pass over the tokens that stood would, each row at
its own token, for every architecture a family registers.

Rows of different lengths are fed several tokens a step, of which the first few are the
row's own and the rest are not. How many are differs from row to row and from step to step.
Whatever a cache keeps of a token that did not stand shows in the logits after it.
"""

from collections.abc import Sequence
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from exo.engine.caches.batch import (
    BatchCache,
    BatchKV,
    batched,
)
from exo.engine.caches.prefix import make_kv_cache
from exo.engine.caches.recurrent import RecurrentCache
from exo.engine.generator.batch_generate import clamp_rotating_caches
from exo.engine.models.family import Architecture
from exo.engine.models.registry import FAMILIES
from exo.engine.types import Model
from exo.engine.utils_mlx import load_model_checked, run_post_load
from tests.batching import device_tolerance
from tests.tiny import MODEL_VOCABULARY_SIZE, tiny_marks, write_tiny_checkpoint

# How many tokens a row's own cache holds when it joins: on either side of the tiny
# checkpoints' thresholds (tests/test_batching.py), which the rows cross, and none
STARTS = [30, 3, 50, 0]
# The step at which the last of them joins the others, and at which the first leaves
JOINS_AT, LEAVES_AT = 3, 9
STEPS = 14


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(
            architecture, id=architecture.model_type, marks=tiny_marks(architecture)
        )
        for family in FAMILIES
        for architecture in family.architectures
    ],
)
def model(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Model:
    architecture: Architecture = request.param
    directory = tmp_path_factory.mktemp(architecture.model_type) / "checkpoint"
    write_tiny_checkpoint(architecture, directory)
    loaded = load_model_checked(directory)
    mx.eval(loaded.parameters())
    run_post_load(loaded, directory)
    return cast(Model, loaded)


def _merged(model: Model, tokens: list[int]) -> list[BatchCache]:
    """A batch's cache of one row, which was fed these tokens"""
    cache = make_kv_cache(model)
    if tokens:
        mx.eval(model(mx.array([tokens]), cache=cache))
    clamp_rotating_caches(cache)
    return [batched(entry) for entry in cache]


def _worst(model: Model, plan: Sequence[tuple[int, Sequence[int]]]) -> float:
    """The rows go through `plan`: at each step, the tokens each row is fed and how many of
    them each row (of all, in the batch or not) keeps. The furthest any logits were from
    the row's alone, as a fraction of its largest logit (or of 1)."""
    rng = np.random.default_rng(0)
    rows = range(len(STARTS))
    sequences = [
        rng.integers(
            0, MODEL_VOCABULARY_SIZE, start + sum(kept[row] for _, kept in plan)
        ).tolist()
        for row, start in enumerate(STARTS)
    ]
    alone = [
        model(mx.array([tokens]), cache=make_kv_cache(model))[0] for tokens in sequences
    ]
    mx.eval(*alone)
    batch: list[BatchCache] = []
    active: list[int] = []
    fed = list(STARTS)
    worst = 0.0
    for step, (length, kept) in enumerate(plan):
        for row in rows:
            if step != (JOINS_AT if row == rows[-1] else 0):
                continue
            merged = _merged(model, sequences[row][: fed[row]])
            if batch:
                for ours, theirs in zip(batch, merged, strict=True):
                    ours.extend(theirs)
            else:
                batch = merged
            active.append(row)
        if step == LEAVES_AT:
            active.remove(0)
            for entry in batch:
                entry.filter([1, 2, 3])
        counts = [kept[row] for row in active]
        inputs = [
            sequences[row][fed[row] : fed[row] + count]
            + rng.integers(0, MODEL_VOCABULARY_SIZE, length - count).tolist()
            for row, count in zip(active, counts, strict=True)
        ]
        logits = model(mx.array(inputs), cache=batch)
        mx.eval(logits)
        for entry in batch:
            entry.keep(counts)
        for at, (row, count) in enumerate(zip(active, counts, strict=True)):
            expected = alone[row][fed[row] : fed[row] + count]
            difference = mx.abs(logits[at, :count] - expected).max().item()
            scale = max(mx.abs(expected).max().item(), 1.0)
            # A NaN is no match, and max() would let one by
            assert np.isfinite(difference), f"step {step}, row {row}: {difference}"
            worst = max(worst, difference / scale)
            fed[row] += count
    return worst


def _uneven(seed: int, lengths: Sequence[int]) -> list[tuple[int, list[int]]]:
    rng = np.random.default_rng(seed)
    return [
        (length, rng.integers(1, length + 1, len(STARTS)).tolist())
        for length in (lengths[step % len(lengths)] for step in range(STEPS))
    ]


@pytest.mark.parametrize(
    "plan",
    [
        # Steps of one token among them, which nothing is refused of: a sliding window's
        # cache writes those round its end
        pytest.param(_uneven(1, [5, 4, 1, 1, 3, 5]), id="uneven"),
        # Every row the same: nothing moves, the last columns go
        pytest.param(
            [(5, [2 + step % 3] * len(STARTS)) for step in range(STEPS)], id="even"
        ),
        # One row takes all, another one token, in turns
        pytest.param(
            [(5, [5, 1, 5, 1] if step % 2 else [1, 5, 1, 5]) for step in range(STEPS)],
            id="in_turns",
        ),
    ],
)
def test_rows_keep_their_own_tokens_of_a_pass(
    model: Model, plan: list[tuple[int, list[int]]]
) -> None:
    assert _worst(model, plan) <= device_tolerance()


def test_rows_that_take_turns_gain_no_padding() -> None:
    """A batch's keys are as wide as its longest row, however unevenly the rows went."""
    cache = BatchKV([0, 0])
    sent = [0, 0]
    for step in range(40):
        fed = mx.array(
            [[[[1000 * r + n + i] for i in range(4)]] for r, n in enumerate(sent)]
        )
        cache.update_and_fetch(fed, fed)
        counts = [4, 1] if step % 2 else [1, 4]
        cache.keep(counts)
        sent = [n + count for n, count in zip(sent, counts, strict=True)]
        assert cache._idx == max(sent)
    assert cache.keys is not None
    for row, count in enumerate(sent):
        kept = cast(
            list[float],
            cache.keys[row, 0, cache._idx - count : cache._idx, 0].tolist(),
        )
        assert kept == [1000 * row + i for i in range(count)]


def test_a_pass_keeps_a_token_of_every_row() -> None:
    cache = BatchKV([0, 0])
    fed = mx.zeros((2, 1, 3, 1))
    cache.update_and_fetch(fed, fed)
    for counts in ([0, 2], [1, 4]):
        with pytest.raises(ValueError, match="of a pass of 3"):
            cache.keep(counts)


def test_a_recurrent_layer_writes_its_cache_by_tail_and_fold() -> None:
    """Not by itself: `keep` could not cut short what it was not told of."""
    with pytest.raises(TypeError, match="tail"):
        RecurrentCache(1)[0] = mx.zeros((1, 1))


def test_a_cache_that_keeps_more_than_mlx_lms_says_what_its_batch_is() -> None:
    """A subclass of one of mlx-lm's caches that isn't a SequenceCache is refused, not taken
    for the class it extends, whose batch cache would drop what it added."""

    class KeepsMore(KVCache):
        pass

    with pytest.raises(ValueError, match="does not support batching"):
        batched(KeepsMore())
