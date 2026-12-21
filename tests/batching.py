"""Sequences decoding in one batch against each decoding alone: what a model's caches must
get right to merge into a batch, be extended by another and be filtered out of one."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

Forward = Callable[[mx.array, list[Any]], mx.array]

# How far a row's logits in a batch may be from the row's logits alone, as a fraction of its
# largest logit (or of 1): the two are different sums of the same numbers.
TOLERANCE = 2e-4
# On an Apple GPU, MLX takes a different kernel for each shape (a vector kernel for one
# token's attention, GEMV for one row), so the two sums round differently, and a tiny
# checkpoint magnifies that: an element rounds to the other side of a step of deepseek v4's
# and v4.1's simulated fp8 and fp4, or of muse_spark's casts to bfloat16, and qwen3_5's
# gated delta outputs near zero go through an RMSNorm. Measured on an M4 (e13) on 2026-12-21,
# over test_batching's rows: the worst is deepseek_v41's 1.75e-3 (3e-6 with its fp8 and fp4
# simulation off). This is twice that, rounded up.
METAL_TOLERANCE = 4e-3


def device_tolerance() -> float:
    """TOLERANCE, or METAL_TOLERANCE on the GPU"""
    return METAL_TOLERANCE if mx.default_device() == mx.gpu else TOLERANCE


@dataclass(frozen=True)
class Row:
    """One sequence of a batch: its tokens, how many of them its own cache takes before it
    joins (in chunks of `chunk`), and the step of the batch it joins at."""

    tokens: list[int]
    prefilled: int
    joins_at: int
    chunk: int = 1 << 30


def random_rows(
    vocab_size: int, shapes: Sequence[tuple[int, int, int]], seed: int = 0
) -> list[Row]:
    """Rows of random tokens from (length, prefilled, joins_at)."""
    rng = np.random.default_rng(seed)
    return [
        Row(rng.integers(0, vocab_size, length).tolist(), prefilled, joins_at, chunk=7)
        for length, prefilled, joins_at in shapes
    ]


def _alone(forward: Forward, make_cache: Callable[[], list[Any]], row: Row) -> mx.array:
    """The logits (L, vocabulary) of the row's tokens, fed to the model in one call."""
    logits = forward(mx.array([row.tokens]), make_cache())[0]
    mx.eval(logits)
    return logits


def _prefilled(
    forward: Forward, make_cache: Callable[[], list[Any]], row: Row
) -> list[Any]:
    cache = make_cache()
    for start in range(0, row.prefilled, row.chunk):
        end = min(start + row.chunk, row.prefilled)
        mx.eval(forward(mx.array([row.tokens[start:end]]), cache))
    return cache


def assert_batch_matches_alone(
    forward: Forward,
    make_cache: Callable[[], list[Any]],
    rows: Sequence[Row],
    tolerance: float = TOLERANCE,
    stride: int = 1,
) -> int:
    """Decode the rows together, `stride` tokens a step, each joining at its step and
    leaving when it has fewer than that left, and check every step's logits against the
    row decoding alone. Returns the number of steps that ran with rows at different
    positions."""
    expected = [_alone(forward, make_cache, row) for row in rows]
    batch: list[Any] = []
    active: list[int] = []  # the rows in the batch, in its order
    fed = {i: row.prefilled for i, row in enumerate(rows)}
    ragged_steps = 0
    step = 0
    while active or any(row.joins_at >= step for row in rows):
        for i, row in enumerate(rows):
            if row.joins_at != step:
                continue
            merged = [
                entry.merge([entry]) for entry in _prefilled(forward, make_cache, row)
            ]
            if active:
                for ours, theirs in zip(batch, merged, strict=True):
                    ours.extend(theirs)
            else:
                batch = merged
            active.append(i)
        if active:
            inputs = mx.array(
                [rows[i].tokens[fed[i] : fed[i] + stride] for i in active]
            )
            logits = forward(inputs, batch)
            mx.eval(logits)
            if len({fed[i] for i in active}) > 1:
                ragged_steps += 1
            for at, i in enumerate(active):
                alone = expected[i][fed[i] : fed[i] + stride]
                difference = mx.abs(logits[at] - alone).max().item()
                scale = mx.abs(alone).max().item()
                assert difference <= tolerance * max(scale, 1.0), (
                    f"row {i} from token {fed[i]} (step {step}, with rows {active}): "
                    f"off by {difference}"
                )
                fed[i] += stride
            keep = [
                at
                for at, i in enumerate(active)
                if fed[i] + stride <= len(rows[i].tokens)
            ]
            if len(keep) < len(active):
                active = [active[at] for at in keep]
                if keep:
                    for entry in batch:
                        entry.filter(keep)
                else:
                    batch = []
        step += 1
    assert all(len(row.tokens) - fed[i] < stride for i, row in enumerate(rows))
    return ragged_steps
