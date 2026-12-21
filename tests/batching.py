"""Sequences decoding in one batch against each decoding alone: what a model's caches must
get right to merge into a batch, be extended by another and be filtered out of one."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

Forward = Callable[[mx.array, list[Any]], mx.array]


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
    tolerance: float = 2e-4,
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
