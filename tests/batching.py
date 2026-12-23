"""Sequences decoding in one batch against each decoding alone: what a model's caches must
get right to merge into a batch, be extended by another and be filtered out of one."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from exo.engine.caches.batch import batched
from exo.engine.media import MediaPrompt

# (tokens, cache) and, by name, what a prompt with media adds to the model's call
Forward = Callable[..., mx.array]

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
    joins (in chunks of `chunk`), and the step of the batch it joins at. With `media`, its
    tokens are that prompt's, and those the batch feeds are text."""

    tokens: list[int]
    prefilled: int
    joins_at: int
    chunk: int = 1 << 30
    media: MediaPrompt | None = None

    def given(self, start: int, end: int) -> Mapping[str, mx.array | int]:
        """What the model's call takes besides tokens[start:end] and the row's cache."""
        return {} if self.media is None else self.media.model_inputs(start, end)

    @property
    def position_gap(self) -> int:
        return 0 if self.media is None else self.media.position_gap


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
    given = row.given(0, len(row.tokens))
    logits = forward(mx.array([row.tokens]), make_cache(), **given)[0]
    mx.eval(logits)
    return logits


def _prefilled(
    forward: Forward, make_cache: Callable[[], list[Any]], row: Row
) -> list[Any]:
    cache = make_cache()
    for start in range(0, row.prefilled, row.chunk):
        end = min(start + row.chunk, row.prefilled)
        given = row.given(start, end)
        mx.eval(forward(mx.array([row.tokens[start:end]]), cache, **given))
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
    for row in rows:
        fed_by_batch = len(row.tokens) - row.prefilled
        assert row.media is None or row.media.ends_in_text(fed_by_batch)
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
            merged = [batched(entry) for entry in _prefilled(forward, make_cache, row)]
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
            # As exo.engine.generator.decode_batch gives it: only when a row has one
            gaps = [rows[i].position_gap for i in active]
            given = {"position_gap": mx.array(gaps)} if any(gaps) else {}
            logits = forward(inputs, batch, **given)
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
