"""The sequences decoding together: one forward pass a step for all of them.

A request joins once its prompt is in its cache but for its last tokens (exo.engine.generator.
batch_generate does that, one request at a time), and leaves when it ends. The caches do the
hard part: mlx-lm's cache classes merge a sequence's cache into a batch's, and filter rows out.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import mlx.core as mx

from exo.engine.types import KVCacheType, Model

_TOP_K = 20
_CLEAR_CACHE_EVERY_STEPS = 512

Sampler = Callable[[mx.array], mx.array]
LogitsProcessor = Callable[[mx.array, mx.array], mx.array]
# The top _TOP_K token ids and their log-probs, best first, and the sampled token's log-prob
TopK = tuple[list[int], list[float], float]


@dataclass(eq=False)
class _Row:
    uid: int
    sampler: Sampler
    logits_processors: list[LogitsProcessor]
    max_tokens: int
    # The last tokens of its prompt still to be fed to the model, in place of sampled ones
    prompt: list[int]
    # How many of the tokens it is fed next are its prompt's: those steps are not reported
    prompt_steps: int
    # The last tokens in its cache (those the logits processors read), of those it was fed
    tokens: deque[int]
    generated: int = 0


@dataclass(frozen=True)
class Step:
    """One sequence's token of a step. logprobs is its row of the step's log-probs; top_k is
    there when the step before was asked for it."""

    uid: int
    token: int
    logprobs: mx.array
    top_k: TopK | None
    finish_reason: Literal["stop", "length"] | None


def _lazy_cache_metadata(cache: list[object]) -> list[mx.array]:
    """The arrays a cache moves on lazily at every step (left padding, lengths, offsets, an
    indexer's keys). Decode doesn't read them all, and one that is never evaluated chains every
    update onto the last, each holding a Metal buffer: MiniMax M3 reached Metal's resource
    limit after about 8,000 steps of a batch that never emptied."""
    arrays: list[mx.array] = []
    for entry in cache:
        sub_caches = cast(list[object] | None, getattr(entry, "caches", None))
        if sub_caches is not None:
            arrays.extend(_lazy_cache_metadata(sub_caches))
            continue
        # index_keys: Qwen Sparse Attention's, which it reads only past its budget
        for name in ("left_padding", "lengths", "offset", "index_keys"):
            value = cast(object, getattr(entry, name, None))
            if isinstance(value, mx.array):
                arrays.append(value)
    return arrays


@dataclass(eq=False)
class DecodeBatch:
    model: Model
    stop_tokens: frozenset[int]

    _rows: list[_Row] = field(default_factory=list, init=False)
    # The rows' caches, batched: mlx-lm's batch cache classes, which have no common type
    _cache: list[Any] = field(default_factory=list[Any], init=False)
    # The step being computed: the token each row is fed next, and the log-probs it was
    # sampled from ([rows, vocabulary]; rows that joined since have none yet)
    _tokens: mx.array | None = field(default=None, init=False)
    _logprobs: mx.array | None = field(default=None, init=False)
    # ... and, when it was asked for, each row's top-k: by uid, (ids, log-probs, sampled's)
    _top_k: tuple[list[int], mx.array, mx.array, mx.array] | None = field(
        default=None, init=False
    )
    _cancelled: set[int] = field(default_factory=set, init=False)
    _next_uid: int = field(default=0, init=False)
    _steps: int = field(default=0, init=False)

    def __len__(self) -> int:
        return len(self._rows)

    def add(
        self,
        last_tokens: list[int],
        cache: KVCacheType,
        sampler: Sampler,
        logits_processors: list[LogitsProcessor],
        max_tokens: int,
        history: int | None,
    ) -> int:
        """A sequence joins: its cache holds its prompt but for `last_tokens`, which the
        batch's next steps feed it along with the other rows' sampled tokens, so that joining
        costs no forward pass of its own. Returns the uid its steps will carry.

        `history` is how many of its last tokens its logits processors read (None: all)."""
        row = _Row(
            self.new_uid(),
            sampler,
            logits_processors,
            max_tokens,
            prompt=last_tokens[1:],
            prompt_steps=len(last_tokens),
            tokens=deque(maxlen=history),
        )
        merged: list[Any] = []
        for entry in cast(list[Any], cache):
            if not hasattr(entry, "merge"):
                raise ValueError(
                    f"{type(entry)} does not support batching with history"
                )
            merged.append(entry.merge([entry]))
        first = mx.array(last_tokens[:1])
        if self._tokens is None:
            self._cache, self._tokens = merged, first
        else:
            for ours, theirs in zip(self._cache, merged, strict=True):
                ours.extend(theirs)
            self._tokens = mx.concatenate(
                [self._tokens, first.astype(self._tokens.dtype)]
            )
        self._rows.append(row)
        return row.uid

    def new_uid(self) -> int:
        """A uid no sequence of this batch has or will have: for a request that ends without
        joining it, whose reply goes out with the batch's"""
        uid = self._next_uid
        self._next_uid += 1
        return uid

    def cancel(self, uid: int) -> None:
        """The sequence ends at the next step, as one that reached its token limit does, and
        its token of that step is not reported. It is not taken out of the batch here:
        removing a sequence between steps deadlocked pipeline-parallel ranks."""
        self._cancelled.add(uid)

    def step(self, want_top_k: bool) -> list[Step]:
        """Report the step that was being computed and start the next. `want_top_k` asks for
        the next step's top-k."""
        inputs, logprobs, top_k = self._tokens, self._logprobs, self._top_k
        if inputs is None:
            return []
        rows = self._rows
        sampled, self._logprobs = self._forward(inputs, self._cache, rows)
        # A row still in its prompt is fed the prompt's next token, whatever was sampled
        prompted = [i for i, row in enumerate(rows) if row.prompt]
        if prompted:
            sampled[mx.array(prompted)] = mx.array(
                [rows[i].prompt.pop(0) for i in prompted], dtype=sampled.dtype
            )
        self._tokens = sampled
        self._top_k = None
        lazy: list[mx.array] = _lazy_cache_metadata(self._cache)
        if want_top_k:
            k = min(_TOP_K, self._logprobs.shape[1])
            indices = mx.argpartition(-self._logprobs, k, axis=1)[:, :k]
            values = mx.take_along_axis(self._logprobs, indices, axis=1)
            order = mx.argsort(-values, axis=1)
            indices = mx.take_along_axis(indices, order, axis=1)
            values = mx.take_along_axis(values, order, axis=1)
            selected = self._logprobs[mx.arange(len(rows)), sampled]
            self._top_k = ([row.uid for row in rows], indices, values, selected)
            lazy += [indices, values, selected]
        mx.async_eval(sampled, self._logprobs, *lazy)
        mx.eval(inputs, *([] if logprobs is None else [logprobs]))

        steps: list[Step] = []
        keep: list[int] = []
        for i, (row, token) in enumerate(
            zip(rows, cast(list[int], inputs.tolist()), strict=True)
        ):
            row.tokens.append(token)
            if row.uid in self._cancelled:
                self._cancelled.discard(row.uid)
                continue
            if row.prompt_steps:
                row.prompt_steps -= 1
                keep.append(i)
                continue
            # A row that reports has been through a forward pass: it has log-probs
            assert logprobs is not None
            row.generated += 1
            finish_reason: Literal["stop", "length"] | None = None
            if row.generated >= row.max_tokens:
                finish_reason = "length"
            if token in self.stop_tokens:
                finish_reason = "stop"
            if finish_reason is None:
                keep.append(i)
            row_top_k: TopK | None = None
            if top_k is not None and row.uid in top_k[0]:
                at = top_k[0].index(row.uid)
                row_top_k = (
                    cast(list[int], top_k[1][at].tolist()),
                    cast(list[float], top_k[2][at].tolist()),
                    float(top_k[3][at].item()),
                )
            steps.append(Step(row.uid, token, logprobs[i], row_top_k, finish_reason))

        if len(keep) < len(rows):
            self._keep(keep)
        self._steps += 1
        if self._steps % _CLEAR_CACHE_EVERY_STEPS == 0:
            mx.clear_cache()
        return steps

    def _keep(self, keep: list[int]) -> None:
        """Only these rows go on."""
        self._rows = [self._rows[i] for i in keep]
        if not keep:
            self._cache, self._tokens, self._logprobs, self._top_k = (
                [],
                None,
                None,
                None,
            )
            return
        assert self._tokens is not None and self._logprobs is not None
        for entry in self._cache:
            entry.filter(keep)
        rows = mx.array(keep)
        self._tokens, self._logprobs = self._tokens[rows], self._logprobs[rows]

    def _forward(
        self, inputs: mx.array, cache: list[Any], rows: list[_Row]
    ) -> tuple[mx.array, mx.array]:
        """Run the rows' tokens through the model and sample each row's next: the sampled
        tokens and the log-probs they were sampled from, neither evaluated yet."""
        logits = self.model(inputs[:, None], cache=cache)[:, -1, :]
        if any(row.logits_processors for row in rows):
            processed: list[mx.array] = []
            for i, row in enumerate(rows):
                row_logits = logits[i : i + 1]
                if row.logits_processors:
                    # The tokens it was fed before, then the one it is fed now, as mlx-lm's
                    # generate_step passes them
                    tokens = mx.concatenate(
                        [
                            mx.array(list(row.tokens), dtype=inputs.dtype),
                            inputs[i : i + 1],
                        ]
                    )
                    for processor in row.logits_processors:
                        row_logits = processor(tokens, row_logits)
                processed.append(row_logits)
            logits = mx.concatenate(processed, axis=0)

        # Normalise in float32. In bfloat16 the log-probs of the likeliest tokens are
        # rounded to steps of up to 0.125 and close candidates tie, which changes what
        # greedy and top-k sampling pick and what the API reports as log-probs.
        logits = logits.astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sampled = mx.concatenate(
            [row.sampler(logprobs[i : i + 1]) for i, row in enumerate(rows)], axis=0
        )
        return sampled, logprobs
