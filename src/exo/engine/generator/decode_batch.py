"""The sequences decoding together: one forward pass a step for all of them.

A request joins once its prompt is in its cache but for its last tokens (exo.engine.generator.
batch_generate does that, one request at a time), and leaves when it ends. The caches do the
hard part (exo.engine.caches.batch): they take a sequence's cache in as a row, let rows go, and
keep of a pass what each row says.

With a drafter (exo.engine.drafters), a step takes several tokens of every sequence: the model
is run on each row's next token and the drafter's guesses at those after it, and a guess stands
for as long as it is the token the sequence's own sampler picks. How many do differs from row to
row; the caches then keep each row's own.
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import mlx.core as mx

from exo.engine.caches.batch import BatchCache, batched
from exo.engine.drafters.drafter import DraftBatch, DraftPrompt
from exo.engine.models.taps import LayerOutputs
from exo.engine.types import KVCacheType, Model

_TOP_K = 20
_CLEAR_CACHE_EVERY_STEPS = 512

Sampler = Callable[[mx.array], mx.array]
LogitsProcessor = Callable[[mx.array, mx.array], mx.array]
# The top _TOP_K token ids and their log-probs, best first, and the sampled token's log-prob
TopK = tuple[list[int], list[float], float]


@dataclass
class DraftCounts:
    """How a sequence's drafting went: the steps that checked drafts, the tokens drafted
    and those of them the model's sampler agreed with."""

    steps: int = 0
    drafted: int = 0
    accepted: int = 0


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
    # What its rotary positions are behind its cache's by: zero, until its prompt has an
    # image in a model that gives an image's tokens positions of their own
    # (Qwen: exo.engine.models.qwen3.qwen3_5)
    position_gap: int = 0
    generated: int = 0
    drafts: DraftCounts = field(default_factory=DraftCounts)


@dataclass(frozen=True)
class Step:
    """One sequence's token of a step. logprobs is its row of the step's log-probs; top_k is
    there when the step before was asked for it."""

    uid: int
    token: int
    logprobs: mx.array
    top_k: TopK | None
    finish_reason: Literal["stop", "length"] | None


def _lazy_cache_metadata(cache: Sequence[object]) -> list[mx.array]:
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
        # index_keys, index_positions: Qwen Sparse Attention's, which it reads only past
        # its budget
        for name in (
            "left_padding",
            "lengths",
            "offset",
            "index_keys",
            "index_positions",
        ):
            value = cast(object, getattr(entry, name, None))
            if isinstance(value, mx.array):
                arrays.append(value)
    return arrays


def _top_k(
    logprobs: mx.array, sampled: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    """For each row of log-probs: its top _TOP_K token ids and their log-probs, best first,
    and the log-prob of the row's sampled token. Not evaluated."""
    k = min(_TOP_K, logprobs.shape[1])
    indices = mx.argpartition(-logprobs, k, axis=1)[:, :k]
    values = mx.take_along_axis(logprobs, indices, axis=1)
    order = mx.argsort(-values, axis=1)
    indices = mx.take_along_axis(indices, order, axis=1)
    values = mx.take_along_axis(values, order, axis=1)
    selected = logprobs[mx.arange(logprobs.shape[0]), sampled]
    return indices, values, selected


def _top_k_of(
    uid: int, top_k: tuple[list[int], mx.array, mx.array, mx.array] | None
) -> TopK | None:
    """The row's, of a step's (DecodeBatch._top_k); None if it wasn't asked for, or the row
    has joined since"""
    if top_k is None or uid not in top_k[0]:
        return None
    return _top_k_row(top_k, top_k[0].index(uid))


def _top_k_row(top_k: tuple[object, mx.array, mx.array, mx.array], at: int) -> TopK:
    return (
        cast(list[int], top_k[1][at].tolist()),
        cast(list[float], top_k[2][at].tolist()),
        float(top_k[3][at].item()),
    )


@dataclass(eq=False)
class DecodeBatch:
    model: Model
    stop_tokens: frozenset[int]
    # What drafts the rows' next tokens, if anything does, and the most it is asked for of
    # each at a step
    drafter: DraftBatch | None = None
    draft_tokens: int = 0
    # The hidden states the drafter reads of the model's forward passes, if any
    hidden_states: LayerOutputs | None = None

    _rows: list[_Row] = field(default_factory=list, init=False)
    # The rows' caches, one for each of the model's
    _cache: list[BatchCache] = field(default_factory=list[BatchCache], init=False)
    # The step being computed: the token each row is fed next, and the log-probs it was
    # sampled from ([rows, vocabulary]; rows that joined since have none yet)
    _tokens: mx.array | None = field(default=None, init=False)
    _logprobs: mx.array | None = field(default=None, init=False)
    # ... and, when it was asked for, each row's top-k: by uid, (ids, log-probs, sampled's)
    _top_k: tuple[list[int], mx.array, mx.array, mx.array] | None = field(
        default=None, init=False
    )
    _cancelled: set[int] = field(default_factory=set, init=False)
    # By uid, for the sequences in the batch, if they are drafted for
    _draft_counts: dict[int, DraftCounts] = field(default_factory=dict, init=False)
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
        draft_prompt: DraftPrompt | None = None,
        position_gap: int = 0,
    ) -> int:
        """A sequence joins: its cache holds its prompt but for `last_tokens`, which the
        batch's next steps feed it along with the other rows' sampled tokens, so that joining
        costs no forward pass of its own. Returns the uid its steps will carry.

        `history` is how many of its last tokens its logits processors read (None: all).
        `draft_prompt` is what the batch's drafter starts from, if it has one: the tokens its
        cache holds.
        `position_gap` is added to its cache's positions for the positions its tokens are
        rotated by, to its end."""
        row = _Row(
            self.new_uid(),
            sampler,
            logits_processors,
            max_tokens,
            prompt=last_tokens[1:],
            prompt_steps=len(last_tokens),
            tokens=deque(maxlen=history),
            position_gap=position_gap,
        )
        merged = [batched(entry) for entry in cache]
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
        if self.drafter is not None:
            assert draft_prompt is not None, "a sequence joins a batch that drafts"
            self.drafter.add(draft_prompt)
            self._draft_counts[row.uid] = row.drafts
        return row.uid

    def take_draft_counts(self, uid: int) -> DraftCounts | None:
        """How the sequence's drafting went so far, if it is drafted for. The batch then
        forgets it: for a sequence that has ended."""
        return self._draft_counts.pop(uid, None)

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
        if self._tokens is None:
            return []
        steps = (
            self._one_token(self._tokens, want_top_k)
            if self.drafter is None
            else self._several_tokens(self._tokens, self.drafter, want_top_k)
        )
        self._steps += 1
        if self._steps % _CLEAR_CACHE_EVERY_STEPS == 0:
            mx.clear_cache()
        return steps

    def _one_token(self, inputs: mx.array, want_top_k: bool) -> list[Step]:
        """A step of every row's next token. The pass is started before the tokens are read,
        so that the GPU has it while they are reported."""
        rows, logprobs, top_k = self._rows, self._logprobs, self._top_k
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
            indices, values, selected = _top_k(self._logprobs, sampled)
            self._top_k = ([row.uid for row in rows], indices, values, selected)
            lazy += [indices, values, selected]
        mx.async_eval(sampled, self._logprobs, *lazy)
        mx.eval(inputs, *([] if logprobs is None else [logprobs]))

        steps: list[Step] = []
        keep: list[int] = []
        for i, (row, token) in enumerate(
            zip(rows, cast(list[int], inputs.tolist()), strict=True)
        ):
            if row.uid in self._cancelled:
                self._cancelled.discard(row.uid)
                continue
            if row.prompt_steps:
                row.tokens.append(token)
                row.prompt_steps -= 1
                keep.append(i)
                continue
            # A row that reports has been through a forward pass: it has log-probs
            assert logprobs is not None
            row_top_k = _top_k_of(row.uid, top_k)
            steps.append(self._report(row, token, logprobs[i], row_top_k))
            if steps[-1].finish_reason is None:
                keep.append(i)

        if 0 < len(keep) < len(rows):
            going = mx.array(keep)
            self._tokens, self._logprobs = sampled[going], self._logprobs[going]
        self._only(keep)
        return steps

    def _report(
        self, row: _Row, token: int, logprobs: mx.array, top_k: TopK | None
    ) -> Step:
        """The row's next generated token, which its cache has taken or is taking: whether
        it ends the sequence."""
        row.tokens.append(token)
        row.generated += 1
        finish_reason: Literal["stop", "length"] | None = None
        if row.generated >= row.max_tokens:
            finish_reason = "length"
        if token in self.stop_tokens:
            finish_reason = "stop"
        return Step(row.uid, token, logprobs, top_k, finish_reason)

    def _hidden(self) -> mx.array | None:
        """What the layers the drafters read left in the forward pass just made, [rows,
        tokens, layers, hidden]"""
        return None if self.hidden_states is None else self.hidden_states.last()

    def _several_tokens(
        self, inputs: mx.array, drafter: DraftBatch, want_top_k: bool
    ) -> list[Step]:
        """A step of every row's next token and as many of its drafts after it as its own
        sampler agrees with.

        The model takes them all in one pass, which gives a row's distribution after each of
        its tokens. The row samples from each in turn: while what it samples is the draft
        that was fed next, that draft is the row's token (it is the token the sampler picked,
        from the distribution the model gives without a drafter), and the first sample that
        differs is the row's next token in the draft's place. The caches then hold drafts that
        were refused, and are left with those that stood."""
        steps: list[Step] = []
        going: list[int] = []
        next_tokens = cast(list[int], inputs.tolist())
        for i, (row, token) in enumerate(zip(self._rows, next_tokens, strict=True)):
            if row.uid in self._cancelled:
                self._cancelled.discard(row.uid)
                continue
            if row.prompt_steps:
                row.tokens.append(token)
                row.prompt_steps -= 1
                going.append(i)
                continue
            assert self._logprobs is not None
            row_top_k = _top_k_of(row.uid, self._top_k)
            steps.append(self._report(row, token, self._logprobs[i], row_top_k))
            if steps[-1].finish_reason is None:
                going.append(i)
        self._only(going)
        rows = self._rows
        if not rows:
            return steps

        next_tokens = [next_tokens[i] for i in going]
        ahead = self._ahead(next_tokens, drafter)
        fed = [[token, *after] for token, after in zip(next_tokens, ahead, strict=True)]
        # A row with fewer tokens than another is fed anything after them, and keeps its own
        width = max(len(tokens) for tokens in fed)
        padded = [tokens + [0] * (width - len(tokens)) for tokens in fed]
        logits = self._run(mx.array(padded, dtype=inputs.dtype), self._cache, rows)
        hidden = self._hidden()
        samples = [
            self._sample_after_each(row, logits[i, : 1 + len(after)], after)
            for i, (row, after) in enumerate(zip(rows, ahead, strict=True))
        ]
        ranked = [
            _top_k(logprobs, sampled) if want_top_k else None
            for sampled, logprobs in samples
        ]
        mx.eval(
            *(array for sample in samples for array in sample),
            *(array for of_step in ranked for array in of_step or ()),
            *(() if hidden is None else (hidden,)),
            *_lazy_cache_metadata(self._cache),
        )

        stood = [
            self._count_standing(row, after, sampled)
            for row, after, (sampled, _) in zip(rows, ahead, samples, strict=True)
        ]
        counts = [1 + count for count in stood]
        drafter.observe(fed, hidden, counts)
        keep: list[int] = []
        for i, row in enumerate(rows):
            after = ahead[i][: stood[i]]
            if row.prompt:
                # What stood is the rest of its prompt, which is not reported
                row.tokens.extend(after)
                row.prompt, row.prompt_steps = [], 0
                after = []
            finished = False
            for at, token in enumerate(after):
                of_step = ranked[i]
                row_top_k = (
                    None if of_step is None else _top_k_row((None, *of_step), at)
                )
                steps.append(self._report(row, token, samples[i][1][at], row_top_k))
                finished = steps[-1].finish_reason is not None
                if finished:
                    break
            if not finished:
                keep.append(i)
        if keep:
            for entry in self._cache:
                entry.keep(counts)
            mx.eval(*_lazy_cache_metadata(self._cache))
            self._next_from(samples, ranked, stood, keep)
        self._only(keep)
        return steps

    def _ahead(self, next_tokens: list[int], drafter: DraftBatch) -> list[list[int]]:
        """What each row is fed after its next token: the rest of its prompt, or its
        drafts."""
        most = [
            0 if row.prompt else min(self.draft_tokens, row.max_tokens - row.generated)
            for row in self._rows
        ]
        drafts = (
            drafter.draft(next_tokens, max(most))
            if any(most)
            else [[] for _ in next_tokens]
        )
        return [
            row.prompt or drafted[:count]
            for row, drafted, count in zip(self._rows, drafts, most, strict=True)
        ]

    @staticmethod
    def _count_standing(row: _Row, after: list[int], sampled: mx.array) -> int:
        """How many of the tokens the row was fed after its next one stand"""
        if row.prompt:
            return len(after)
        picks = cast(list[int], sampled.tolist())
        count = 0
        while count < len(after) and picks[count] == after[count]:
            count += 1
        row.drafts.steps += 1
        row.drafts.drafted += len(after)
        row.drafts.accepted += count
        return count

    def _next_from(
        self,
        samples: list[tuple[mx.array, mx.array]],
        ranked: list[tuple[mx.array, mx.array, mx.array] | None],
        stood: list[int],
        keep: list[int],
    ) -> None:
        """The next token of each of the rows that go on: its sample after the last of its
        tokens that stood."""
        at = {i: slice(stood[i], stood[i] + 1) for i in keep}
        self._tokens = mx.concatenate([samples[i][0][at[i]] for i in keep])
        self._logprobs = mx.concatenate([samples[i][1][at[i]] for i in keep])
        parts = [
            [array[at[i]] for array in of_step]
            for i in keep
            if (of_step := ranked[i]) is not None
        ]
        self._top_k = None
        if parts:
            indices, values, selected = (
                mx.concatenate([part[n] for part in parts]) for n in range(3)
            )
            uids = [self._rows[i].uid for i in keep]
            self._top_k = (uids, indices, values, selected)

    def _sample_after_each(
        self, row: _Row, logits: mx.array, drafts: list[int]
    ) -> tuple[mx.array, mx.array]:
        """The row's sample after its next token and after each draft, taking the drafts
        before it as its tokens, and the log-probs each was sampled from; neither
        evaluated. `logits` is the model's on the next token and the drafts."""
        processed: list[mx.array] = []
        for at in range(len(drafts) + 1):
            position = logits[at : at + 1]
            if row.logits_processors:
                # row.tokens ends with the next token: it was reported before the pass
                tokens = mx.array([*row.tokens, *drafts[:at]])
                for processor in row.logits_processors:
                    position = processor(tokens, position)
            processed.append(position)
        # In float32, as _forward
        logits = mx.concatenate(processed, axis=0).astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sampled = mx.concatenate(
            [row.sampler(logprobs[at : at + 1]) for at in range(len(drafts) + 1)],
            axis=0,
        )
        return sampled, logprobs

    def _only(self, keep: list[int]) -> None:
        """Only these rows go on."""
        if len(keep) == len(self._rows):
            return
        self._rows = [self._rows[i] for i in keep]
        if self.drafter is not None:
            self.drafter.filter(keep)
        if not keep:
            self._cache = []
            self._tokens = self._logprobs = self._top_k = None
            return
        for entry in self._cache:
            entry.filter(keep)

    def _run(
        self, tokens: mx.array, cache: list[BatchCache], rows: list[_Row]
    ) -> mx.array:
        """The model's logits on the rows' next tokens, `[rows, tokens]`, at the positions
        they have."""
        # Only when a row has one: a batch of rows without is the call it always was
        if not any(row.position_gap for row in rows):
            return self.model(tokens, cache=cache)
        # Of a model that takes one, as a row can only have a gap in such a model
        positioned = cast(Any, self.model)
        gaps = mx.array([row.position_gap for row in rows])
        logits: mx.array = positioned(tokens, cache=cache, position_gap=gaps)
        return logits

    def _forward(
        self, inputs: mx.array, cache: list[BatchCache], rows: list[_Row]
    ) -> tuple[mx.array, mx.array]:
        """Run the rows' tokens through the model and sample each row's next: the sampled
        tokens and the log-probs they were sampled from, neither evaluated yet."""
        logits = self._run(inputs[:, None], cache, rows)[:, -1, :]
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
