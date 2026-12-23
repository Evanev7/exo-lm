"""The sequences decoding together: one forward pass a step for all of them.

A request joins once its prompt is in its cache but for its last tokens (exo.engine.generator.
batch_generate does that, one request at a time), and leaves when it ends. The caches do the
hard part: mlx-lm's cache classes merge a sequence's cache into a batch's, and filter rows out.

A sequence with a drafter (exo.engine.drafters), while it is alone in the batch, takes several
tokens a step: the model is run on its next token and the drafter's guesses at those after
it, and each guess stands for as long as it is the token the sequence's own sampler picks.
The cache then goes back to the last guess that stood.
"""

import copy
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import mlx.core as mx

from exo.engine.drafters.drafter import DraftSession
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
    # What drafts its next tokens, if anything does: it has observed what its cache holds
    drafter: DraftSession | None = None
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


def _entries(cache: list[Any]) -> list[Any]:
    """The cache's entries, those of its lists of caches among them"""
    entries: list[Any] = []
    for entry in cache:
        inner = cast(list[Any] | None, getattr(entry, "caches", None))
        entries += [entry] if inner is None else _entries(list(inner))
    return entries


def _can_go_back(entries: list[Any], trimmable: list[bool]) -> list[Any] | None:
    """Whether every cache can go back past some of the tokens of the pass it just took:
    one that kept what its pass was (`last_pass`), the others by trimming, if they could
    trim before the pass and still can. For each cache, what it kept of its pass (None for
    one that trims); None if some cache can do neither."""
    passes = [cast(Any, getattr(entry, "last_pass", None)) for entry in entries]
    if all(
        last_pass is not None or (could and entry.is_trimmable())
        for entry, last_pass, could in zip(entries, passes, trimmable, strict=True)
    ):
        return passes
    return None


def _go_back(entries: list[Any], passes: list[Any], kept: int, refused: int) -> None:
    """Take the caches back past the last `refused` tokens of the pass they just took, of
    which the first `kept` stand."""
    for entry, last_pass in zip(entries, passes, strict=True):
        if last_pass is not None:
            last_pass.keep_first(entry, kept)
        else:
            entry.trim(refused)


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
    # The most tokens a sequence's drafter is asked for at a step; 0 for no drafting
    draft_tokens: int = 0
    # The hidden states the sequences' drafters read of the model's forward passes, if any
    hidden_states: LayerOutputs | None = None
    # The ranks the model is split across, if it is: each has this batch, and they take
    # every step together
    group: mx.distributed.Group | None = None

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
    # By uid, for the sequences in the batch that have a drafter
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
        drafter: DraftSession | None = None,
        position_gap: int = 0,
    ) -> int:
        """A sequence joins: its cache holds its prompt but for `last_tokens`, which the
        batch's next steps feed it along with the other rows' sampled tokens, so that joining
        costs no forward pass of its own. Returns the uid its steps will carry.

        `history` is how many of its last tokens its logits processors read (None: all).
        `drafter` has observed the tokens its cache holds.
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
            drafter=drafter,
            position_gap=position_gap,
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
        if drafter is not None:
            self._draft_counts[row.uid] = row.drafts
        return row.uid

    def take_draft_counts(self, uid: int) -> DraftCounts | None:
        """How the sequence's drafting went so far, if it has a drafter. The batch then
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
        inputs, logprobs, top_k = self._tokens, self._logprobs, self._top_k
        if inputs is None:
            return []
        rows = self._rows
        if self._drafts_this_step():
            return self._draft_step(rows[0], want_top_k)
        sampled, self._logprobs = self._forward(inputs, self._cache, rows)
        # Only for a drafter to read: with other ranks, bringing it together costs
        hidden = (
            self._hidden() if any(row.drafter is not None for row in rows) else None
        )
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
        if hidden is not None:
            lazy.append(hidden)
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
            if row.drafter is not None:
                row.drafter.observe([token], None if hidden is None else hidden[i])
            if row.prompt_steps:
                row.tokens.append(token)
                row.prompt_steps -= 1
                keep.append(i)
                continue
            # A row that reports has been through a forward pass: it has log-probs
            assert logprobs is not None
            row_top_k: TopK | None = None
            if top_k is not None and row.uid in top_k[0]:
                row_top_k = _top_k_row(top_k, top_k[0].index(row.uid))
            steps.append(self._report(row, token, logprobs[i], row_top_k))
            if steps[-1].finish_reason is None:
                keep.append(i)

        if len(keep) < len(rows):
            self._keep(keep)
        self._steps += 1
        if self._steps % _CLEAR_CACHE_EVERY_STEPS == 0:
            mx.clear_cache()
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

    def _every_rank(self, here: bool) -> bool:
        """Whether it holds on every rank the model is split across, for what the ranks
        must do alike: each rank holds other layers' caches, and one that cannot go back
        makes a second pass, which every rank must then make with it."""
        if self.group is None:
            return here
        everywhere = mx.distributed.all_gather(
            mx.array([int(here)], dtype=mx.int32), group=self.group
        )
        mx.eval(everywhere)
        return bool(everywhere.min().item())

    def _hidden(self) -> mx.array | None:
        """What the layers the drafters read left in the forward pass just made, [rows,
        tokens, layers, hidden]"""
        return None if self.hidden_states is None else self.hidden_states.last()

    def _drafts_this_step(self) -> bool:
        """Whether this step checks a drafter's tokens: for a sequence alone in the batch,
        past its prompt, that has a drafter."""
        if self.draft_tokens <= 0 or len(self._rows) != 1:
            return False
        row = self._rows[0]
        return (
            row.drafter is not None
            and row.prompt_steps == 0
            and row.uid not in self._cancelled
        )

    def _draft_step(self, row: _Row, want_top_k: bool) -> list[Step]:
        """A step of a sequence with a drafter, alone in the batch: its next token, and as
        many of the drafter's after it as the row's own sampler agrees with.

        The model takes the next token and the drafts in one pass, which gives the row's
        distribution after each of them. The row samples from each in turn: while what it
        samples is the draft that was fed next, that draft is the row's token (it is the
        token the sampler picked, from the distribution the model gives without a drafter),
        and the first sample that differs is the row's next token in the draft's place.
        The cache then holds drafts the row refused, and goes back to before them.
        """
        assert self._tokens is not None and self._logprobs is not None
        assert row.drafter is not None
        inputs, top_k = self._tokens, self._top_k
        mx.eval(inputs, self._logprobs)
        next_token = int(inputs.item())
        first_top_k: TopK | None = None
        if top_k is not None and row.uid in top_k[0]:
            first_top_k = _top_k_row(top_k, top_k[0].index(row.uid))
        steps = [self._report(row, next_token, self._logprobs[0], first_top_k)]
        if steps[0].finish_reason is not None:
            self._keep([])
            return steps

        drafts = row.drafter.draft(
            next_token, min(self.draft_tokens, row.max_tokens - row.generated)
        )
        fed = [next_token, *drafts]
        # Before the pass: the caches that cannot go back a few tokens go back to this
        before = copy.deepcopy(self._cache)
        entries = _entries(self._cache)
        trimmable = [entry.is_trimmable() for entry in entries]
        logits = self._run(mx.array([fed], dtype=inputs.dtype), self._cache, [row])[0]
        hidden = self._hidden()
        sampled, logprobs = self._sample_after_each(row, logits, drafts)
        ranked = _top_k(logprobs, sampled) if want_top_k else None
        mx.eval(
            sampled, logprobs, *(ranked or ()), *([] if hidden is None else [hidden])
        )
        picks = cast(list[int], sampled.tolist())
        accepted = 0
        while accepted < len(drafts) and picks[accepted] == drafts[accepted]:
            accepted += 1
        row.drafts.steps += 1
        row.drafts.drafted += len(drafts)
        row.drafts.accepted += accepted

        row.drafter.observe(
            fed[: accepted + 1], None if hidden is None else hidden[0, : accepted + 1]
        )
        for at in range(accepted):
            row_top_k = None if ranked is None else _top_k_row((None, *ranked), at)
            steps.append(self._report(row, drafts[at], logprobs[at], row_top_k))
            if steps[-1].finish_reason is not None:
                self._keep([])
                return steps

        refused = len(drafts) - accepted
        if refused:
            passes = _can_go_back(entries, trimmable)
            if self._every_rank(passes is not None) and passes is not None:
                _go_back(entries, passes, accepted + 1, refused)
            else:
                # Back to before the pass, and through the tokens that stood again
                self._cache = before
                again = mx.array([fed[: accepted + 1]], dtype=inputs.dtype)
                mx.eval(self._run(again, self._cache, [row]))
        mx.eval(*_lazy_cache_metadata(self._cache))

        self._tokens = sampled[accepted : accepted + 1]
        self._logprobs = logprobs[accepted : accepted + 1]
        self._top_k = None
        if ranked is not None:
            indices, values, selected = (
                array[accepted : accepted + 1] for array in ranked
            )
            self._top_k = ([row.uid], indices, values, selected)
        self._steps += 1
        if self._steps % _CLEAR_CACHE_EVERY_STEPS == 0:
            mx.clear_cache()
        return steps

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

    def _run(self, tokens: mx.array, cache: list[Any], rows: list[_Row]) -> mx.array:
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
        self, inputs: mx.array, cache: list[Any], rows: list[_Row]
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
