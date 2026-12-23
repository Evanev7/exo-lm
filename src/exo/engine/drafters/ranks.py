"""Drafting for a model split across ranks: rank 0 holds the drafter, and every rank feeds the
model what it drafts.

Every rank runs each request (exo.engine.ranks) and its own decode batch, which asks for its
rows' drafts at the same point of its work: SharedDrafts answers on each of them, by a
broadcast from rank 0. The hidden states a drafter reads are brought to every rank by the taps
(exo.engine.models.taps.LayerOutputs); only rank 0 has a use for them.
"""

from typing import cast

import mlx.core as mx

from exo.engine.drafters.drafter import DraftBatch, Drafter, DraftPrompt

# In a broadcast of drafts, a place with no draft
_NO_DRAFT = -1


class SharedDrafts:
    """A decode batch's drafting (DraftBatch) on one of the ranks, by the drafter that rank 0
    holds."""

    def __init__(self, own: DraftBatch | None, group: mx.distributed.Group) -> None:
        # The drafter's, on rank 0; None on the others
        self._own = own
        self._group = group

    def add(self, prompt: DraftPrompt) -> None:
        if self._own is not None:
            self._own.add(prompt)

    def filter(self, rows: list[int]) -> None:
        if self._own is not None:
            self._own.filter(rows)

    def observe(
        self, tokens: list[list[int]], hidden: mx.array | None, counts: list[int]
    ) -> None:
        if self._own is not None:
            self._own.observe(tokens, hidden, counts)

    def draft(self, next_tokens: list[int], count: int) -> list[list[int]]:
        drafts: list[list[int]] = [[] for _ in next_tokens]
        if self._own is not None:
            drafts = self._own.draft(next_tokens, count)
        return self._broadcast(drafts, count)

    def _broadcast(self, drafts: list[list[int]], count: int) -> list[list[int]]:
        """Rank 0's drafts, of `count` tokens a row at most, on every rank. Every rank calls
        it at the same point. MLX has no broadcast: all of them are gathered, and rank 0's
        kept."""
        places = [row[:count] + [_NO_DRAFT] * (count - len(row)) for row in drafts]
        gathered = mx.distributed.all_gather(
            mx.array(places, dtype=mx.int32), group=self._group
        )
        mx.eval(gathered)
        from_rank_0 = cast(list[list[int]], gathered[: len(drafts)].tolist())
        return [[token for token in row if token != _NO_DRAFT] for row in from_rank_0]


def shared(
    drafter: Drafter | None,
    reads: tuple[int, tuple[int, ...], int | None],
    group: mx.distributed.Group,
) -> Drafter:
    """The drafter as every rank of the group has it: `drafter` is rank 0's, and None on the
    others, which know what it `reads` (DrafterArchitecture.reads) and no more."""
    draft_tokens, layers, history = reads
    return Drafter(
        draft_tokens=draft_tokens,
        layers=layers,
        history=history,
        batch=lambda: SharedDrafts(None if drafter is None else drafter.batch(), group),
    )
