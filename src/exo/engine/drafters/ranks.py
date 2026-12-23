"""A drafter for a model split across ranks: one rank drafts, and every rank feeds the model
the same drafts.

Every rank runs each request (exo.engine.ranks), so every rank's decode batch asks its
sequence's session for drafts at the same point of its work. Rank 0 holds the drafter: its
sessions draft, and tell the other ranks what they drafted; the others' sessions hold
nothing and say what they were told. The hidden states a drafter reads are brought to every
rank by the taps (exo.engine.models.taps.LayerOutputs); only rank 0 has a use for them.
"""

from typing import cast

import mlx.core as mx

from exo.engine.drafters.drafter import Drafter, DraftSession

# In a broadcast of drafts, a place with no draft
_NONE = -1


def _told(count: int, drafts: list[int], group: mx.distributed.Group) -> list[int]:
    """What rank 0 drafted, on every rank: each gives `count` places, and rank 0's are the
    drafts. A collective, which every rank makes at the same point."""
    places = mx.array(drafts + [_NONE] * (count - len(drafts)), dtype=mx.int32)
    gathered = mx.distributed.all_gather(places, group=group)
    mx.eval(gathered)
    return [
        token for token in cast(list[int], gathered[:count].tolist()) if token != _NONE
    ]


def leading(drafter: Drafter, group: mx.distributed.Group) -> Drafter:
    """The drafter, on rank 0 of a group: what its sessions draft, every rank hears."""

    def session(start: int) -> DraftSession:
        own = drafter.session(start)

        def draft(next_token: int, count: int) -> list[int]:
            if count <= 0:
                return []
            return _told(count, own.draft(next_token, count)[:count], group)

        return DraftSession(observe=own.observe, draft=draft)

    return Drafter(
        draft_tokens=drafter.draft_tokens,
        layers=drafter.layers,
        history=drafter.history,
        session=session,
    )


def following(
    draft_tokens: int,
    layers: tuple[int, ...],
    history: int | None,
    group: mx.distributed.Group,
) -> Drafter:
    """What stands for the drafter on a rank that holds none: its sessions draft what rank
    0's do."""

    def draft(_next_token: int, count: int) -> list[int]:
        if count <= 0:
            return []
        return _told(count, [], group)

    def session(_start: int) -> DraftSession:
        return DraftSession(observe=lambda _tokens, _hidden: None, draft=draft)

    return Drafter(
        draft_tokens=draft_tokens, layers=layers, history=history, session=session
    )
