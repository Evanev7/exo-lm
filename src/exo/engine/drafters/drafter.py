"""Drafters: what proposes a sequence's next tokens so that the model can check several of
them in one forward pass (speculative decoding).

The model stays the author of every token: a draft token is kept only when it is the token
the model's own sampler picks at its position, so what a request gets is what it would get
without a drafter, sooner. exo.engine.generator.decode_batch does the checking; a drafter
only proposes.

A drafter is loaded once, for the model it drafts for (exo.engine.drafters.registry), from
the parts of the model its kind needs (exo.engine.models.taps), and gives each sequence a
session.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import final

import mlx.core as mx


@final
@dataclass(frozen=True)
class DraftSession:
    """One sequence's drafter: it is told of every token as the model's cache takes it, and
    asked for the tokens that may follow."""

    # observe(tokens, hidden): these tokens are now in the model's cache, after those
    # observed before, and `hidden` is what the layers the drafter reads left for them in
    # the model's pass ([tokens, layers, hidden]; None for a drafter that reads no layer).
    # They are never taken back: a draft the model refused is not observed.
    observe: Callable[[list[int], mx.array | None], None]
    # draft(next_token, count): up to `count` tokens that may follow `next_token`, which
    # follows the observed tokens and is not in the model's cache yet. Fewer, or none, when
    # it has nothing to propose.
    draft: Callable[[int, int], list[int]]


@final
@dataclass(frozen=True)
class Drafter:
    """What drafts for a model's sequences."""

    # The most tokens it drafts at once, as it was made to
    draft_tokens: int
    # The model's layers (indices into its LAYERS) whose hidden states it reads at every
    # forward pass; none for a drafter that reads the tokens alone
    layers: tuple[int, ...]
    # How many of the last tokens' hidden states a new session is to be shown of what is
    # already in the model's cache; None for all of them
    history: int | None
    # session(start): a session for a sequence whose first `start` tokens it will not be
    # shown (they were in the model's cache already, or are further back than `history`)
    session: Callable[[int], DraftSession]
