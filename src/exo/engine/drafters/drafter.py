"""Drafters: what proposes a sequence's next tokens so that the model can check several of
them in one forward pass (speculative decoding).

The model stays the author of every token: a draft token is kept only when it is the token
the model's own sampler picks at its position, so what a request gets is what it would get
without a drafter, sooner. exo.engine.generator.decode_batch does the checking; a drafter
only proposes.

A drafter is loaded once, for the model it drafts for (exo.engine.drafters.registry), from
the parts of the model its kind needs (exo.engine.models.taps), and drafts for the sequences
of a decode batch together, a row each, as the model runs them.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, final

import mlx.core as mx


@final
@dataclass(frozen=True)
class DraftPrompt:
    """A sequence's prompt as its drafting starts from it: the tokens the model's cache holds
    as it joins the batch, from the `start`-th on. Those before are left out: no pass was made
    over them, for the prefix cache held them, or they are further back than
    Drafter.history."""

    start: int
    tokens: list[int]
    # What the layers the drafter reads left for them, [tokens, layers, hidden]; None for a
    # drafter that reads no layer, or for no tokens
    hidden: mx.array | None


class DraftBatch(Protocol):
    """The drafting of the sequences of a decode batch, whose rows are its rows in the same
    order. It is told of every token the model's cache keeps, and asked for those that may
    follow."""

    def add(self, prompt: DraftPrompt) -> None:
        """A sequence joins, after the others."""
        ...

    def filter(self, rows: list[int]) -> None:
        """These rows go on, in this order; none may."""
        ...

    def observe(
        self, tokens: list[list[int]], hidden: mx.array | None, counts: list[int]
    ) -> None:
        """The model made a pass over `tokens`, of which its cache keeps the first counts[i]
        of row i, one at least. `hidden` is what the layers the drafter reads left in the
        pass: [rows, tokens, layers, hidden], as wide as its longest row; None for a
        drafter that reads no layer. What is not kept is not the sequence's."""
        ...

    def draft(self, next_tokens: list[int], count: int) -> list[list[int]]:
        """For each row up to `count` tokens, one at least, that may follow its next token.
        That one follows the tokens observed, and is not in the model's cache yet. Fewer,
        or none, for a row it has nothing to propose for."""
        ...


@final
@dataclass(frozen=True)
class Drafter:
    """What drafts for a model."""

    # The most tokens it drafts at once, as it was made to
    draft_tokens: int
    # The model's layers (indices into its LAYERS) whose hidden states it reads at every
    # forward pass; none for a drafter that reads the tokens alone
    layers: tuple[int, ...]
    # How many of the last tokens of a prompt it has a use for (DraftPrompt.tokens); None for
    # all of them
    history: int | None
    # Its drafting for a new decode batch, of no rows yet
    batch: Callable[[], DraftBatch]
