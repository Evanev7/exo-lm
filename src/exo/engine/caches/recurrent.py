"""What a recurrent layer keeps of the tokens it was fed, which is of two kinds:

- a tail: its last few inputs, which a causal convolution reads before the next ones;
- a fold: a state every token is folded into, one after the other, by a recurrence.

A layer says which by how it writes them, and never sets them itself:

    window = cache.tail(0, x, keep=kernel_size - 1)
    out = cache.fold(1, self._recur, self.conv1d(window), self.gate(x))

The cache of a batch can then keep of its last pass what each row says
(exo.engine.caches.batch): a tail is cut where the row's tokens end, and a fold is made
again, of those tokens alone, from the state before the pass.

What goes in is one array a token, [rows, tokens, ...]. The rows of a call have as many
tokens each: no prompt is padded to another's length, so there is no mask.
"""

from collections.abc import Callable, Sequence

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from exo.engine.caches.batch import SequenceCache, refused

# (state, None before the first token; what was fed) -> (what comes out, the state after)
Recurrence = Callable[..., tuple[mx.array, mx.array]]


class RecurrentCache(ArraysCache, SequenceCache):
    """One sequence's, its tails and folds by slot."""

    def tail(self, slot: int, new: mx.array, keep: int) -> mx.array:
        """The last `keep` inputs before `new` (zeros before a sequence's first), then
        `new`. Keeps the last `keep` of them all."""
        before = self.cache[slot]
        if before is None:
            before = mx.zeros((new.shape[0], keep, *new.shape[2:]), dtype=new.dtype)
        window = mx.concatenate([before, new], axis=1)
        self.cache[slot] = mx.contiguous(window[:, -keep:])
        return window

    def fold(self, slot: int, recur: Recurrence, *fed: mx.array) -> mx.array:
        """What `recur` gives for the tokens of `fed`, from the state so far. Keeps the
        state after them."""
        out, self.cache[slot] = recur(self.cache[slot], *fed)
        return out

    def __setitem__(self, idx: int, value: object) -> None:
        raise TypeError("A recurrent layer writes its cache by tail() and fold()")

    def make_mask(self, N: int, **options: object) -> None:
        """None. Takes an attention mask's options, for a model that makes that mask of its
        first cache: on a pipeline's rank with no attention layer it is one of these."""

    def batched(self) -> "BatchRecurrentCache":
        return self.merge([self])

    @classmethod
    def merge(cls, caches: Sequence[ArraysCache]) -> "BatchRecurrentCache":
        first, *others = caches
        batch = BatchRecurrentCache(len(first.cache))
        batch.cache = list(first.cache)
        # Only so that a batch of rows that hold nothing yet knows how many it has
        batch.left_padding = mx.zeros((1,), dtype=mx.int32)
        for other in others:
            batch.extend(cls.merge([other]))
        return batch


class BatchRecurrentCache(RecurrentCache):
    """The rows' of a batch. It remembers its last pass, where a sequence's own cache does
    not: a prompt's passes are long."""

    def __init__(self, size: int) -> None:
        super().__init__(size)
        self._fed = 0
        # By slot: what the last pass would have left of one row, had it been fed its first
        # so many tokens
        self._cut: dict[int, Callable[[int, int], mx.array]] = {}

    def tail(self, slot: int, new: mx.array, keep: int) -> mx.array:
        window = super().tail(slot, new, keep)

        def cut(row: int, count: int) -> mx.array:
            return window[row : row + 1, count : count + keep]

        self._remember(slot, new.shape[1], cut)
        return window

    def fold(self, slot: int, recur: Recurrence, *fed: mx.array) -> mx.array:
        before = self.cache[slot]

        def cut(row: int, count: int) -> mx.array:
            state = None if before is None else before[row : row + 1]
            return recur(state, *(x[row : row + 1, :count] for x in fed))[1]

        self._remember(slot, fed[0].shape[1], cut)
        return super().fold(slot, recur, *fed)

    def _remember(
        self, slot: int, fed: int, cut: Callable[[int, int], mx.array]
    ) -> None:
        self._fed = fed
        if fed > 1:
            self._cut[slot] = cut
        else:
            # None of it can be refused: hold on to nothing
            self._cut.pop(slot, None)

    def keep(self, counts: Sequence[int]) -> None:
        if not any(refused(counts, self._fed)):
            return
        for slot, cut in self._cut.items():
            after = self.cache[slot]
            assert after is not None
            self.cache[slot] = mx.concatenate(
                [
                    after[row : row + 1] if count == self._fed else cut(row, count)
                    for row, count in enumerate(counts)
                ]
            )
