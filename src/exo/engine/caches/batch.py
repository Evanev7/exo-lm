"""The caches of sequences decoding together, a row each: mlx-lm's batch caches, which can
also cut their last pass short, each row at its own token.

    logits = model(tokens, cache=caches)
    for cache in caches:
        cache.keep([3, 1, 5])

leaves the caches as if row 0 had been fed the first 3 of its tokens, row 1 the first and
row 2 the first 5. A step that checks drafts needs it: only the model's logits say how many
of them stand, and by then its caches have taken them all. A row with fewer tokens to feed
than the others is fed anything after them, and keeps its own.

`keep` undoes tokens of the last pass, and of no pass before it: it is called once after a
pass, before anything else is done to the cache. Every row keeps a token at least.

`batched` makes them, of the cache a sequence's prompt was prefilled into. Those that are not
mlx-lm's have a batch cache with a `keep` of their own: the recurrent layers'
(exo.engine.caches.recurrent), DeepSeek V4's and V4.1's, and Qwen Sparse Attention's.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Protocol, Self, cast

import mlx.core as mx
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    dynamic_roll,
)


class BatchCache(Protocol):
    """What the decode batch asks of a layer's cache"""

    def keep(self, counts: Sequence[int]) -> None: ...
    def filter(self, batch_indices: list[int]) -> None: ...
    def extend(self, other: Self) -> None: ...


class SequenceCache(ABC):
    """One sequence's cache of a kind that is exo's own, with a batch cache of its own"""

    @abstractmethod
    def batched(self) -> BatchCache:
        """As a batch's of one row"""


def batched(cache: object) -> BatchCache:
    """A sequence's cache as a batch's of one row."""
    if isinstance(cache, SequenceCache):
        return cache.batched()
    if isinstance(cache, CacheList):
        return BatchList(*(batched(inner) for inner in cache.caches))
    # By the very class: a subclass keeps something more, which these would drop
    if type(cache) is RotatingKVCache:
        return BatchWindow.merge([cache])
    if type(cache) is KVCache:
        return BatchKV.merge([cache])
    if type(cache) is ArraysCache:
        return BatchArrays.merge([cache])
    raise ValueError(f"{type(cache)} does not support batching with history")


def refused(counts: Sequence[int], fed: int) -> list[int]:
    """How many of the `fed` tokens of its last pass each row does not keep."""
    if not all(1 <= count <= fed for count in counts):
        raise ValueError(f"To keep {list(counts)} tokens of a pass of {fed}")
    return [fed - count for count in counts]


class BatchKV(BatchKVCache):
    """Keys and values, every row's last token in the last column."""

    _fed = 0

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        self._fed = keys.shape[2]
        return super().update_and_fetch(keys, values)

    def in_order(self) -> tuple[mx.array, mx.array] | None:
        """The keys and values, every row's last token's in the last column; None for none"""
        if self.keys is None:
            return None
        keys, values = self.keys_and_values()
        return keys, values

    def keep(self, counts: Sequence[int]) -> None:
        back = refused(counts, self._fed)
        if len(set(back)) == 1:
            self.trim(back[0])
            return
        # The rows move so that their last tokens share a column again, and no further
        # right than the longest needs: rows that refuse in turns would gain padding at
        # every step. What goes round the end is refused tokens and padding.
        ends = cast(list[int], self.offset.tolist())
        lengths = [end - n for end, n in zip(ends, back, strict=True)]
        left_padding = max(lengths) - mx.array(lengths)
        shifts = (left_padding - self.left_padding)[:, None]
        assert self.keys is not None and self.values is not None
        self.keys = dynamic_roll(self.keys, shifts, axis=2)
        self.values = dynamic_roll(self.values, shifts, axis=2)
        self.offset, self.left_padding = mx.array(lengths), left_padding
        self._idx = max(lengths)

    @classmethod
    def merge(cls, caches: Sequence[KVCache]) -> Self:
        # mlx-lm's gives a BatchKVCache, whatever the class, when every cache is empty
        if all(cache.keys is None for cache in caches):
            return cls([0] * len(caches))
        return cast(Self, super().merge(caches))


class BatchWindow(BatchRotatingKVCache):
    """The keys and values of a sliding window."""

    _fed = 0

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        self._fed = keys.shape[2]
        return super().update_and_fetch(keys, values)

    def make_mask(
        self, N: int, window_size: int | None = None, return_array: bool = False
    ) -> mx.array:
        if N > 1:
            # mlx-lm's takes `_idx` for the number of keys, which it is not once the
            # window has gone round, and then masks the oldest key of a row with padding.
            # The pass puts the keys in this order itself.
            self._temporal_order()
        return cast(mx.array, super().make_mask(N, window_size, return_array))

    def in_order(self) -> tuple[mx.array, mx.array] | None:
        """BatchKV.in_order, of the window: a one-token pass writes round its end"""
        if self.keys is None or self.values is None:
            return None
        self._temporal_order()
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    def keep(self, counts: Sequence[int]) -> None:
        back = refused(counts, self._fed)
        if not any(back):
            return
        # A pass of several tokens leaves the keys in order, and before its own those a
        # window needs that ends at its first token: any of the others can go
        assert self.keys is not None and self.values is not None
        every = min(back)
        width = self.keys.shape[2] - every
        self.keys, self.values = self.keys[..., :width, :], self.values[..., :width, :]
        self.trim(every)
        if len(set(back)) > 1:
            # As mlx-lm takes out the right padding of prompts of different lengths
            self._lengths = self.offset - (mx.array(back) - every)
            self.finalize()


class BatchArrays(ArraysCache):
    """The states of a recurrent layer of mlx-lm's own, in a model exo has no family for: the
    layer writes them itself, so nothing can be taken back out. No drafter is loaded for such
    a model, and only checking drafts takes anything back."""

    def keep(self, counts: Sequence[int]) -> None:
        raise TypeError("A recurrent layer that doesn't write a RecurrentCache")

    @classmethod
    def merge(cls, caches: Sequence[ArraysCache]) -> Self:
        return cast(Self, super().merge(list(caches)))


class BatchList(CacheList):
    """The caches of a layer that has several."""

    def keep(self, counts: Sequence[int]) -> None:
        for cache in self.caches:
            cache.keep(counts)
