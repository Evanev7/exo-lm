"""Copies of mlx arrays and caches that don't keep the original's buffers alive."""

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import RotatingKVCache


def detached_copy(a: mx.array) -> mx.array:
    dtype = a.dtype
    if dtype == mx.bfloat16:
        return mx.array(np.array(a.astype(mx.float32))).astype(mx.bfloat16)
    return mx.array(np.array(a))


def copy_rotating_kv_cache(cache: RotatingKVCache) -> RotatingKVCache:
    """
    A copy of the cache that is the same cache: its whole key and value buffers, and where
    it is in them (offset, the ring's next slot `_idx`, keep, max_size), as mlx-lm's `state`
    has it. The buffers are copied through numpy: a deepcopy shares the arrays' data and
    their mlx graph inputs, which keeps the old cache alive.

    Not a slice of the buffers: a buffer is allocated a step at a time, ahead of the keys
    written into it, and once full it is a ring whose oldest key is at `_idx`, not at 0. A
    copy of an empty cache is an empty cache, where it is too: nothing in mlx-lm empties a
    cache past its start, but nothing makes an empty one be at its start either.
    """
    snap = RotatingKVCache(max_size=cache.max_size, keep=cache.keep)
    snap.offset = cache.offset
    snap._idx = cache._idx
    if cache.keys is None or cache.values is None:
        return snap
    keys = detached_copy(cache.keys)
    values = detached_copy(cache.values)
    mx.eval(keys, values)
    snap.keys = keys
    snap.values = values
    return snap
