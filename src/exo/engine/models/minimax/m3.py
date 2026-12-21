"""MiniMax M3 (``minimax_m3_vl``, text only): mlx-lm's model, with its sparse indexer's key
blocks cut over each row's own positions in a batch.

Provenance
----------
- Subclasses ``Attention`` and ``Model`` from mlx-lm's ``mlx_lm/models/minimax_m3_vl.py``
  at commit 6b572ab1b531dd8fd2d13f6f36a89c2eccda18ea (ml-explore/mlx-lm, the version exo
  pins), MIT licence, Copyright (c) 2023 Apple Inc. ``Attention._block_mask`` is mlx-lm's,
  restructured around the change below; the rest is mlx-lm's own. Written 2026-12-21.

Local change against mlx-lm
---------------------------
The indexer keeps, for each query, the top-k blocks of ``index_block_size`` keys (and the
query's own and preceding ``index_local_blocks - 1`` blocks). mlx-lm cuts the blocks over
the cache's slots, which for one sequence are its positions. A batch's cache
(``BatchKVCache``) puts a shorter row's tokens after ``left_padding`` empty slots, so its
blocks held other tokens than they do alone, and the keys it attended to differed: 2.7
in a logit of the tiny checkpoint, and a different greedy token five steps on.

Here a batched row's scores are moved to its own positions (slot - its left padding)
before the blocks are pooled and chosen, and the chosen keys moved back to its slots.
Without a batch cache (one sequence) the arithmetic is mlx-lm's, step for step.
"""

from typing import Any, cast

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache
from mlx_lm.models.minimax_m3_vl import Attention as MlxLmAttention
from mlx_lm.models.minimax_m3_vl import Model as MlxLmModel
from mlx_lm.models.minimax_m3_vl import ModelArgs, TextArgs

__all__ = ["Model", "ModelArgs"]


def _to_positions(scores: mx.array, padding: mx.array) -> mx.array:
    """(B, H, L, S) scores over cache slots -> over each row's positions: row b's token j
    is at slot j + padding[b]; positions past the row's last token score -inf."""
    slots = scores.shape[-1]
    source = mx.arange(slots)[None] + padding[:, None]  # (B, S)
    gather = mx.broadcast_to(
        mx.minimum(source, slots - 1)[:, None, None, :], scores.shape
    )
    moved = mx.take_along_axis(scores, gather, axis=-1)
    return mx.where((source < slots)[:, None, None, :], moved, -mx.inf)


def _to_slots(keep: mx.array, padding: mx.array) -> mx.array:
    """(B, H, L, S) kept keys over each row's positions -> over the cache's slots: slot s
    holds row b's token s - padding[b], and a padding slot is never kept."""
    slots = keep.shape[-1]
    source = mx.arange(slots)[None] - padding[:, None]  # (B, S)
    gather = mx.broadcast_to(mx.maximum(source, 0)[:, None, None, :], keep.shape)
    moved = mx.take_along_axis(keep, gather, axis=-1)
    return moved & (source >= 0)[:, None, None, :]


class Attention(MlxLmAttention):
    def _block_mask(
        self,
        x: mx.array,
        mask: mx.array | None,
        offset: Any,
        cache: Any | None,
    ) -> mx.array | None:
        """Bool mask keeping only the top-k key blocks per query."""
        B, L, _ = x.shape
        H, D = self.index_n_heads, self.index_head_dim

        # Cache the index keys even when no block is dropped: later steps need them.
        k = self.index_k_proj(x).reshape(B, L, 1, D)
        k = self.index_k_norm(k).transpose(0, 2, 1, 3)
        k = self.index_rope(k, offset=offset)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, mx.zeros((B, 1, L, 0), k.dtype))

        block_size = self.index_block_size
        topk = self.index_topk_blocks
        S = k.shape[2]
        full_blocks, tail_keys = divmod(S, block_size)
        n_blocks = full_blocks + bool(tail_keys)
        # Every block fits the budget, so nothing would be dropped. In a batch a shorter
        # row may have fewer blocks than this: it picks padding's -inf blocks besides all
        # of its own, and the mask below drops them again.
        if topk >= n_blocks:
            return mask

        q = self.index_q_proj(x).reshape(B, L, H, D)
        q = self.index_q_norm(q).transpose(0, 2, 1, 3)
        q = self.index_rope(q, offset=offset)

        # The queries are the cache's last L slots
        qpos = mx.arange(S - L, S)
        causal = mx.arange(S)[None] <= qpos[:, None]
        scores = q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)
        # A future key must not win a block, so mask before pooling.
        per_key = mask if isinstance(mask, mx.array) else causal
        scores = mx.where(per_key, scores, -mx.inf)

        # A batch's rows start after their left padding: blocks are cut over each row's
        # positions, as they are when the row runs alone
        padding = (
            cache.left_padding.astype(mx.int32)
            if isinstance(cache, BatchKVCache)
            else None
        )
        if padding is not None:
            scores = _to_positions(scores, padding)

        split = full_blocks * block_size
        block_scores = scores[..., :split].reshape(B, H, L, full_blocks, block_size)
        block_scores = block_scores.max(axis=-1)
        if tail_keys:
            tail_score = scores[..., split:].max(axis=-1, keepdims=True)
            block_scores = mx.concatenate([block_scores, tail_score], axis=-1)
        if self.index_local_blocks > 0:
            # Each query's own block, by its position
            positions = qpos[None] if padding is None else qpos[None] - padding[:, None]
            q_block = (positions // block_size)[:, None, :, None]  # (B or 1, 1, L, 1)
            ids = mx.arange(n_blocks)
            is_local = (ids <= q_block) & (ids > q_block - self.index_local_blocks)
            block_scores = mx.where(is_local, mx.inf, block_scores)

        inds = mx.argpartition(-block_scores, kth=topk - 1, axis=-1)[..., :topk]
        inds = mx.stop_gradient(inds)
        keep = mx.put_along_axis(
            mx.zeros(block_scores.shape, dtype=mx.bool_),
            inds,
            mx.array(True),
            axis=-1,
        )
        keep = mx.repeat(keep, block_size, axis=-1)[..., :S]
        if padding is not None:
            keep = _to_slots(keep, padding)
        # A kept block still holds future keys, so mask again.
        keep = keep & per_key
        # One selection per KV group, so widen it to every query head in the group.
        return mx.repeat(keep, self.num_attention_heads // H, axis=1)


class Model(MlxLmModel):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        args = cast(TextArgs, config.text_config)
        for layer_idx, layer in enumerate(self.layers):
            layer.self_attn = Attention(args, layer_idx)
