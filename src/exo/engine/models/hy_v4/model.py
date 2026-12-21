"""Tencent Hy4-flash (``hy_v4_flash``, ``HYV4FlashForConditionalGeneration``), text only, for
MLX.

Provenance
----------
- Ported from Hugging Face transformers' ``hy_v4_flash`` model as proposed in
  https://github.com/huggingface/transformers/pull/50903 (not merged when ported), at the
  pull request's head commit 1690a1d3ae778f7e0dc81ee87ba13a9513c8dde9 of
  https://github.com/ManaEstras/transformers (branch ``hy4flash-os``, base
  228fb4590c2bb124b01671631881fe1e2b120884):
  src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py (generated from
  ``modular_hy_v4_flash.py``) and ``configuration_hy_v4_flash.py``, with the masking helpers
  it calls (``masking_utils.py``: ``create_compression_mask``,
  ``build_attention_mask_from_topk``, ``sliding_window_overlay``) and the checkpoint key
  renames of ``conversion_mapping.py`` at the same commit.
- Licence: Apache License 2.0. "Copyright 2026 Tencent HunYuan Team and The HuggingFace Inc.
  team. All rights reserved. Licensed under the Apache License, Version 2.0 (the "License");
  you may not use this file except in compliance with the License. You may obtain a copy of
  the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable
  law or agreed to in writing, software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied."
- Ported on 2026-12-21. This file is a modified version: a re-implementation in MLX. The
  absorbed-MLA decode follows mlx-lm's ``deepseek_v32.py`` (MIT, Copyright (c) 2023 Apple
  Inc.), whose building blocks (``MultiLinear``, ``SwitchGLU``, caches) are imported.

What the model is
-----------------
42 layers over 4 hyper-connection streams (no Sinkhorn mixing: each block's output is added
to every stream with its own gate). Every layer is gated MLA (latent keys and values, an
elementwise sigmoid output gate, learned attention sinks, a norm after the output
projection), either "indexed" (11 layers: a compressed indexer picks 511 groups of 4 earlier
tokens per query, plus the query's own group) or "sliding" (31 layers: the last 512 tokens,
twice the heads). The first layer has a dense MLP, the others a latent MoE: 512 experts that
run in a 1536-wide projection of the hidden state, top 16 by a sigmoid router with expert
bias, a shared expert, a norm after. Four layers add an Engram memory (hashed bigrams and
trigrams looked up in ~165M-row tables) to the streams before attention.

Local changes against the reference
-----------------------------------
- MLX building blocks: ``nn.RMSNorm`` for ``HYV4FlashRMSNorm`` (both normalise in float32,
  round, then apply the weight), ``mx.fast.rope`` (traditional, i.e. interleaved pairs) for
  the rotary embedding, ``mx.fast.scaled_dot_product_attention`` with ``sinks`` for the
  eager attention, mlx-lm's ``SwitchGLU`` for ``HYV4FlashExperts`` (with the clamped SwiGLU
  as its activation), ``KVCache`` / ``RotatingKVCache`` for the caches.
- M-RoPE: text only, so the three position axes are equal and the interleaved M-RoPE of the
  reference (``recomposition_frequencies``) reduces to plain RoPE on the text position.
- MLA: the cache holds the normalised latent and the rotated shared key (and, on indexed
  layers, the indexer's token keys), as transformers' cache does. Prefill expands keys and
  values per head through ``kv_b_proj`` as the reference does; decode (one token a row) runs
  in the absorbed form (queries projected into the latent), as mlx-lm's DeepSeek V3.2.
  ``kv_b_proj`` is split into ``embed_q`` / ``unembed_out`` in ``sanitize`` (a quantised one
  is dequantised and kept in its scales' dtype).
- Attention scores are computed in float32 by MLX's attention (transformers' eager attention
  rounds them to bfloat16 before the softmax), and the sinks are rounded to the activation
  dtype (MLX requires it; transformers keeps them in float32).
- Sliding layers attend to the last ``sliding_window`` tokens, the query's own included
  (transformers' ``sliding_window_overlay``). Their cache is a ``RotatingKVCache`` of that
  size, except on the Engram layers (see below), which keep a full ``KVCache`` and slice it.
- The compressed indexer pools and scores every complete group of the cached token keys at
  each call instead of caching the pooled groups (the same values; recomputed). Its top-k
  over groups is ``argpartition`` (ties may be broken differently from ``torch.topk``). The
  selection is applied as a boolean mask on dense attention. While no query is at position
  ``index_topk`` or later every earlier group is selected, and attention is plain causal.
- The router's top-k, the routed experts' weighted sum and the hyper-connections run in
  float32 as in the reference; the routed sum is rounded once (transformers adds each
  expert's weighted output into a bfloat16 buffer).
- Engram: the n-gram hash, the table reads and the fp8 round trip run on the host (NumPy),
  bit-exact to the reference's int64 hash and bfloat16 arithmetic. The tables stay in the
  checkpoint files and are read through memory maps (``engram.py``); ``sanitize`` drops them
  from the weights and ``attach_engram_tables`` maps them after loading. The n-gram context
  (the tokens before the first of a call) comes from a token-history ``KVCache`` that
  Engram layers keep next to their attention cache (a ``CacheList``). Following the
  reference, the fp8 round trip is always applied (the released config's
  ``engram_fp8_embedding: false`` is a legacy flag transformers discards).
- The LM head runs in float32 (``enable_lm_head_fp32``), quantised heads included; its
  float32 weight (or affine scales and biases) is cast once and kept (``_Float32Head``).
- Checkpoints: the official one (bf16), its block-fp8 release (dequantised to bf16 in
  ``sanitize``), and MLX conversions that keep the official names, with the experts fused
  or split (``switch_mlp``), ``kv_b_proj`` whole or split, under ``language_model.`` or not.
- The vision tower (``vit.*``), the DFly2 drafter (``model.dfly_layers.*``) and any MTP
  layers are dropped.
- Not implemented (refused by the config check): shared indexers (``indexer_types`` other
  than "full"), grouped routing (``n_group`` > 1), non-default RoPE types, and the configs'
  switches for parts the released model always has (gated MLA, sinks, sandwich norms, iHC).
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self, cast

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.base import BaseModelArgs, create_causal_mask
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
)
from mlx_lm.models.mla import MultiLinear
from mlx_lm.models.switch_layers import SwitchGLU

from exo.engine.models.hy_v3.model import float32_router_logits
from exo.engine.models.hy_v4.engram import (
    EngramHasher,
    EngramTable,
    FloatArray,
    IntArray,
    fp8_round_trip,
)

__all__ = [
    "INDEXED",
    "SLIDING",
    "Attention",
    "CompressedIndexer",
    "DecoderLayer",
    "DenseMLP",
    "EngramLayer",
    "HYV4FlashModel",
    "MoE",
    "Model",
    "ModelArgs",
]

INDEXED = "indexed_attention"
SLIDING = "sliding_attention"
_LAYER_TYPE_NAMES = {
    "deepseek_sparse_attention": INDEXED,
    "indexed_attention": INDEXED,
    "full_attention": INDEXED,
    "sliding_attention": SLIDING,
}
# transformers' HYV4FlashTextConfig.default_theta
_DEFAULT_THETA = {INDEXED: 10_000_000.0, SLIDING: 10_000.0}
# torch.nn.RMSNorm's epsilon when none is given (the Engram norms): float32's machine epsilon
_TORCH_RMS_NORM_EPS = float(np.finfo(np.float32).eps)
# The canonical transformers names of the Engram config keys, and the released config's
_ENGRAM_ALIASES = {
    "ple_layer_ids": "engram_layer_ids",
    "ngram_size": "engram_max_ngram_size",
    "heads_per_ngram": "engram_n_head_per_ngram",
    "ple_embed_dim_per_ngram": "engram_n_embed_per_ngram",
    "ple_layer_head_vocab_sizes": "engram_layer_head_vocab_sizes",
    "ple_pad_id": "engram_pad_id",
    "seed": "engram_seed",
    "ple_lookup_table_size": "engram_lookup_table_size",
    "moe_hidden_size": "routed_expert_hidden_size",
}
# Elements of the indexer's [batch, queries, heads, groups] float32 scores held at once
_INDEX_SCORE_ELEMENTS = 1 << 26

AttentionCache = KVCache | BatchKVCache | RotatingKVCache | BatchRotatingKVCache
HistoryCache = KVCache | BatchKVCache
LayerCache = AttentionCache | CacheList
Mask = mx.array | Literal["causal"] | None


@dataclass
class ModelArgs(BaseModelArgs):
    """The text config (``text_config`` of the released config.json, merged over its top
    level), under the released config's key names; transformers' canonical names for the
    Engram and latent-expert keys are accepted too."""

    model_type: str
    vocab_size: int
    hidden_size: int = 3072
    intermediate_size: int = 13824
    num_hidden_layers: int = 42
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    enable_lm_head_fp32: bool = True
    # Gated MLA
    num_attention_heads: int = 32
    swa_num_attention_heads: int = 64
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    swa_qk_nope_head_dim: int | None = None
    swa_qk_rope_head_dim: int | None = None
    swa_v_head_dim: int | None = None
    attention_bias: bool = False
    layer_types: list[str] | None = None
    swa_pattern: list[int] | None = None
    sliding_window: int = 512
    rope_parameters: dict[str, Any] | None = None
    rope_theta: float | None = None
    rope_scaling: dict[str, Any] | None = None
    use_mla: bool = True
    gated_mla: bool = True
    gating_type: str = "elementwise"
    learnable_sink: bool = True
    sandwich_norm: bool = True
    dsa_skip_attn_post_norm: bool = False
    # Compressed indexer
    use_dsa: bool = True
    use_compressed_indexer: bool = True
    index_n_heads: int = 16
    index_head_dim: int = 128
    index_topk: int = 2048
    index_kpool: int = 4
    compressed_indexer_compress_ratio: int | None = None
    compressed_indexer_key_pooling: str = "gated"
    compressed_indexer_candidate_topk: int | None = None
    compressed_indexer_group_topk: int | None = None
    compressed_indexer_skip_fine_select: bool = True
    indexer_types: list[str] | None = None
    # MLPs and the latent MoE
    mlp_layer_types: list[str] | None = None
    first_k_dense_replace: int = 1
    n_routed_experts: int = 512
    num_experts_per_tok: int = 16
    n_shared_experts: int = 1
    moe_intermediate_size: int = 1536
    routed_expert_hidden_size: int = 1536
    routed_scaling_factor: float = 3.998
    norm_topk_prob: bool = True
    n_group: int = 1
    topk_group: int = 1
    moe_router_use_sigmoid: bool = True
    moe_router_enable_expert_bias: bool = True
    swiglu_limit: float = 10.0
    # Hyper-connections
    enable_ihc: bool = True
    hc_mult: int = 4
    hc_magnitude: float = 2.0
    hc_eps: float = 1e-6
    # Engram
    engram_layer_ids: list[int] | None = None
    engram_max_ngram_size: int = 3
    engram_n_head_per_ngram: int = 8
    engram_n_embed_per_ngram: int = 768
    engram_layer_head_vocab_sizes: dict[str, list[list[int]]] = field(
        default_factory=dict[str, list[list[int]]]
    )
    engram_pad_id: int = 120002
    engram_seed: int = 0
    engram_lookup_table_size: int = 120818

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> Self:
        text = cast(dict[str, Any], params.get("text_config") or {})
        merged = {**params, **text}
        # The checkpoint's model_type, not its text config's
        merged["model_type"] = params.get("model_type", text.get("model_type"))
        merged["tie_word_embeddings"] = params.get(
            "tie_word_embeddings", text.get("tie_word_embeddings", False)
        )
        for canonical, released in _ENGRAM_ALIASES.items():
            if canonical in merged and released not in merged:
                merged[released] = merged[canonical]
        return cast(Self, super().from_dict(merged))

    def __post_init__(self) -> None:
        self._check_supported()
        if self.compressed_indexer_compress_ratio is not None:
            self.index_kpool = self.compressed_indexer_compress_ratio
        n = self.num_hidden_layers
        if self.layer_types is None:
            if self.swa_pattern is not None:
                self.layer_types = [
                    SLIDING if sliding else INDEXED for sliding in self.swa_pattern
                ]
            else:
                # transformers' default: two indexed layers, then one in four
                self.layer_types = [
                    INDEXED if i < 2 or (i - 1) % 4 == 0 else SLIDING for i in range(n)
                ]
        unknown = {t for t in self.layer_types if t not in _LAYER_TYPE_NAMES}
        if unknown:
            raise NotImplementedError(f"hy_v4_flash: layer types {sorted(unknown)}")
        self.layer_types = [_LAYER_TYPE_NAMES[t] for t in self.layer_types][:n]
        if self.mlp_layer_types is None:
            dense = min(self.first_k_dense_replace, n)
            self.mlp_layer_types = ["dense"] * dense + ["sparse"] * (n - dense)
        self.mlp_layer_types = self.mlp_layer_types[:n]
        if len(self.layer_types) < n or len(self.mlp_layer_types) < n:
            raise ValueError(f"hy_v4_flash: fewer layer types than {n} layers")
        if self.index_topk % self.index_kpool:
            raise ValueError(
                "hy_v4_flash: index_topk must be a multiple of index_kpool"
            )
        if self.index_head_dim < self.qk_rope_head_dim:
            raise ValueError("hy_v4_flash: the indexer heads are narrower than RoPE")
        for layer_id in self.engram_layer_ids or []:
            if str(layer_id) not in self.engram_layer_head_vocab_sizes:
                raise ValueError(
                    f"hy_v4_flash: no hash-head sizes for Engram layer {layer_id}"
                )
        if self.engram_layer_ids and not (
            self.engram_pad_id < self.engram_lookup_table_size
        ):
            raise ValueError(
                "hy_v4_flash: the Engram lookup table must cover the pad id"
            )

    def _check_supported(self) -> None:
        unsupported: list[str] = []
        for name, value, expected in (
            ("use_mla", self.use_mla, True),
            ("gated_mla", self.gated_mla, True),
            ("gating_type", self.gating_type, "elementwise"),
            ("learnable_sink", self.learnable_sink, True),
            ("sandwich_norm", self.sandwich_norm, True),
            ("dsa_skip_attn_post_norm", self.dsa_skip_attn_post_norm, False),
            ("use_dsa", self.use_dsa, True),
            ("use_compressed_indexer", self.use_compressed_indexer, True),
            (
                "compressed_indexer_key_pooling",
                self.compressed_indexer_key_pooling,
                "gated",
            ),
            (
                "compressed_indexer_skip_fine_select",
                self.compressed_indexer_skip_fine_select,
                True,
            ),
            ("enable_ihc", self.enable_ihc, True),
            ("moe_router_use_sigmoid", self.moe_router_use_sigmoid, True),
            ("moe_router_enable_expert_bias", self.moe_router_enable_expert_bias, True),
            ("n_group", self.n_group, 1),
            ("rope_scaling", self.rope_scaling, None),
        ):
            if value != expected:
                unsupported.append(f"{name}={value!r}")
        if self.indexer_types is not None and any(
            t != "full" for t in self.indexer_types
        ):
            unsupported.append("shared indexers (indexer_types)")
        ratio = self.compressed_indexer_compress_ratio or self.index_kpool
        if (
            self.compressed_indexer_candidate_topk is not None
            and self.compressed_indexer_candidate_topk != self.index_topk
        ) or (
            self.compressed_indexer_group_topk is not None
            and self.compressed_indexer_group_topk * ratio != self.index_topk
        ):
            unsupported.append("an indexer whose group and token budgets differ")
        if unsupported:
            raise NotImplementedError(f"hy_v4_flash: {', '.join(unsupported)}")

    def is_sliding(self, layer: int) -> bool:
        assert self.layer_types is not None
        return self.layer_types[layer] == SLIDING

    def is_sparse(self, layer: int) -> bool:
        assert self.mlp_layer_types is not None
        return self.mlp_layer_types[layer] == "sparse"

    def has_engram(self, layer: int) -> bool:
        # Engram layer ids are one-based
        return layer + 1 in (self.engram_layer_ids or [])

    def rope_theta_of(self, layer_type: str) -> float:
        """The RoPE base of a layer type. rope_parameters is per layer type (under either
        its legacy or its canonical name), or one set for both."""
        parameters = self.rope_parameters or {}
        nested = {
            _LAYER_TYPE_NAMES.get(name, name): value
            for name, value in parameters.items()
            if isinstance(value, dict)
        }
        own = cast(dict[str, Any], nested.get(layer_type, {}))
        if not nested:
            own = parameters
        rope_type = own.get("rope_type", own.get("type", "default"))
        if rope_type != "default":
            raise NotImplementedError(f"hy_v4_flash: rope_type {rope_type!r}")
        theta = own.get("rope_theta", self.rope_theta)
        return float(theta) if theta is not None else _DEFAULT_THETA[layer_type]

    @property
    def index_select_groups(self) -> int:
        """Groups an indexed query picks before its own: (index_topk - kpool) / kpool."""
        return (self.index_topk - self.index_kpool) // self.index_kpool


def _float32_linear(layer: nn.Module, x: mx.array) -> mx.array:
    """``F.linear(x.float(), weight.float())``, for plain and (affine) quantised layers."""
    return float32_router_logits(layer, x)


class _Float32Head:
    """``_float32_linear`` on the LM head, with its float32 operands cast once rather
    than on every forward: the bf16 weight (vocabulary x hidden, 120832 x 3072) would be
    a 1.5 GB float32 temporary per step. The same operations on the same values as
    ``_float32_linear``, so the same logits. The model is built before its weights are
    loaded (and the sharding strategies may replace a layer's arrays), so the cast is
    redone whenever the head's arrays are no longer the ones it was made from."""

    def __init__(self) -> None:
        self._sources: tuple[mx.array, ...] = ()
        self._casts: tuple[mx.array, ...] = ()

    def _cast(self, *sources: mx.array) -> tuple[mx.array, ...]:
        if len(sources) != len(self._sources) or any(
            source is not cached
            for source, cached in zip(sources, self._sources, strict=True)
        ):
            self._sources = sources
            self._casts = tuple(source.astype(mx.float32) for source in sources)
        return self._casts

    def __call__(self, head: nn.Module, x: mx.array) -> mx.array:
        x = x.astype(mx.float32)
        weight = head["weight"]
        assert isinstance(weight, mx.array)
        if isinstance(head, nn.QuantizedLinear):
            mode = cast(str, head.mode)
            if mode != "affine":
                # Its scales are exponents: nothing to cast (as _float32_linear)
                return head(x)
            scales, biases = head["scales"], head.get("biases")
            assert isinstance(scales, mx.array) and isinstance(biases, mx.array)
            scales, biases = self._cast(scales, biases)
            return mx.quantized_matmul(
                x,
                weight,
                scales,
                biases,
                transpose=True,
                group_size=cast(int, head.group_size),
                bits=cast(int, head.bits),
                mode=mode,
            )
        (weight,) = self._cast(weight)
        return x @ weight.T


def _rope(
    x: mx.array, dims: int, theta: float, offset: int | mx.array, scale: float = 1.0
) -> mx.array:
    """The reference's interleaved RoPE (rotate pairs 2i, 2i+1) on the first ``dims``
    features of (B, *, T, D), at positions (offset + t) * scale."""
    return mx.fast.rope(
        x, dims, traditional=True, base=theta, scale=scale, offset=offset
    )


def _rope_tail(
    x: mx.array, dims: int, theta: float, offset: int | mx.array, scale: float = 1.0
) -> mx.array:
    """RoPE on the last ``dims`` features (the indexer's layout)."""
    head, tail = mx.split(x, [x.shape[-1] - dims], axis=-1)
    return mx.concatenate([head, _rope(tail, dims, theta, offset, scale)], axis=-1)


def _cache_rows(
    cache: AttentionCache | HistoryCache | None,
) -> tuple[int | mx.array, mx.array | None]:
    """The position of the call's first token (one for every row, or each row's) and the
    rows' left padding (batched caches)."""
    if cache is None:
        return 0, None
    if isinstance(cache, (BatchKVCache, BatchRotatingKVCache)):
        return cache.offset, cache.left_padding
    return cache.offset, None


class CompressedIndexer(nn.Module):
    """``HYV4FlashCompressedIndexer`` (with ``HYV4FlashKeyCompressor``): picks the groups of
    ``index_kpool`` tokens each query of an indexed layer attends to. Module names are the
    checkpoint's (transformers renames them)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_dims = args.qk_rope_head_dim
        self.kpool = args.index_kpool
        self.index_topk = args.index_topk
        self.select_groups = args.index_select_groups
        self.theta = args.rope_theta_of(INDEXED)
        self.query_projection = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.token_key_projection = nn.Linear(
            args.hidden_size, self.head_dim, bias=False
        )
        self.token_key_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.head_weight_projection = nn.Linear(
            args.hidden_size, self.n_heads, bias=False
        )
        # The key compressor: float32 in the checkpoint, and run in float32
        self.key_value_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.key_gate_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.key_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.intra_group_ape = mx.zeros((self.kpool, self.head_dim))

    def token_keys(self, x: mx.array) -> mx.array:
        """The token keys (B, L, head_dim) the groups are pooled from."""
        return self.token_key_norm(self.token_key_projection(x))

    def _group_keys(
        self, keys: mx.array, left_padding: mx.array | None, n_groups: int
    ) -> mx.array:
        """The rotated group keys (B, 1, groups, head_dim) of each row's groups of kpool
        consecutive tokens, counted from its first token."""
        batch, n_keys, width = keys.shape
        span = n_groups * self.kpool
        if left_padding is None:
            grouped = keys[:, :span]
        else:
            columns = left_padding[:, None] + mx.arange(span)[None]
            columns = mx.clip(columns, 0, n_keys - 1)[..., None]
            grouped = mx.take_along_axis(keys, columns, axis=1)
        grouped = grouped.reshape(batch, n_groups, self.kpool, width).astype(mx.float32)
        values = _float32_linear(self.key_value_projection, grouped)
        gates = _float32_linear(self.key_gate_projection, grouped)
        gates = gates + self.intra_group_ape.astype(mx.float32)
        weights = mx.softmax(gates, axis=2, precise=True)
        pooled = self.key_norm((values * weights).sum(axis=2)).astype(keys.dtype)
        # Rotated at each group's first token: positions 0, kpool, 2 kpool, ...
        return _rope_tail(
            pooled[:, None], self.rope_dims, self.theta, 0, scale=float(self.kpool)
        )

    def select(
        self,
        x: mx.array,
        q_resid: mx.array,
        keys: mx.array,
        start: int | mx.array,
        left_padding: mx.array | None,
    ) -> mx.array | None:
        """The keys each query attends to, (B, 1, L, N) over the cache's N columns, or None
        while every query sees at most ``index_topk`` tokens (every earlier group is picked,
        so attention is plain causal). ``keys`` (B, N, head_dim) are the cached token keys
        and ``start`` the position of the call's first query."""
        batch, length, _ = x.shape
        n_keys = keys.shape[1]
        if n_keys <= self.index_topk:
            return None
        n_groups = n_keys // self.kpool
        group_keys = self._group_keys(keys, left_padding, n_groups).astype(mx.float32)
        group_keys = group_keys.swapaxes(-1, -2)  # (B, 1, D, G)

        queries = self.query_projection(q_resid).reshape(
            batch, length, self.n_heads, self.head_dim
        )
        queries = _rope_tail(
            queries.transpose(0, 2, 1, 3), self.rope_dims, self.theta, start
        )
        queries = queries.transpose(0, 2, 1, 3).astype(mx.float32)  # (B, L, H, D)
        head_weights = self.head_weight_projection(x).astype(mx.float32) * (
            self.n_heads**-0.5 * self.head_dim**-0.5
        )

        first = (
            start[:, None] if isinstance(start, mx.array) else mx.array([[start]])
        ).astype(mx.int32)
        positions = first + mx.arange(length, dtype=mx.int32)[None]  # (B or 1, L)
        token = mx.arange(n_keys, dtype=mx.int32)[None]
        if left_padding is not None:
            token = token - left_padding[:, None].astype(mx.int32)  # (B or 1, N)
        token_group = token // self.kpool
        in_a_group = (token >= 0) & (token_group < n_groups)
        token_group = mx.clip(token_group, 0, n_groups - 1)
        picks = min(self.select_groups, n_groups)

        block = max(
            1, min(length, _INDEX_SCORE_ELEMENTS // (batch * self.n_heads * n_groups))
        )
        selections: list[mx.array] = []
        for s in range(0, length, block):
            e = min(length, s + block)
            scores = mx.maximum(queries[:, s:e] @ group_keys, 0)  # (B, Lb, H, G)
            scores = (head_weights[:, s:e, None, :] @ scores)[:, :, 0]  # (B, Lb, G)
            query = mx.broadcast_to(positions[:, s:e], (batch, e - s))
            own_group = query // self.kpool
            # The query's own group is always kept; the others compete if strictly earlier
            earlier = mx.arange(n_groups)[None, None] < own_group[..., None]
            scores = mx.where(earlier, scores, -mx.inf)
            top = mx.argpartition(-scores, kth=picks - 1, axis=-1)[..., :picks]
            top = mx.stop_gradient(top)
            picked = mx.take_along_axis(scores, top, axis=-1) > -mx.inf
            groups = mx.put_along_axis(
                mx.zeros((batch, e - s, n_groups + 1), dtype=mx.bool_),
                mx.where(picked, top, n_groups),
                mx.array(True),
                axis=-1,
            )[..., :n_groups]
            index = mx.broadcast_to(token_group[:, None], (batch, e - s, n_keys))
            selected = mx.take_along_axis(groups, index, axis=-1) & in_a_group[:, None]
            own = (token[:, None] >= (own_group * self.kpool)[..., None]) & (
                token[:, None] <= query[..., None]
            )
            chunk = selected | own
            if length > block:
                mx.eval(chunk)
            selections.append(chunk)
        keep = selections[0] if len(selections) == 1 else mx.concatenate(selections, 1)
        return mx.stop_gradient(keep[:, None])


class Attention(nn.Module):
    """``HYV4FlashAttention``: gated MLA with learned sinks, on an indexed or a sliding
    layer (whose head count and RoPE base are its own). Module names are the checkpoint's:
    ``linear_gate`` (transformers' ``gate_proj``), ``learnable_sink_param`` (``sinks``),
    ``post_proj_norm`` (the decoder layer's ``post_self_attn_layernorm``)."""

    def __init__(self, args: ModelArgs, layer: int):
        super().__init__()
        self.sliding = args.is_sliding(layer)
        layer_type = SLIDING if self.sliding else INDEXED
        if self.sliding:
            self.num_heads = args.swa_num_attention_heads
            self.qk_nope_head_dim = args.swa_qk_nope_head_dim or args.qk_nope_head_dim
            self.qk_rope_head_dim = args.swa_qk_rope_head_dim or args.qk_rope_head_dim
            self.v_head_dim = args.swa_v_head_dim or args.v_head_dim
        else:
            self.num_heads = args.num_attention_heads
            self.qk_nope_head_dim = args.qk_nope_head_dim
            self.qk_rope_head_dim = args.qk_rope_head_dim
            self.v_head_dim = args.v_head_dim
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scale = self.qk_head_dim**-0.5
        self.theta = args.rope_theta_of(layer_type)
        self.window = args.sliding_window
        hidden = args.hidden_size
        bias = args.attention_bias
        heads = self.num_heads

        self.q_a_proj = nn.Linear(hidden, args.q_lora_rank, bias=bias)
        self.q_a_layernorm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, heads * self.qk_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden, self.kv_lora_rank + self.qk_rope_head_dim, bias=bias
        )
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=args.rms_norm_eps)
        # kv_b_proj, split per head into its key and value halves
        self.embed_q = MultiLinear(self.qk_nope_head_dim, self.kv_lora_rank, heads)
        self.unembed_out = MultiLinear(self.kv_lora_rank, self.v_head_dim, heads)
        self.o_proj = nn.Linear(heads * self.v_head_dim, hidden, bias=bias)
        self.linear_gate = nn.Linear(hidden, heads * self.v_head_dim, bias=False)
        self.learnable_sink_param = mx.zeros((heads,))
        self.post_proj_norm = nn.RMSNorm(hidden, eps=args.rms_norm_eps)
        self.compressed_indexer: CompressedIndexer | None = (
            None if self.sliding else CompressedIndexer(args)
        )

    def __call__(self, x: mx.array, cache: AttentionCache | None) -> mx.array:
        batch, length, _ = x.shape
        start, left_padding = _cache_rows(cache)
        gate = self.linear_gate(x).reshape(batch, length, -1, self.v_head_dim)

        q_resid = self.q_a_layernorm(self.q_a_proj(x))
        queries = self.q_b_proj(q_resid).reshape(batch, length, -1, self.qk_head_dim)
        q_nope, q_pe = mx.split(
            queries.transpose(0, 2, 1, 3), [self.qk_nope_head_dim], axis=-1
        )
        latent, k_pe = mx.split(
            self.kv_a_proj_with_mqa(x), [self.kv_lora_rank], axis=-1
        )
        latent = self.kv_a_layernorm(latent)[:, None]  # (B, 1, L, kv_lora_rank)
        q_pe = _rope(q_pe, self.qk_rope_head_dim, self.theta, start)
        k_pe = _rope(k_pe[:, None], self.qk_rope_head_dim, self.theta, start)

        # The cache's "values" are the rotated keys, then (indexed layers) the indexer's
        values = k_pe
        if self.compressed_indexer is not None:
            token_keys = self.compressed_indexer.token_keys(x)[:, None]
            values = mx.concatenate([k_pe, token_keys.astype(k_pe.dtype)], axis=-1)

        mask = self._mask_before_update(cache, length)
        if cache is not None:
            latent, values = cache.update_and_fetch(latent, values)
        k_pe = values[..., : self.qk_rope_head_dim]
        if self.sliding and isinstance(cache, (KVCache, BatchKVCache)):
            latent, k_pe, mask = self._window(latent, k_pe, cache, length)

        if self.compressed_indexer is not None:
            selected = self.compressed_indexer.select(
                x,
                q_resid,
                values[:, 0, :, self.qk_rope_head_dim :],
                start,
                left_padding,
            )
            if selected is not None:
                # The selection is causal (and skips the left padding) by construction
                mask = selected

        out = self._attend(q_nope, q_pe, latent, k_pe, mask)  # (B, H, L, v)
        out = out.transpose(0, 2, 1, 3) * mx.sigmoid(gate)
        return self.post_proj_norm(self.o_proj(out.reshape(batch, length, -1)))

    def _mask_before_update(self, cache: AttentionCache | None, length: int) -> Mask:
        if cache is None:
            if self.sliding and length > self.window:
                return cast(
                    mx.array, create_causal_mask(length, 0, window_size=self.window)
                )
            return "causal" if length > 1 else None
        if isinstance(cache, (RotatingKVCache, BatchRotatingKVCache)):
            return cast(Mask, cache.make_mask(length, window_size=self.window))
        if self.sliding:
            return None  # made once the cache is sliced (_window)
        return cast(Mask, cache.make_mask(length, return_array=False, window_size=None))

    def _window(
        self,
        latent: mx.array,
        k_pe: mx.array,
        cache: KVCache | BatchKVCache,
        length: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """The keys a sliding layer's queries can see of a full cache, and their mask."""
        before = latent.shape[2] - length
        first = max(0, before - (self.window - 1))
        left_padding = (
            cache.left_padding - first if isinstance(cache, BatchKVCache) else None
        )
        mask = create_causal_mask(
            length, before - first, window_size=self.window, left_padding=left_padding
        )
        return latent[:, :, first:], k_pe[:, :, first:], mask

    def _attend(
        self,
        q_nope: mx.array,
        q_pe: mx.array,
        latent: mx.array,
        k_pe: mx.array,
        mask: Mask,
    ) -> mx.array:
        sinks = self.learnable_sink_param.astype(q_nope.dtype)
        if q_nope.shape[2] == 1:
            # Absorbed: scores over the latent, the RoPE part added as a mask
            q_latent = self.embed_q(q_nope)
            rope_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
            if isinstance(mask, mx.array):
                rope_scores = mx.where(
                    mask,
                    rope_scores,
                    mx.array(mx.finfo(rope_scores.dtype).min, rope_scores.dtype),
                )
            out = mx.fast.scaled_dot_product_attention(
                q_latent,
                latent,
                latent,
                scale=self.scale,
                mask=rope_scores,
                sinks=sinks,
            )
            return self.unembed_out(out)
        keys_nope = self.embed_q(latent, transpose=False)  # (B, H, N, nope)
        values = self.unembed_out(latent)  # (B, H, N, v)
        keys = mx.concatenate(
            [
                keys_nope,
                mx.broadcast_to(k_pe, (*keys_nope.shape[:3], k_pe.shape[-1])),
            ],
            axis=-1,
        )
        queries = mx.concatenate([q_nope, q_pe], axis=-1)
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask, sinks=sinks
        )


class MLP(nn.Module):
    """``HYV4FlashMLP`` (the shared expert): no clamp."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DenseMLP(MLP):
    """The dense layers' MLP, with its sandwich norm (``post_fc2_norm``; transformers'
    ``post_mlp_layernorm``)."""

    def __init__(self, args: ModelArgs):
        super().__init__(args.hidden_size, args.intermediate_size)
        self.post_fc2_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        return self.post_fc2_norm(super().__call__(x))


class ClampedSwiGLU(nn.Module):
    """``HYV4FlashExperts._apply_gate``: the gate clamped above, the up projection on both
    sides, at ``swiglu_limit`` (off at or below zero)."""

    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        if self.limit > 0:
            gate = mx.minimum(gate, self.limit)
            x = mx.clip(x, -self.limit, self.limit)
        return nn.silu(gate) * x


class Router(nn.Module):
    """``HYV4FlashTopkRouter``: sigmoid scores in float32, the top k chosen on the scores
    plus the expert bias, weighted by the chosen (unbiased) scores, normalised and scaled."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.scaling = args.routed_scaling_factor
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.n_routed_experts,))

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """The chosen experts' indices and their (float32) weights."""
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        biased = scores + self.e_score_correction_bias.astype(mx.float32)
        k = self.top_k
        indices = mx.stop_gradient(
            mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k]
        )
        weights = mx.take_along_axis(scores, indices, axis=-1)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
        return indices, weights * self.scaling


class MoE(nn.Module):
    """``HYV4FlashMoE``: the routed experts run in a latent projection of the hidden state
    (``routed_expert_down_proj`` in, ``routed_expert_up_proj`` out; transformers'
    ``pre_expert_proj`` / ``post_expert_proj``), the router and the shared expert see the
    full width. Returns the sum before the block's norm (``combine_output_norm``), which
    the decoder layer applies: under tensor parallelism the sum is all-reduced first."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate = Router(args)
        self.switch_mlp = SwitchGLU(
            args.routed_expert_hidden_size,
            args.moe_intermediate_size,
            args.n_routed_experts,
            activation=ClampedSwiGLU(args.swiglu_limit),
        )
        self.shared_experts = MLP(
            args.hidden_size, args.moe_intermediate_size * args.n_shared_experts
        )
        self.routed_expert_down_proj = nn.Linear(
            args.hidden_size, args.routed_expert_hidden_size, bias=False
        )
        self.routed_expert_up_proj = nn.Linear(
            args.routed_expert_hidden_size, args.hidden_size, bias=False
        )
        self.combine_output_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        indices, weights = self.gate.route(x)
        experts = self.switch_mlp(self.routed_expert_down_proj(x), indices)
        routed = (experts.astype(mx.float32) * weights[..., None]).sum(axis=-2)
        routed = self.routed_expert_up_proj(routed.astype(x.dtype))
        return routed + self.shared_experts(x)


class HyperConnection(nn.Module):
    """``HYV4FlashHyperConnection`` (the checkpoint's ``hc_pre``): mixes the streams into
    the block's input and gives each stream's weight for the block's output. Float32."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hc_mult = args.hc_mult
        self.eps = args.hc_eps
        self.norm_eps = args.rms_norm_eps
        self.magnitude = args.hc_magnitude
        self.hc_fn = mx.zeros((2 * args.hc_mult, args.hc_mult * args.hidden_size))
        self.hc_base = mx.zeros((2 * args.hc_mult,))
        self.hc_scale = mx.zeros((2,))

    def mix(self, streams: mx.array) -> tuple[mx.array, mx.array]:
        """(each stream's output weight (B, L, hc) in float32, the block input (B, L, D))."""
        batch, length, hc, width = streams.shape
        flat = streams.reshape(batch, length, hc * width).astype(mx.float32)
        inverse_rms = mx.rsqrt(
            mx.mean(flat * flat, axis=-1, keepdims=True) + self.norm_eps
        )
        mixes = (flat @ self.hc_fn.astype(mx.float32).T) * inverse_rms
        base = self.hc_base.astype(mx.float32)
        scale = self.hc_scale.astype(mx.float32)
        pre = mx.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + self.eps
        post = self.magnitude * mx.sigmoid(mixes[..., hc:] * scale[1] + base[hc:])
        post = post + self.eps
        mixed = (pre[..., None] * streams.astype(mx.float32)).sum(axis=2)
        return post, mixed.astype(streams.dtype)


class HyperConnectionSite(nn.Module):
    """The checkpoint's ``hc_attn_layer`` / ``hc_mlp_layer``, which hold ``hc_pre``."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hc_pre = HyperConnection(args)


class HyperHead(nn.Module):
    """``HYV4FlashHyperHead``: the streams' final collapse. Float32."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.eps = args.hc_eps
        self.norm_eps = args.rms_norm_eps
        self.hc_head_fn = mx.zeros((args.hc_mult, args.hc_mult * args.hidden_size))
        self.hc_head_base = mx.zeros((args.hc_mult,))
        self.hc_head_scale = mx.zeros((1,))

    def __call__(self, streams: mx.array) -> mx.array:
        batch, length, hc, width = streams.shape
        flat = streams.reshape(batch, length, hc * width).astype(mx.float32)
        inverse_rms = mx.rsqrt(
            mx.mean(flat * flat, axis=-1, keepdims=True) + self.norm_eps
        )
        mixes = (flat @ self.hc_head_fn.astype(mx.float32).T) * inverse_rms
        pre = mx.sigmoid(
            mixes * self.hc_head_scale.astype(mx.float32)
            + self.hc_head_base.astype(mx.float32)
        )
        pre = pre + self.eps
        return (
            (pre[..., None] * streams.astype(mx.float32))
            .sum(axis=2)
            .astype(streams.dtype)
        )


def _add_to_streams(post: mx.array, out: mx.array, streams: mx.array) -> mx.array:
    """streams + each stream's weight times the block's output, in float32."""
    added = post[..., None] * out.astype(mx.float32)[:, :, None, :]
    return (added + streams.astype(mx.float32)).astype(streams.dtype)


class _EngramTableWeight(nn.Module):
    def __init__(self, rows: int, width: int):
        super().__init__()
        self.weight = mx.zeros((rows, width))


class _EngramTableHolder(nn.Module):
    """Holds the table under its checkpoint name (``multi_head_embedding.embedding``) until
    ``sanitize`` drops it: a tiny checkpoint saves it from there, and every checkpoint is
    read from its files (``EngramLayer.attach_table``)."""

    def __init__(self, rows: int, width: int):
        super().__init__()
        self.embedding = _EngramTableWeight(rows, width)


class EngramLayer(nn.Module):
    """``HYV4FlashEngramLayer``: a hashed bigram and trigram lookup, added to the streams
    before attention. The hash and the table read run on the host (engram.py)."""

    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = args.hidden_size
        self.hc_mult = args.hc_mult
        self.ngram_size = args.engram_max_ngram_size
        self.pad_id = args.engram_pad_id
        self.width = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
        self._hasher = EngramHasher(
            args.engram_layer_head_vocab_sizes[str(layer_id)],
            args.engram_n_head_per_ngram,
            args.engram_max_ngram_size,
            args.engram_pad_id,
            args.engram_seed,
            layer_id,
        )
        # Row ids (n,) to rows (n, width) in float32: an EngramTable once attached
        self._table: Callable[[IntArray], FloatArray] | None = None
        heads = self._hasher.heads
        engram_size = (self.ngram_size - 1) * args.engram_n_embed_per_ngram

        self.lookup_table = mx.arange(args.engram_lookup_table_size, dtype=mx.int32)
        self.multi_head_embedding: nn.Module = _EngramTableHolder(
            self._hasher.rows, self.width
        )
        self.lookup_per_head_norms = [
            nn.RMSNorm(self.width, eps=_TORCH_RMS_NORM_EPS) for _ in range(heads)
        ]
        self.value_proj = nn.Linear(engram_size, args.hidden_size)
        self.key_projs = [
            nn.Linear(engram_size, args.hidden_size) for _ in range(args.hc_mult)
        ]
        self.norm_key = [
            nn.RMSNorm(args.hidden_size, eps=_TORCH_RMS_NORM_EPS)
            for _ in range(args.hc_mult)
        ]
        self.norm_query = [
            nn.RMSNorm(args.hidden_size, eps=_TORCH_RMS_NORM_EPS)
            for _ in range(args.hc_mult)
        ]
        self.unified_pre_gamma = mx.ones((args.hidden_size,))
        self.unified_per_hc_scales = [
            mx.zeros((args.hidden_size,)) for _ in range(args.hc_mult)
        ]

    @property
    def table_rows(self) -> int:
        return self._hasher.rows

    def drop_table(self) -> None:
        """Take the table out of the parameters: it is read from the files instead."""
        self.multi_head_embedding = nn.Module()

    def attach_table(self, table: Callable[[IntArray], FloatArray]) -> None:
        self._table = table

    def _ngrams(self, ids: IntArray, history: HistoryCache | None) -> IntArray:
        """(B, L, ngram_size): each token, then the ones before it (the pad id before the
        sequence's start). The tokens are added to the history cache."""
        batch, length = ids.shape
        context = self.ngram_size - 1
        if history is None:
            window = np.concatenate(
                [np.full((batch, context), self.pad_id, dtype=np.int64), ids], axis=1
            )
        else:
            tokens = mx.array(ids.astype(np.int32))[:, None, :, None]
            everything, _ = history.update_and_fetch(tokens, tokens)
            n_tokens = everything.shape[2]
            first = n_tokens - length - context
            kept = np.array(everything[:, 0, max(0, first) :, 0], dtype=np.int64)
            column = np.arange(max(0, first), n_tokens)[None]
            if isinstance(history, BatchKVCache):
                # A row's columns before its first token are its left padding
                padding = np.array(history.left_padding, dtype=np.int64)[:, None]
                kept = np.where(column >= padding, kept, self.pad_id)
            window = np.concatenate(
                [
                    np.full((batch, max(0, -first)), self.pad_id, dtype=np.int64),
                    kept,
                ],
                axis=1,
            )
        return np.stack(
            [window[:, context - k : context - k + length] for k in range(context + 1)],
            axis=-1,
        )

    def __call__(
        self, streams: mx.array, ids: IntArray, history: HistoryCache | None
    ) -> mx.array:
        """The residual to add to the streams (B, L, hc, D) for the tokens ``ids``."""
        if self._table is None:
            raise RuntimeError(
                "hy_v4_flash: the Engram table is not attached "
                "(Model.attach_engram_tables after loading)"
            )
        if self._hasher.source is not self.lookup_table:
            # The map the checkpoint loaded (the multipliers depend on it)
            self._hasher.set_lookup_table(np.array(self.lookup_table, dtype=np.int64))
            self._hasher.source = self.lookup_table
        batch, length = ids.shape
        rows = self._hasher(self._ngrams(ids, history))  # (B, L, heads)
        heads = rows.shape[-1]
        looked_up = fp8_round_trip(
            self._table(rows.reshape(-1)), bfloat16=streams.dtype == mx.bfloat16
        )
        embeddings = mx.array(looked_up).reshape(batch, length, heads, self.width)
        embeddings = embeddings.astype(streams.dtype)
        normed = mx.stack(
            [
                norm(embeddings[:, :, h])
                for h, norm in enumerate(self.lookup_per_head_norms)
            ],
            axis=2,
        ).reshape(batch, length, heads * self.width)

        gates: list[mx.array] = []
        for c in range(self.hc_mult):
            key = self.norm_key[c](self.key_projs[c](normed))
            query = self.norm_query[c](streams[:, :, c])
            gate = (key * query).sum(axis=-1) * self.hidden_size**-0.5
            # A square root on the magnitude keeps the gate responsive as it grows
            gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
            gates.append(mx.sigmoid(gate))
        gate_streams = mx.stack(gates, axis=2)[..., None]  # (B, L, hc, 1)

        value = mx.fast.rms_norm(self.value_proj(normed), None, _TORCH_RMS_NORM_EPS)
        main = self.unified_pre_gamma * value  # (B, L, D)
        branch = mx.stack(
            [scale * main for scale in self.unified_per_hc_scales], axis=2
        )
        out = gate_streams * main[:, :, None] + branch
        keep = mx.array(ids != self.pad_id)[:, :, None, None]
        return mx.where(keep, out, mx.zeros_like(out))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer: int):
        super().__init__()
        self.layer_index = layer
        self.sliding = args.is_sliding(layer)
        self.sparse = args.is_sparse(layer)
        self.self_attn = Attention(args, layer)
        self.mlp: MoE | DenseMLP = MoE(args) if self.sparse else DenseMLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.hc_attn_layer = HyperConnectionSite(args)
        self.hc_mlp_layer = HyperConnectionSite(args)
        self.engram_layer: EngramLayer | None = (
            EngramLayer(args, layer + 1) if args.has_engram(layer) else None
        )

    def __call__(
        self,
        streams: mx.array,
        cache: LayerCache | None = None,
        ids: IntArray | None = None,
    ) -> mx.array:
        attention_cache: AttentionCache | None
        history: HistoryCache | None = None
        if isinstance(cache, CacheList):
            attention_cache = cast(AttentionCache, cache[0])
            history = cast(HistoryCache, cache[1])
        else:
            attention_cache = cache
        if self.engram_layer is not None:
            if ids is None:
                raise ValueError("hy_v4_flash: the Engram layers need the token ids")
            streams = streams + self.engram_layer(streams, ids, history)

        post, x = self.hc_attn_layer.hc_pre.mix(streams)
        x = self.self_attn(self.input_layernorm(x), attention_cache)
        streams = _add_to_streams(post, x, streams)

        post, x = self.hc_mlp_layer.hc_pre.mix(streams)
        x = self.mlp(self.post_attention_layernorm(x))
        if self.sparse:
            # After the tensor-parallel all-reduce (sharding.py wraps the MoE)
            x = cast(MoE, self.mlp).combine_output_norm(x)
        return _add_to_streams(post, x, streams)


class HYV4FlashModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.hc_head = HyperHead(args)
        # Set by tensor parallelism: the ranks meet after their host Engram reads
        self.tensor_group: mx.distributed.Group | None = None

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        layer_caches: Sequence[LayerCache | None] = (
            cache if cache is not None else [None] * len(self.layers)
        )
        has_engram = any(layer.engram_layer is not None for layer in self.layers)
        # The n-gram hash runs on the host: it needs the token ids there
        ids: IntArray | None = (
            np.array(inputs, dtype=np.int64).reshape(inputs.shape[0], -1)
            if has_engram
            else None
        )
        streams = mx.repeat(h[:, :, None, :], self.args.hc_mult, axis=2)
        for layer, layer_cache in zip(self.layers, layer_caches, strict=True):
            streams = layer(streams, layer_cache, ids)
        if self.tensor_group is not None and has_engram:
            # The Engram rows are read on the host while the graph is built, which can take
            # one rank much longer than another (a cold page cache). Let every rank finish
            # before any starts the graph, as qwen4_exp does.
            mx.eval(
                mx.distributed.all_sum(
                    mx.array(1.0),
                    group=self.tensor_group,
                    stream=mx.default_stream(mx.Device(mx.cpu)),
                )
            )
        return self.norm(self.hc_head(streams))


_DROPPED_PREFIXES = ("vit.", "model.vit.", "vision_tower.", "model.visual.", "visual.")
_DROPPED_PARTS = (".dfly_layers.", "dfly_layers.", ".mtp.", "mtp.")
_LAYER_INDEX = re.compile(r"^model\.layers\.(\d+)\.")
_PER_EXPERT = re.compile(
    r"^(?P<mlp>.*\.mlp)\.experts\.(?P<expert>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<part>weight|scales|biases)$"
)
# Names some MLX conversions use, to the checkpoint's
_RENAMES = (
    (".mlp.expert_bias", ".mlp.gate.e_score_correction_bias"),
    (".self_attn.indexer.", ".self_attn.compressed_indexer."),
    (".hc_pre.hc_fn.weight", ".hc_pre.hc_fn"),
    (".hc_head.hc_head_fn.weight", ".hc_head.hc_head_fn"),
)
_ENGRAM_TABLE = ".engram_layer.multi_head_embedding.embedding."


def _language_model_key(key: str) -> str:
    for prefix, replacement in (
        ("model.language_model.", "model."),
        ("language_model.model.", "model."),
        ("language_model.", ""),
    ):
        if key.startswith(prefix):
            return replacement + key.removeprefix(prefix)
    return key


def _dequantize_fp8(weight: mx.array, scale_inv: mx.array) -> mx.array:
    """A block-scaled fp8 (e4m3) weight, (..., m, n) with (..., m/128, n/128) inverse
    scales, in bfloat16 (as mlx-lm's DeepSeek V3 does, with leading expert axes)."""
    block = 128
    values = mx.from_fp8(weight, dtype=mx.bfloat16)
    *lead, m, n = values.shape
    pad_m, pad_n = (-m) % block, (-n) % block
    values = mx.pad(values, [(0, 0)] * len(lead) + [(0, pad_m), (0, pad_n)])
    values = values.reshape(
        *lead, (m + pad_m) // block, block, (n + pad_n) // block, block
    )
    values = values * scale_inv[..., :, None, :, None]
    values = values.reshape(*lead, m + pad_m, n + pad_n)
    return values[..., :m, :n].astype(mx.bfloat16)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = HYV4FlashModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        # Not an array, so not a parameter
        self._float32_head = _Float32Head()

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        if self.args.enable_lm_head_fp32:
            return self._float32_head(self.lm_head, out)
        return self.lm_head(out)

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[LayerCache]:
        """Indexed layers: a KVCache of the latent (keys) and the rotated keys and indexer
        keys (values). Sliding layers: a RotatingKVCache of the window. Engram layers keep
        a full KVCache whatever their kind, next to a KVCache of their token history."""
        caches: list[LayerCache] = []
        for layer in self.layers:
            if layer.engram_layer is not None:
                caches.append(CacheList(KVCache(), KVCache()))
            elif layer.sliding:
                caches.append(RotatingKVCache(max_size=self.args.sliding_window))
            else:
                caches.append(KVCache())
        return caches

    def attach_engram_tables(self, model_path: Path) -> None:
        """Memory-map the Engram tables of this model's (or pipeline stage's) layers from
        the checkpoint at ``model_path``, and read them once in the background so that row
        reads come from the page cache."""
        index = model_path / "model.safetensors.index.json"
        names: set[str] = set()
        if index.exists():
            names = set(
                cast(dict[str, str], json.loads(index.read_text())["weight_map"])
            )
        for layer in self.layers:
            engram = layer.engram_layer
            if engram is None:
                continue
            i = layer.layer_index
            candidates = [
                f"{prefix}layers.{i}{_ENGRAM_TABLE}".removesuffix(".")
                for prefix in (
                    "model.",
                    "language_model.model.",
                    "model.language_model.",
                )
            ]
            prefix = next(
                (c for c in candidates if f"{c}.weight" in names), candidates[0]
            )
            table = EngramTable(model_path, prefix, engram.table_rows, engram.width)
            engram.attach_table(table)
            table.prewarm_in_background()

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Map the official checkpoint's names (and those of the MLX conversions that keep
        them, split or not) to this model's. Drops the vision tower, the DFly2 drafter, MTP
        layers and the Engram tables (read from the files, see attach_engram_tables);
        splits the fused experts and kv_b_proj; dequantises block-fp8 weights."""
        args = self.args
        n_layers = args.num_hidden_layers
        out: dict[str, mx.array] = {}
        scale_inv: dict[str, mx.array] = {}
        for checkpoint_key, value in weights.items():
            key = _language_model_key(checkpoint_key)
            if key.startswith(_DROPPED_PREFIXES) or any(
                part in key for part in _DROPPED_PARTS
            ):
                continue
            layer_match = _LAYER_INDEX.match(key)
            if layer_match is not None and int(layer_match.group(1)) >= n_layers:
                continue
            if _ENGRAM_TABLE in key:
                continue
            for old, new in _RENAMES:
                key = key.replace(old, new)
            if key.endswith("_scale_inv"):
                scale_inv[key.removesuffix("_scale_inv")] = value
                continue
            out[key] = value
        for key, scales in scale_inv.items():
            out[key] = _dequantize_fp8(out[key], scales)

        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}"
            if layer.sparse:
                self._split_experts(out, f"{prefix}.mlp")
            self._split_kv_b(out, f"{prefix}.self_attn", layer.self_attn)
            if layer.engram_layer is not None:
                layer.engram_layer.drop_table()

        if args.tie_word_embeddings:
            out.pop("lm_head.weight", None)
        return out

    def _split_experts(self, weights: dict[str, mx.array], mlp: str) -> None:
        for suffix in ("", ".weight", ".scales", ".biases"):
            part = suffix.removeprefix(".") or "weight"
            fused = weights.pop(f"{mlp}.experts.gate_up_proj{suffix}", None)
            if fused is not None:
                gate, up = mx.split(fused, 2, axis=-2)
                weights[f"{mlp}.switch_mlp.gate_proj.{part}"] = gate
                weights[f"{mlp}.switch_mlp.up_proj.{part}"] = up
            down = weights.pop(f"{mlp}.experts.down_proj{suffix}", None)
            if down is not None:
                weights[f"{mlp}.switch_mlp.down_proj.{part}"] = down
        per_expert: dict[str, dict[int, mx.array]] = {}
        for key in [k for k in weights if k.startswith(f"{mlp}.experts.")]:
            match = _PER_EXPERT.match(key)
            if match is None:
                continue
            target = f"{mlp}.switch_mlp.{match['proj']}.{match['part']}"
            per_expert.setdefault(target, {})[int(match["expert"])] = weights.pop(key)
        for target, experts in per_expert.items():
            if sorted(experts) != list(range(self.args.n_routed_experts)):
                raise ValueError(f"hy_v4_flash: {target} has {len(experts)} experts")
            weights[target] = mx.stack([experts[e] for e in sorted(experts)])

    def _split_kv_b(
        self, weights: dict[str, mx.array], prefix: str, attention: Attention
    ) -> None:
        """kv_b_proj (heads * (nope + v), kv_lora_rank) into embed_q (heads, kv_lora_rank,
        nope) and unembed_out (heads, v, kv_lora_rank). A quantised one is dequantised and
        kept so (about 1 GB for the 42 layers): quantising its halves again, along other
        axes, would round them a second time."""
        key = f"{prefix}.kv_b_proj.weight"
        if key not in weights:
            return
        value = weights.pop(key)
        scales = weights.pop(f"{prefix}.kv_b_proj.scales", None)
        biases = weights.pop(f"{prefix}.kv_b_proj.biases", None)
        rank = attention.kv_lora_rank
        nope, v = attention.qk_nope_head_dim, attention.v_head_dim
        if scales is not None:
            value = mx.dequantize(
                value,
                scales,
                biases,
                group_size=rank // scales.shape[-1],
                bits=value.shape[-1] * 32 // rank,
            )
        value = value.reshape(-1, nope + v, rank)
        weights[f"{prefix}.embed_q.weight"] = mx.contiguous(
            value[:, :nope].swapaxes(-1, -2)
        )
        weights[f"{prefix}.unembed_out.weight"] = mx.contiguous(value[:, nope:])

    @property
    def cast_predicate(self) -> Callable[[str], bool]:
        """Parameters the reference keeps in float32 (for conversions that cast)."""
        kept = (
            ".hc_fn",
            ".hc_base",
            ".hc_scale",
            ".hc_head_fn",
            ".hc_head_base",
            ".hc_head_scale",
            "e_score_correction_bias",
            "learnable_sink_param",
            "key_value_projection.weight",
            "key_gate_projection.weight",
            "compressed_indexer.key_norm.weight",
            "intra_group_ape",
            "lookup_table",
        )

        def predicate(path: str) -> bool:
            return not path.endswith(kept)

        return predicate
