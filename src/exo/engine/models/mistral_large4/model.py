"""Mistral Large 4 (``mistral_large4``, ``MistralLarge4ForConditionalGeneration``), text only,
for MLX.

Provenance
----------
- The reference is Hugging Face transformers' ``mistral_large4`` model:
  https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/mistral_large4/modular_mistral_large4.py
  (and the generated ``modeling_mistral_large4.py`` and ``configuration_mistral_large4.py``),
  tag v5.27.1, commit 7c10499824af65dad91c0f7e0122ab6282d5994c. The checkpoint key renames
  are its ``conversion_mapping.py`` entries ``mistral_large4`` and ``mistral_large4_text`` at
  the same commit. Licence: Apache License 2.0. "Copyright 2026 HuggingFace Inc. team. All
  rights reserved. Licensed under the Apache License, Version 2.0 (the "License"); you may
  not use this file except in compliance with the License. You may obtain a copy of the
  License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law
  or agreed to in writing, software distributed under the License is distributed on an "AS
  IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied."
- The MLX structure (absorbed MLA, module names, the blocked indexer top-k, the FP8 to
  mxfp8 repacking, the KV rows a pipeline stage passes on) follows ml-explore/mlx-lm pull
  request #2018 "Add Mistral Large 4 text model", unmerged, at its head commit
  c41ab208267b9634c653862ebca0a4ce82560fd3 (``mlx_lm/models/mistral_large4/``): the
  implementation the mlx-community conversions (Mistral-Large-4-1T-A52B-Text-{2,3,4}bit)
  were made with, so their weight names load as they are. MIT licence, "Copyright © 2026
  Apple Inc. Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal in the
  Software without restriction, ...". The pinned mlx-lm (0.32.3.dev16+g6b572ab1b) has no
  mistral_large4.
- Ported on 2026-12-21. This file is a modified version: a re-implementation in MLX.

What the model is (checked against the reference, op by op)
----------------------------------------------------------
- MLA with no query LoRA (``q_proj`` straight from the hidden state), a 512-wide latent
  KV and 64 + 64 query/key head dims, 128-wide values. Attention scale ``qk_head_dim**-0.5``
  (128) on every layer: the YaRN config has no ``mscale_all_dim``, so
  ``yarn_apply_mscale`` leaves it as it is.
- NoPE layers (``no_rope_layers[i] == 0``, every 4th): no rotary dims at all; the query's
  128 dims are all "nope", ``kv_a_proj_with_mqa`` makes the latent only, and ``kv_b_proj``
  makes 128-wide nope keys. Their indexer has no RoPE either.
- "LeRoPE": YaRN (factor 2048 over 512 positions, beta 32/1, attention_factor 1, so no
  magnitude scaling), interleaved pairs, with the inverse frequencies multiplied by a
  learned ``exp(alpha)`` (``lerope.alpha``, one per frequency, shared by every layer and
  the indexers).
- "SSMax" softmax scaling: every query head (attention and indexer) is multiplied by
  ``scale[h] * log(position + 1) + bias[h]``.
- DSA indexer per "full" layer: queries from ``LayerNorm(x)`` (eps 1e-6, with bias) through
  ``wq_b`` and the softmax scaling, keys ``LayerNorm(wk(x))`` (eps 1e-6), RoPE on their
  first 64 dims (rope layers only); scores ``sum_h w_h relu(q_h . k) / sqrt(128 * 32)``
  with ``w = weights_proj(x)``; the top ``index_topk`` (2048) causal keys. "shared" layers
  reuse the previous layer's choice. Below ``index_topk`` keys every key is chosen, i.e.
  dense causal attention (here: no top-k at all).
- KV sharing: a layer whose ``kv_source_layers`` entry is an earlier layer has no
  ``kv_a_proj_with_mqa`` / ``kv_a_layernorm`` and attends over that layer's latent cache
  (all of it, this step's rows included) through its own ``kv_b_proj``. In the released
  config layers 39, 43, ..., 71 share NoPE layer 35's cache, and each still runs its own
  indexer (``reuse_but_indexer``).
- MoE: softmax router over 128 experts in float32 (``_keep_in_fp32_modules_strict``),
  top 4, the chosen weights renormalised (+1e-20) and multiplied by
  ``routed_scaling_factor`` (1.0); n_group 1. One shared expert; the first layer dense
  (``mlp_layer_types``). SiLU-gated MLPs.
- ``final_logit_softcapping`` 30: ``tanh(logits / 30) * 30``.
- ``create_compression_mask`` is not a compressed-attention path: it is transformers'
  cumulative valid-token count, used to compact padding out of the indexer keys. A causal
  mask (with exo's batch left padding) does the same here.

Local changes against the reference
-----------------------------------
- MLX building blocks: ``nn.RMSNorm`` / ``nn.LayerNorm``, ``mx.fast.rope`` with the
  frequencies computed here as transformers computes YaRN's, mlx-lm's ``MultiLinear``
  (``kv_b_proj`` absorbed into ``embed_q`` / ``unembed_out``, so the cache holds the
  compressed latent), ``SwitchGLU`` for the routed experts and mlx-lm's
  ``scaled_dot_product_attention``.
- Decode attends to the latent directly (absorbed MLA); prefill expands it into per-head
  keys and values. Same arithmetic, different rounding.
- Interleaved RoPE keeps its pairs interleaved (``traditional=True``). transformers writes
  the rotated pairs out de-interleaved; queries and keys are permuted alike, so every dot
  product is the same.
- The softmax scaling is computed in float32 and rounded to the query's dtype once;
  transformers rounds ``log(position + 1)``, the scale and the bias to the model dtype
  (bfloat16) first. The indexer's ``weights_proj`` takes float32 inputs (transformers:
  the model dtype, then float32).
- The routed experts' weighted sum is accumulated in float32 and rounded once (transformers
  rounds each expert's weighted output and accumulates in the model dtype).
- The logit softcapping is computed in float32 (transformers: in the model dtype); the
  logits are float32.
- The indexer scores keys in blocks of 4096 with a running top-k (mlx-lm PR #2018), so it
  never holds [L, heads, all keys] at once. Ties may be chosen differently.
- KV sharing is keyed by the source layer. transformers keys it by "rope"/"nope" and keeps
  the last producer of each kind, which is the same for every config it accepts with one
  producer per kind (the released one has one, layer 35). A consumer must have the same
  RoPE kind as its source here.
- Weight names follow the MLX conversions on the Hub (``model.rope.alpha``,
  ``self_attn.softmax_scaling``, ``self_attn.embed_q`` / ``unembed_out``,
  ``mlp.switch_mlp``). ``sanitize`` also maps the official checkpoint's Mistral-native
  names to them, drops the vision tower, the projector and the DSpark draft head
  (``mtp_dspark.*``), and keeps its FP8 weights (e4m3, power-of-two scales over 128x128
  blocks) as mxfp8, exactly (mlx-lm PR #2018). That conversion is implemented and
  unit-tested, but exo can't load the official checkpoint
  (``mistralai/Mistral-Large-4-1T-A52B``) through it yet: the repo ships only
  ``consolidated-*.safetensors``, mlx-lm's ``load_model`` reads only
  ``model*.safetensors``, so it finds no weights and loading fails with
  ``MissingWeightsError``. It becomes reachable when the loader learns
  ``consolidated-*`` (not decided yet). The mlx-community conversions load today.
- Pipeline stages pass on, besides the hidden state, the new latent rows of the KV source
  layers whose consumers run on a later stage, and the indexer's top-k when the next stage
  starts on a "shared" layer (``PipelineStage``). The first stage runs the first layers.
- Not implemented: vision, the DSpark draft head, FP8 activations / KV cache (the
  reference's serving stack quantizes them; this computes them in the model dtype).
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_unflatten
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import BatchKVCache, CacheList, KVCache
from mlx_lm.models.mla import MultiLinear
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwitchLinear

__all__ = [
    "MLP",
    "Attention",
    "DecoderLayer",
    "Indexer",
    "LeRoPE",
    "MistralLarge4TextModel",
    "MoE",
    "Model",
    "ModelArgs",
    "PipelineStage",
    "SoftmaxScaling",
    "TextArgs",
]

# transformers' MistralLarge4TextConfig.__post_init__ default
_DEFAULT_ROPE_PARAMETERS: dict[str, Any] = {
    "rope_type": "yarn",
    "rope_theta": 10000.0,
    "factor": 2048.0,
    "original_max_position_embeddings": 512,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "attention_factor": 1.0,
}
# The indexer's LayerNorms (transformers: nn.LayerNorm(..., eps=1e-6))
_INDEXER_NORM_EPS = 1e-6
# Keys the indexer scores at a time (mlx-lm PR #2018)
_INDEXER_KEY_BLOCK = 4096


@dataclass
class TextArgs(BaseModelArgs):
    vocab_size: int = 204800
    hidden_size: int = 6144
    intermediate_size: int = 24576
    moe_intermediate_size: int = 6144
    num_hidden_layers: int = 72
    num_attention_heads: int = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 128
    routed_scaling_factor: float = 1.0
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 64
    v_head_dim: int = 128
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 4
    rms_norm_eps: float = 1e-5
    rope_parameters: dict[str, Any] | None = None
    index_topk: int = 2048
    index_head_dim: int = 128
    index_n_heads: int = 32
    first_k_dense_replace: int = 1
    mlp_layer_types: list[str] | None = None
    indexer_types: list[str] | None = None
    no_rope_layers: list[int] | None = None
    no_rope_layer_interval: int = 4
    kv_source_layers: list[int] | None = None
    final_logit_softcapping: float | None = 30.0
    attention_bias: bool = False
    hidden_act: str = "silu"

    def __post_init__(self) -> None:
        n = self.num_hidden_layers
        # As transformers: the default applies only when the config has none at all
        if self.rope_parameters is None:
            self.rope_parameters = dict(_DEFAULT_ROPE_PARAMETERS)
        if self.no_rope_layers is None:
            interval = self.no_rope_layer_interval
            self.no_rope_layers = [int((i + 1) % interval != 0) for i in range(n)]
        if self.kv_source_layers is None:
            self.kv_source_layers = list(range(n))
        if self.indexer_types is None:
            # transformers' default (index_topk_freq 1): every layer runs its indexer
            self.indexer_types = ["full"] * n
        if self.mlp_layer_types is None:
            dense = min(self.first_k_dense_replace, n)
            self.mlp_layer_types = ["dense"] * dense + ["sparse"] * (n - dense)
        for name in (
            "no_rope_layers",
            "kv_source_layers",
            "indexer_types",
            "mlp_layer_types",
        ):
            values = cast(list[object], getattr(self, name))
            if len(values) < n:
                raise ValueError(f"{name} has {len(values)} entries for {n} layers")
        if self.attention_bias:
            raise NotImplementedError("Mistral Large 4 with attention biases")
        if self.hidden_act != "silu":
            raise NotImplementedError(f"Mistral Large 4 with {self.hidden_act}")
        if self.indexer_types[0] != "full":
            raise ValueError("The first layer must run its own indexer")
        for i, source in enumerate(self.kv_source_layers[:n]):
            if source > i or self.kv_source_layers[source] != source:
                raise ValueError(
                    f"Layer {i} must share KV with an earlier layer that owns its "
                    f"cache, got {source}"
                )
            if source != i:
                if self.no_rope_layers[i] != self.no_rope_layers[source]:
                    raise NotImplementedError(
                        f"Layer {i} shares the KV of layer {source}, which is of the "
                        "other RoPE kind"
                    )
                if self.indexer_types[i] != "full":
                    # transformers' "reuse" mode: such a layer would hold no cache of its
                    # own, which exo's cache handling needs. No checkpoint has one.
                    raise NotImplementedError(
                        f"Layer {i} shares both its KV and its indexer's top-k"
                    )

    def uses_rope(self, layer: int) -> bool:
        assert self.no_rope_layers is not None
        return bool(self.no_rope_layers[layer])

    def kv_source(self, layer: int) -> int:
        assert self.kv_source_layers is not None
        return self.kv_source_layers[layer]

    def has_indexer(self, layer: int) -> bool:
        assert self.indexer_types is not None
        return self.indexer_types[layer] == "full"

    def is_sparse(self, layer: int) -> bool:
        assert self.mlp_layer_types is not None
        return self.mlp_layer_types[layer] == "sparse"

    def latent_width(self, layer: int) -> int:
        """Width of a KV source layer's cache row: the latent and its RoPE key."""
        return self.kv_lora_rank + (
            self.qk_rope_head_dim if self.uses_rope(layer) else 0
        )


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict[str, Any] = field(default_factory=dict[str, Any])
    quantization_config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.text = cast(TextArgs, TextArgs.from_dict(self.text_config))


def yarn_inverse_frequencies(dims: int, parameters: dict[str, Any]) -> mx.array:
    """transformers' ``_compute_yarn_parameters`` (truncate=True), in float32."""
    if parameters.get("rope_type") != "yarn":
        raise NotImplementedError(
            f"Mistral Large 4 with rope_type {parameters.get('rope_type')!r}"
        )
    attention_factor = parameters.get("attention_factor")
    if attention_factor is None or float(attention_factor) != 1.0:
        # Neither the released config nor transformers' default has another
        raise NotImplementedError("Mistral Large 4's YaRN without attention_factor 1")
    if parameters.get("mscale_all_dim"):
        raise NotImplementedError("Mistral Large 4's YaRN with mscale_all_dim")
    base = float(parameters["rope_theta"])
    factor = float(parameters["factor"])
    original = int(parameters["original_max_position_embeddings"])
    beta_fast = float(parameters.get("beta_fast") or 32)
    beta_slow = float(parameters.get("beta_slow") or 1)
    truncate = bool(parameters.get("truncate", True))

    def correction_dim(rotations: float) -> float:
        return (dims * math.log(original / (rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dims - 1)
    if low == high:
        high += 0.001
    ramp = mx.clip(
        (mx.arange(dims // 2, dtype=mx.float32) - low) / (high - low), 0.0, 1.0
    )
    position_frequencies = base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
    extrapolation = 1.0 / position_frequencies
    interpolation = 1.0 / (factor * position_frequencies)
    extrapolation_factor = 1.0 - ramp
    return (
        interpolation * (1.0 - extrapolation_factor)
        + extrapolation * extrapolation_factor
    )


class LeRoPE(nn.Module):
    """Interleaved YaRN RoPE whose inverse frequencies are scaled by a learned
    ``exp(alpha)`` (``MistralLarge4TextRotaryEmbedding``)."""

    def __init__(self, dims: int, parameters: dict[str, Any]) -> None:
        super().__init__()
        self.dims = dims
        # Underscored: a constant, not a parameter
        self._inverse_frequencies = yarn_inverse_frequencies(dims, parameters)
        self.alpha = mx.zeros((dims // 2,))

    def periods(self) -> mx.array:
        """The wavelengths mx.fast.rope takes as `freqs`, in float32."""
        scaled = self._inverse_frequencies * mx.exp(self.alpha.astype(mx.float32))
        return 1.0 / scaled


class Rope:
    """The model's RoPE at this call's positions: rotates the first `dims` of the last
    axis of a [batch, heads, length, dims...] array, interleaved."""

    def __init__(self, dims: int, periods: mx.array, offset: int | mx.array) -> None:
        self.dims = dims
        self.periods = periods
        self.offset = offset

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rope(
            x,
            self.dims,
            traditional=True,
            base=None,
            scale=1.0,
            offset=self.offset,
            freqs=self.periods,
        )


def log_positions(offset: int | mx.array, length: int) -> mx.array:
    """log(position + 1) of this call's tokens, float32: [length], or [batch, length] for a
    batch whose rows are at different positions (left padding has negative positions,
    read as 0)."""
    start: int | mx.array = offset
    if isinstance(offset, mx.array) and offset.ndim > 0:
        start = offset[:, None]
    positions = mx.maximum(mx.arange(length) + start, 0)
    return mx.log(positions.astype(mx.float32) + 1)


class SoftmaxScaling(nn.Module):
    """``MistralLarge4TextSoftmaxScaling``: each query head times
    ``scale[h] * log(position + 1) + bias[h]``."""

    def __init__(self, num_heads: int) -> None:
        super().__init__()
        self.scale = mx.zeros((num_heads,))
        self.bias = mx.ones((num_heads,))

    def __call__(self, q: mx.array, log_pos: mx.array) -> mx.array:
        # q: [B, H, L, D]; log_pos: [L] or [B, L]
        factor = self.scale[:, None] * log_pos[..., None, :] + self.bias[:, None]
        return q * factor[..., None].astype(q.dtype)


def keys_after(cache: KVCache | BatchKVCache | None, length: int) -> int:
    """How many keys a layer's cache holds once this call's `length` tokens are in it,
    padding included: what decides whether the indexer selects."""
    if cache is None:
        return length
    if isinstance(cache, BatchKVCache):
        return cache._idx + length
    return cache.offset + length


class Indexer(nn.Module):
    """``MistralLarge4TextIndexer``: picks each query's top ``index_topk`` keys."""

    def __init__(self, args: TextArgs, use_rope: bool) -> None:
        super().__init__()
        hidden = args.hidden_size
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.index_topk = args.index_topk
        self.use_rope = use_rope
        self.q_input_norm = nn.LayerNorm(hidden, eps=_INDEXER_NORM_EPS)
        self.wq_b = nn.Linear(hidden, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(hidden, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=_INDEXER_NORM_EPS)
        self.weights_proj = nn.Linear(hidden, self.n_heads, bias=False)
        self.softmax_scaling = SoftmaxScaling(self.n_heads)

    # Returns None below index_topk keys, where nn.Module's is typed to return an array
    def __call__(  # type: ignore[override]
        self,
        x: mx.array,
        mask: mx.array | None,
        rope: Rope,
        log_pos: mx.array,
        cache: KVCache | BatchKVCache | None,
    ) -> mx.array | None:
        """The chosen key indices, [B, 1, L, index_topk], or None when there are no more
        keys than that (every key is chosen)."""
        batch, length, _ = x.shape
        q = self.wq_b(self.q_input_norm(x))
        q = q.reshape(batch, length, self.n_heads, self.head_dim).swapaxes(1, 2)
        q = self.softmax_scaling(q, log_pos)
        k = self.k_norm(self.wk(x)).reshape(batch, 1, length, self.head_dim)
        if self.use_rope:
            # The rotary dims come first in the indexer's heads
            q = rope(q)
            k = rope(k)
        if cache is not None:
            # The indexer keeps keys only
            k, _ = cache.update_and_fetch(k, mx.zeros((batch, 1, length, 0), k.dtype))
        n_keys = k.shape[2]
        if n_keys <= self.index_topk:
            return None

        # relu(q.k * c) = c * relu(q.k) for c > 0: both scales are folded into the weights
        weights = self.weights_proj(x.astype(mx.float32)) * (
            self.n_heads**-0.5 * self.head_dim**-0.5
        )
        weights = weights[:, :, None, :]  # [B, L, 1, H]
        queries = q.swapaxes(1, 2).astype(mx.float32)  # [B, L, H, D]
        keys = k.astype(mx.float32)  # [B, 1, N, D]

        best_scores: mx.array | None = None
        best_indices: mx.array | None = None
        for start in range(0, n_keys, _INDEXER_KEY_BLOCK):
            end = min(n_keys, start + _INDEXER_KEY_BLOCK)
            scores = queries @ keys[:, :, start:end].swapaxes(-1, -2)  # [B, L, H, n]
            scores = (weights @ mx.maximum(scores, 0)).swapaxes(1, 2)  # [B, 1, L, n]
            if mask is not None:
                scores = mx.where(mask[..., start:end], scores, -mx.inf)
            indices = mx.broadcast_to(mx.arange(start, end), scores.shape)
            if best_scores is not None and best_indices is not None:
                scores = mx.concatenate([best_scores, scores], axis=-1)
                indices = mx.concatenate([best_indices, indices], axis=-1)
            if scores.shape[-1] > self.index_topk:
                kept = mx.argpartition(scores, kth=-self.index_topk, axis=-1)
                kept = kept[..., -self.index_topk :]
                scores = mx.take_along_axis(scores, kept, axis=-1)
                indices = mx.take_along_axis(indices, kept, axis=-1)
            best_scores, best_indices = scores, indices
        assert best_indices is not None
        return mx.stop_gradient(best_indices)


# A KV source layer's latent cache as its consumers read it: (latent, RoPE keys), each
# [B, 1, keys, width]
SharedKV = dict[int, tuple[mx.array, mx.array]]


class Attention(nn.Module):
    """``MistralLarge4TextAttention``: absorbed MLA with DSA top-k selection, NoPE layers
    and KV sharing. Its cache is a CacheList of the latent KVCache (layers that own their
    KV) and the indexer's KVCache (layers that run one)."""

    def __init__(self, args: TextArgs, layer: int) -> None:
        super().__init__()
        self.layer = layer
        self.num_heads = args.num_attention_heads
        self.use_rope = args.uses_rope(layer)
        self.kv_source = args.kv_source(layer)
        self.owns_kv = self.kv_source == layer
        self.kv_lora_rank = args.kv_lora_rank
        q_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        # NoPE layers read the rotary dims as more nope dims
        self.rope_dim = args.qk_rope_head_dim if self.use_rope else 0
        self.nope_dim = q_head_dim - self.rope_dim
        self.q_head_dim = q_head_dim
        self.scale = q_head_dim**-0.5

        hidden = args.hidden_size
        self.q_proj = nn.Linear(hidden, self.num_heads * q_head_dim, bias=False)
        if self.owns_kv:
            self.kv_a_proj_with_mqa = nn.Linear(
                hidden, self.kv_lora_rank + self.rope_dim, bias=False
            )
            self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=args.rms_norm_eps)
        # kv_b_proj, absorbed: queries into the latent space, and the latent into values
        self.embed_q = MultiLinear(self.nope_dim, self.kv_lora_rank, self.num_heads)
        self.unembed_out = MultiLinear(
            self.kv_lora_rank, args.v_head_dim, self.num_heads
        )
        self.o_proj = nn.Linear(self.num_heads * args.v_head_dim, hidden, bias=False)
        self.softmax_scaling = SoftmaxScaling(self.num_heads)
        self.indexer = Indexer(args, self.use_rope) if args.has_indexer(layer) else None

    @property
    def own_cache_count(self) -> int:
        """The caches of the layer's own CacheList: the latent's, the indexer's."""
        return int(self.owns_kv) + int(self.indexer is not None)

    # Returns the top-k with the output, where nn.Module's is typed to return an array
    def __call__(  # type: ignore[override]
        self,
        x: mx.array,
        mask: mx.array | None,
        rope: Rope,
        log_pos: mx.array,
        cache: CacheList | None,
        shared_kv: SharedKV,
        prev_topk: mx.array | None,
    ) -> tuple[mx.array, mx.array | None]:
        batch, length, _ = x.shape
        latent_cache: KVCache | BatchKVCache | None = None
        index_cache: KVCache | BatchKVCache | None = None
        if cache is not None:
            if self.owns_kv:
                latent_cache = cache[0]
            if self.indexer is not None:
                index_cache = cache[1 if self.owns_kv else 0]

        q = self.q_proj(x).reshape(batch, length, -1, self.q_head_dim)
        q = self.softmax_scaling(q.transpose(0, 2, 1, 3), log_pos)
        q_nope, q_pe = mx.split(q, [self.nope_dim], axis=-1)
        if self.use_rope:
            q_pe = rope(q_pe)

        if self.owns_kv:
            kv = self.kv_a_proj_with_mqa(x)
            kv_latent, k_pe = mx.split(kv, [self.kv_lora_rank], axis=-1)
            kv_latent = mx.expand_dims(self.kv_a_layernorm(kv_latent), axis=1)
            k_pe = k_pe.reshape(batch, length, 1, self.rope_dim).transpose(0, 2, 1, 3)
            if self.use_rope:
                k_pe = rope(k_pe)
            if latent_cache is not None:
                kv_latent, k_pe = latent_cache.update_and_fetch(kv_latent, k_pe)
            shared_kv[self.layer] = (kv_latent, k_pe)
        else:
            # The source's keys were rotated there
            kv_latent, k_pe = shared_kv[self.kv_source]

        if self.indexer is not None:
            topk = self.indexer(x, mask, rope, log_pos, index_cache)
        else:
            topk = prev_topk

        if topk is not None:
            if length == 1:
                index = topk[:, :, 0, :, None]

                def gather(a: mx.array) -> mx.array:
                    shape = (*index.shape[:-1], a.shape[-1])
                    return mx.take_along_axis(a, mx.broadcast_to(index, shape), axis=2)

                kv_latent = gather(kv_latent)
                if self.rope_dim:
                    k_pe = gather(k_pe)
                if mask is not None:
                    mask = mx.take_along_axis(mask, topk, axis=-1)
            else:
                shape = (*topk.shape[:-1], kv_latent.shape[2])
                chosen = mx.put_along_axis(
                    mx.zeros(shape, dtype=mx.bool_), topk, mx.array(True), axis=-1
                )
                mask = chosen if mask is None else chosen & mask

        if length == 1:
            # Decode attends to the latent directly
            attention_mask = mask
            if self.rope_dim:
                pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
                if mask is not None:
                    lowest = mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype)
                    pe_scores = mx.where(mask, pe_scores, lowest)
                attention_mask = pe_scores
            output = scaled_dot_product_attention(
                self.embed_q(q_nope),
                kv_latent,
                kv_latent,
                cache=None,
                scale=self.scale,
                mask=attention_mask,
            )
            output = self.unembed_out(output)
        else:
            keys = self.embed_q(kv_latent, transpose=False)
            values = self.unembed_out(kv_latent)
            queries = q_nope
            if self.rope_dim:
                k_pe = mx.broadcast_to(k_pe, (*keys.shape[:-1], self.rope_dim))
                queries = mx.concatenate([q_nope, q_pe], axis=-1)
                keys = mx.concatenate([keys, k_pe], axis=-1)
            output = scaled_dot_product_attention(
                queries, keys, values, cache=None, scale=self.scale, mask=mask
            )

        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        if cache is not None and cache.caches:
            # Evaluate the cache arrays this step may not read (an indexer's keys below its
            # top-k, a replica's rows), or a long generation chains their updates without end
            state = [a for c in cache.caches for a in cast(Sequence[object], c.state)]
            output = mx.depends(output, [a for a in state if isinstance(a, mx.array)])
        return self.o_proj(output), topk


class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


def route(
    logits: mx.array,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
) -> tuple[mx.array, mx.array]:
    """``MistralLarge4TextTopkRouter``: the chosen experts and their weights, float32."""
    scores = mx.softmax(logits.astype(mx.float32), axis=-1)
    choice = scores
    if n_group > 1:
        grouped = mx.unflatten(scores, -1, (n_group, -1))
        group_scores = mx.topk(grouped, 2, axis=-1).sum(axis=-1, keepdims=True)
        dropped = n_group - topk_group
        if dropped > 0:
            worst = mx.argpartition(group_scores, kth=dropped - 1, axis=-2)
            grouped = mx.put_along_axis(
                grouped, worst[..., :dropped, :], mx.array(0.0), axis=-2
            )
        choice = mx.flatten(grouped, -2, -1)
    indices = mx.stop_gradient(
        mx.argpartition(-choice, kth=top_k - 1, axis=-1)[..., :top_k]
    )
    weights = mx.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return indices, weights * routed_scaling_factor


class MoE(nn.Module):
    """``MistralLarge4TextMoE``: routed experts plus one shared expert."""

    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.n_group = args.n_group
        self.topk_group = args.topk_group
        self.routed_scaling_factor = args.routed_scaling_factor
        self.switch_mlp = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts
        )
        self.gate = nn.Linear(args.hidden_size, args.n_routed_experts, bias=False)
        self.shared_experts = MLP(
            args.hidden_size, args.moe_intermediate_size * args.n_shared_experts
        )

    def __call__(self, x: mx.array) -> mx.array:
        # The router in float32, as the reference keeps it
        indices, weights = route(
            self.gate(x.astype(mx.float32)),
            self.top_k,
            self.n_group,
            self.topk_group,
            self.routed_scaling_factor,
        )
        y = self.switch_mlp(x, indices)
        y = (y * weights[..., None]).sum(axis=-2).astype(y.dtype)
        return y + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer: int) -> None:
        super().__init__()
        self.self_attn = Attention(args, layer)
        self.mlp: MoE | MLP = (
            MoE(args)
            if args.is_sparse(layer)
            else MLP(args.hidden_size, args.intermediate_size)
        )
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )

    # Returns the top-k with the output, where nn.Module's is typed to return an array
    def __call__(  # type: ignore[override]
        self,
        x: mx.array,
        mask: mx.array | None,
        rope: Rope,
        log_pos: mx.array,
        cache: CacheList | None,
        shared_kv: SharedKV,
        prev_topk: mx.array | None,
    ) -> tuple[mx.array, mx.array | None]:
        r, topk = self.self_attn(
            self.input_layernorm(x), mask, rope, log_pos, cache, shared_kv, prev_topk
        )
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h)), topk


def _crossing(args: TextArgs, boundary: int) -> tuple[int, ...]:
    """KV source layers before `boundary` with a consumer at or after it."""
    assert args.kv_source_layers is not None
    sources = args.kv_source_layers[: args.num_hidden_layers]
    return tuple(
        sorted({s for c, s in enumerate(sources) if s < boundary <= c and s != c})
    )


@dataclass
class PipelineStage:
    """Where a rank sits in a pipeline: its layers [start, end), its neighbours, and what
    crosses its boundaries besides the hidden state."""

    group: mx.distributed.Group
    start: int
    end: int
    previous_rank: int | None  # runs the layers before `start`
    next_rank: int | None  # runs the layers from `end`
    last_rank: int  # runs the final layer
    # KV source layers before `start` whose new rows the previous stage sends
    received: tuple[int, ...] = ()
    # Of those, the ones a layer of this stage reads: kept whole in replica caches at the
    # end of the first layer's CacheList
    replicated: tuple[int, ...] = ()
    # KV source layers before `end` whose new rows go to the next stage
    sent: tuple[int, ...] = ()
    # The stage starts on a layer that reuses the previous layer's top-k
    receives_topk: bool = False
    # The next stage does
    sends_topk: bool = False

    @classmethod
    def plan(
        cls,
        args: TextArgs,
        group: mx.distributed.Group,
        start: int,
        end: int,
        rank: int,
        size: int,
    ) -> "PipelineStage":
        assert args.kv_source_layers is not None and args.indexer_types is not None
        n = args.num_hidden_layers
        sources = args.kv_source_layers[:n]
        received = _crossing(args, start) if rank > 0 else ()
        return cls(
            group=group,
            start=start,
            end=end,
            previous_rank=rank - 1 if rank > 0 else None,
            next_rank=rank + 1 if rank < size - 1 else None,
            last_rank=size - 1,
            received=received,
            replicated=tuple(
                s for s in received if any(sources[c] == s for c in range(start, end))
            ),
            sent=_crossing(args, end) if rank < size - 1 else (),
            receives_topk=rank > 0 and args.indexer_types[start] != "full",
            sends_topk=rank < size - 1 and args.indexer_types[end] != "full",
        )


class MistralLarge4TextModel(nn.Module):
    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        assert args.rope_parameters is not None
        self.rope = LeRoPE(args.qk_rope_head_dim, args.rope_parameters)
        self.stage: PipelineStage | None = None

    def set_pipeline_stage(self, stage: PipelineStage) -> None:
        """Keep layers [stage.start, stage.end) only; each keeps its own index."""
        self.stage = stage
        self.layers = self.layers[stage.start : stage.end]

    def _receive(
        self,
        stage: PipelineStage,
        h: mx.array,
        first_cache: CacheList | None,
        shared_kv: SharedKV,
        received_rows: dict[int, mx.array],
    ) -> tuple[mx.array, mx.array | None]:
        """The hidden state, and the top-k when this stage needs it; the received sources'
        rows go into `received_rows` and, for those a layer here reads, through their
        replica caches into `shared_kv`."""
        assert stage.previous_rank is not None
        batch, length, hidden = h.shape
        widths = [self.args.latent_width(s) for s in stage.received]
        packed = mx.distributed.recv_like(
            mx.zeros((batch, length, hidden + sum(widths)), h.dtype),
            stage.previous_rank,
            group=stage.group,
        )
        # Evaluate the receive on its own: a rank waiting for the previous stage must not
        # wait inside a GPU command buffer.
        mx.eval(packed)
        h = packed[..., :hidden]
        cut = hidden
        replicas: Sequence[KVCache | BatchKVCache] = ()
        if first_cache is not None and stage.replicated:
            replicas = first_cache.caches[-len(stage.replicated) :]
        for source, width in zip(stage.received, widths, strict=True):
            rows = packed[..., cut : cut + width]
            cut += width
            received_rows[source] = rows
            if source not in stage.replicated:
                continue
            latent, pe = mx.split(rows[:, None], [self.args.kv_lora_rank], axis=-1)
            if replicas:
                replica = replicas[stage.replicated.index(source)]
                latent, pe = replica.update_and_fetch(latent, pe)
            shared_kv[source] = (latent, pe)

        topk: mx.array | None = None
        first: KVCache | BatchKVCache | None = (
            None if first_cache is None else first_cache[0]
        )
        if stage.receives_topk and keys_after(first, length) > self.args.index_topk:
            topk = mx.distributed.recv_like(
                mx.zeros((batch, 1, length, self.args.index_topk), mx.int32),
                stage.previous_rank,
                group=stage.group,
            )
            mx.eval(topk)
        return h, topk

    def _send(
        self,
        stage: PipelineStage,
        h: mx.array,
        dtype: mx.Dtype,
        shared_kv: SharedKV,
        received_rows: dict[int, mx.array],
        topk: mx.array | None,
        keys: int,
    ) -> None:
        """Send the hidden state, the new rows of the KV sources later stages read, and the
        top-k when the next stage starts on a layer that reuses it."""
        assert stage.next_rank is not None
        length = h.shape[1]
        parts = [h]
        for source in stage.sent:
            if source in received_rows:
                parts.append(received_rows[source])
            else:
                latent, pe = shared_kv[source]
                # The new rows are the last `length` of the whole latent
                parts.append(mx.concatenate([latent, pe], axis=-1)[:, 0, -length:])
        packed = mx.concatenate([p.astype(dtype) for p in parts], axis=-1)
        mx.eval(packed)
        mx.eval(mx.distributed.send(packed, stage.next_rank, group=stage.group))
        if stage.sends_topk and keys > self.args.index_topk:
            if topk is None:
                raise RuntimeError(
                    "The next pipeline stage needs a top-k it has none of"
                )
            selection = topk.astype(mx.int32)
            mx.eval(selection)
            mx.eval(mx.distributed.send(selection, stage.next_rank, group=stage.group))

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[CacheList | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )
        dtype = h.dtype
        batch, length, _ = h.shape
        layers = self.layers
        caches: Sequence[CacheList | None] = (
            cache if cache is not None else [None] * len(layers)
        )
        # Every cache of every layer holds the same positions
        first_cache = caches[0]
        first: KVCache | BatchKVCache | None = (
            None if first_cache is None else first_cache[0]
        )
        offset: int | mx.array = 0 if first is None else first.offset
        keys = keys_after(first, length)
        mask = cast(mx.array | None, create_attention_mask(h, first, return_array=True))
        rope = Rope(self.rope.dims, self.rope.periods(), offset)
        log_pos = log_positions(offset, length)

        shared_kv: SharedKV = {}
        received_rows: dict[int, mx.array] = {}
        topk: mx.array | None = None
        stage = self.stage
        if stage is not None and stage.previous_rank is not None:
            h, topk = self._receive(stage, h, first_cache, shared_kv, received_rows)

        for layer, layer_cache in zip(layers, caches, strict=True):
            h, topk = layer(h, mask, rope, log_pos, layer_cache, shared_kv, topk)

        if stage is not None and stage.next_rank is not None:
            self._send(stage, h, dtype, shared_kv, received_rows, topk, keys)
        if stage is not None and stage.group.size() > 1:
            # Every rank needs the last stage's output. Waited for on the CPU, so that no
            # GPU command buffer waits for the slowest rank.
            gathered = mx.distributed.all_gather(h.astype(dtype), group=stage.group)
            mx.eval(gathered)
            h = gathered[stage.last_rank * batch : (stage.last_rank + 1) * batch]
        return self.norm(h)


_RENAMES = (
    (r"^tok_embeddings\.", "model.embed_tokens."),
    (r"^norm\.", "model.norm."),
    (r"^output\.", "lm_head."),
    (r"^lerope\.alpha$", "model.rope.alpha"),
    (r"^layers\.", "model.layers."),
    (r"\.attention_norm\.", ".input_layernorm."),
    (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.ssmax_scaling\.s$", ".softmax_scaling.scale"),
    (r"\.ssmax_scaling\.b$", ".softmax_scaling.bias"),
    (r"\.attention\.indexer\.", ".self_attn.indexer."),
    (r"\.attention\.softmax_scaling\.", ".self_attn.softmax_scaling."),
    (r"\.attention\.wq\.", ".self_attn.q_proj."),
    (r"\.attention\.wkv_a_with_mqa\.", ".self_attn.kv_a_proj_with_mqa."),
    (r"\.attention\.kv_a_norm\.", ".self_attn.kv_a_layernorm."),
    (r"\.attention\.wkv_b\.", ".self_attn.kv_b_proj."),
    (r"\.attention\.wo\.", ".self_attn.o_proj."),
    (r"\.feed_forward\.", ".mlp."),
    (r"\.shared_experts\.", ".mlp.shared_experts."),
    (r"\.experts\.", ".mlp.experts."),
    (r"\.gate\.weight$", ".mlp.gate.weight"),
    (r"\.w1\.", ".gate_proj."),
    (r"\.w2\.", ".down_proj."),
    (r"\.w3\.", ".up_proj."),
    (r"\.qscale_weight$", ".weight_scale_inv"),
)
# The vision tower, its projector and the DSpark draft head
_DROPPED_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mtp_dspark.",
)
_NATIVE_LAYER = re.compile(r"^layers\.(\d+)\.")
# The checkpoint's FP8 blocks (quantization_config.weight_block_size)
_FP8_BLOCK = 128
# mxfp8: one power-of-two scale per 32 values of a row
_MXFP8_GROUP = 32


def fp8_as_mxfp8(weight: mx.array, scale: mx.array) -> tuple[mx.array, mx.array]:
    """An e4m3 weight (bytes) and its power-of-two scales over 128x128 blocks as an mxfp8
    weight and its e8m0 scales: the same values. (mlx-lm PR #2018.)

    A zero scale (an all-zero block) has no exponent (log2 is -inf, and -inf as uint8 is
    undefined): it gets e8m0 0 (2**-127), which keeps the block's zero weights zero."""
    rows, columns = weight.shape
    if scale.shape != (-(-rows // _FP8_BLOCK), -(-columns // _FP8_BLOCK)) or (
        columns % _MXFP8_GROUP
    ):
        raise ValueError(
            f"FP8 blocks of {weight.shape} / {scale.shape} are not mxfp8 groups"
        )
    scale = scale.astype(mx.float32)
    exponent = mx.where(scale > 0, mx.log2(scale), -127.0)
    e8m0 = (exponent + 127).astype(mx.uint8)
    # The last block in each dimension can be smaller than the block size
    e8m0 = mx.repeat(e8m0, _FP8_BLOCK, axis=0)[:rows]
    e8m0 = mx.repeat(e8m0, _FP8_BLOCK // _MXFP8_GROUP, axis=1)[
        :, : columns // _MXFP8_GROUP
    ]
    return weight.view(mx.uint32), e8m0


class Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MistralLarge4TextModel(args.text)
        self.lm_head = nn.Linear(
            args.text.hidden_size, args.text.vocab_size, bias=False
        )

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[CacheList | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        logits = self.lm_head(self.model(inputs, cache, input_embeddings))
        cap = self.args.text.final_logit_softcapping
        if cap:
            logits = mx.tanh(logits.astype(mx.float32) / cap) * cap
        return logits

    def make_cache(self) -> list[CacheList]:
        caches: list[CacheList] = []
        for layer in self.layers:
            attention = layer.self_attn
            caches.append(
                CacheList(*(KVCache() for _ in range(attention.own_cache_count)))
            )
        stage = self.model.stage
        if stage is not None and stage.replicated and caches:
            # The first layer also keeps the latents of the KV sources an earlier stage
            # runs, for this stage's layers that read them
            caches[0] = CacheList(
                *caches[0].caches, *(KVCache() for _ in stage.replicated)
            )
        return caches

    def _projections(self) -> list[tuple[str, nn.Linear | SwitchLinear]]:
        """Every projection a checkpoint can ship quantized, by its weight path."""
        found: list[tuple[str, nn.Linear | SwitchLinear]] = [("lm_head", self.lm_head)]
        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}"
            attention = layer.self_attn
            found += [
                (f"{prefix}.self_attn.q_proj", attention.q_proj),
                (f"{prefix}.self_attn.o_proj", attention.o_proj),
            ]
            if attention.owns_kv:
                found.append(
                    (
                        f"{prefix}.self_attn.kv_a_proj_with_mqa",
                        attention.kv_a_proj_with_mqa,
                    )
                )
            if attention.indexer is not None:
                indexer = attention.indexer
                found += [
                    (f"{prefix}.self_attn.indexer.wq_b", indexer.wq_b),
                    (f"{prefix}.self_attn.indexer.wk", indexer.wk),
                    (f"{prefix}.self_attn.indexer.weights_proj", indexer.weights_proj),
                ]
            mlp = layer.mlp
            if isinstance(mlp, MoE):
                found.append((f"{prefix}.mlp.gate", mlp.gate))
                for name, block in (
                    ("shared_experts", mlp.shared_experts),
                    ("switch_mlp", mlp.switch_mlp),
                ):
                    found += [
                        (f"{prefix}.mlp.{name}.gate_proj", block.gate_proj),
                        (f"{prefix}.mlp.{name}.up_proj", block.up_proj),
                        (f"{prefix}.mlp.{name}.down_proj", block.down_proj),
                    ]
            else:
                found += [
                    (f"{prefix}.mlp.gate_proj", mlp.gate_proj),
                    (f"{prefix}.mlp.up_proj", mlp.up_proj),
                    (f"{prefix}.mlp.down_proj", mlp.down_proj),
                ]
        return found

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Map the official checkpoint's Mistral-native names to this model's (MLX
        conversions have them already; the official checkpoint's consolidated-* files
        don't reach here yet, see the module docstring), drop what the text model doesn't
        run, keep FP8 weights as mxfp8, stack the experts and absorb kv_b_proj."""
        text = self.args.text
        renamed: dict[str, mx.array] = {}
        for original, value in weights.items():
            name = original
            if not name.startswith(("model.", "lm_head.")):
                if name.startswith(_DROPPED_PREFIXES):
                    continue
                native_layer = _NATIVE_LAYER.match(name)
                if (
                    native_layer is not None
                    and int(native_layer.group(1)) >= text.num_hidden_layers
                ):
                    continue
                for pattern, replacement in _RENAMES:
                    name = re.sub(pattern, replacement, name)
            renamed[name] = value
        weights = renamed

        fp8 = (self.args.quantization_config or {}).get("quant_method") == "fp8"
        scale_names = [n for n in weights if n.endswith(".weight_scale_inv")]
        if scale_names and not fp8:
            raise ValueError("FP8 weights need quant_method fp8 in quantization_config")
        exact: list[mx.array] = []
        for scale_name in scale_names:
            weight_name = scale_name.removesuffix("_scale_inv")
            scale = weights.pop(scale_name)
            powers_of_two = cast(
                mx.array, mx.power(2.0, mx.round(mx.log2(scale))) == scale
            )
            exact.append(mx.all(powers_of_two))
            prefix = weight_name.removesuffix("weight")
            weights[weight_name], weights[f"{prefix}scales"] = fp8_as_mxfp8(
                weights[weight_name], scale
            )
        if exact and not mx.all(mx.stack(exact)).item():
            raise ValueError("FP8 block scales must be powers of two to run as mxfp8")

        for layer in range(text.num_hidden_layers):
            prefix = f"model.layers.{layer}"
            for projection in ("gate_proj", "down_proj", "up_proj"):
                for part in ("weight", "scales", "biases"):
                    names = [
                        f"{prefix}.mlp.experts.{e}.{projection}.{part}"
                        for e in range(text.n_routed_experts)
                    ]
                    if all(n in weights for n in names):
                        weights[f"{prefix}.mlp.switch_mlp.{projection}.{part}"] = (
                            mx.stack([weights.pop(n) for n in names])
                        )

            attention = f"{prefix}.self_attn"
            if f"{attention}.kv_b_proj.weight" in weights:
                if f"{attention}.kv_b_proj.scales" in weights:
                    raise NotImplementedError(
                        "A quantized kv_b_proj: absorb it before quantizing"
                    )
                nope = text.qk_nope_head_dim + (
                    0 if text.uses_rope(layer) else text.qk_rope_head_dim
                )
                w = weights.pop(f"{attention}.kv_b_proj.weight")
                w = w.reshape(text.num_attention_heads, nope + text.v_head_dim, -1)
                weights[f"{attention}.embed_q.weight"] = mx.contiguous(
                    w[:, :nope, :].swapaxes(-1, -2)
                )
                weights[f"{attention}.unembed_out.weight"] = mx.contiguous(
                    w[:, nope:, :]
                )

        if fp8:
            replaced: list[tuple[str, nn.Module]] = []
            for path, module in self._projections():
                if f"{path}.scales" not in weights:
                    continue
                if isinstance(module, SwitchLinear):
                    replaced.append(
                        (
                            path,
                            QuantizedSwitchLinear(
                                module.input_dims,
                                module.output_dims,
                                module.num_experts,
                                False,
                                _MXFP8_GROUP,
                                8,
                                "mxfp8",
                            ),
                        )
                    )
                else:
                    out_dims, in_dims = module.weight.shape
                    replaced.append(
                        (
                            path,
                            nn.QuantizedLinear(
                                in_dims,
                                out_dims,
                                bias=False,
                                group_size=_MXFP8_GROUP,
                                bits=8,
                                mode="mxfp8",
                            ),
                        )
                    )
            self.update_modules(
                cast(dict[str, Any], tree_unflatten(cast(list[Any], replaced)))
            )
        return weights
