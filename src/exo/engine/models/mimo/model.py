"""Xiaomi MiMo-V2.6-Flash (config model_type ``mimo_v2``, ``MiMoV2ForCausalLM``), text only,
for MLX. MiMo-V2-Flash (``mimo_v2_flash``) is the same text model and loads with it too.

Provenance
----------
- Ported from the remote code shipped with the checkpoint, ``modeling_mimo_v2.py`` and
  ``configuration_mimo_v2.py`` of XiaomiMiMo/MiMo-V2.6-Flash-RL at repo commit
  9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92
  (https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/modeling_mimo_v2.py).
  XiaomiMiMo/MiMo-V2.6-Flash-MOPD (commit a4e75e0c97f418be3bca40d6371c3a09638c0b94) ships
  the same file, byte for byte. Its text model computes as MiMo-V2-Flash's
  ``modeling_mimo_v2_flash.py`` (XiaomiMiMo/MiMo-V2-Flash at
  7bcd25152243a37043045e8196144c8b65e11494); V2.6 adds the ``fused_qkv`` checkpoint layout.
- Licence of the modeling file, from its header: Apache License 2.0. "Copyright 2026 Xiaomi
  Corporation. Copyright 2026 The HuggingFace Inc. team. Licensed under the Apache License,
  Version 2.0 (the "License"); you may not use this file except in compliance with the
  License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
  Unless required by applicable law or agreed to in writing, software distributed under the
  License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
  either express or implied." (The model repository itself is tagged MIT.)
- The MLX structure and the checkpoint conversion follow mlx-lm's ``mimo_v2_flash.py`` (at
  exo's pinned mlx-lm, 6b572ab1b531dd8fd2d13f6f36a89c2eccda18ea) and the unmerged mlx-lm PR
  #1219's ``mlx_lm/models/mimo_v2.py`` (kernelpool/mlx-lm, branch add-mimo-v2, commit
  e6552fdeae02cfeafcccec915d5a4f54dd13f082), which made the mlx-community conversion
  MiMo-V2.6-Flash-RL-mxfp4-q8. MIT licence, Copyright (c) 2024-2026 Apple Inc.
- The fused qkv_proj's layout is as SGLang loads it: ``python/sglang/srt/models/mimo_v2.py``
  (``load_mimo_v2_qkv_proj_weight``, ``_deinterleave_qkv_shards``) and
  ``python/sglang/srt/configs/model_config.py``
  (``get_mimo_v2_fused_qkv_expected_tp_size``) at sgl-project/sglang commit
  1fea1ec933b56b1e2fe91f930b309f893dd641b6, Apache-2.0.
- Ported on 2026-12-21. This file is a modified version: a re-implementation in MLX.

Local changes against the reference
-----------------------------------
- MLX building blocks in place of transformers' modules: ``nn.RMSNorm`` for
  ``MiMoV2RMSNorm`` (both normalise in float32 and round before applying the weight: MLX's
  Metal and CUDA kernels and its CPU fallback all cast to the input's type, then multiply),
  ``nn.RoPE`` (rotate-half) over the first ``int(head_dim * partial_rotary_factor)`` dims of
  each head (64 of 192) for the reference's split / rotate / concatenate, mlx-lm's
  ``scaled_dot_product_attention`` with ``sinks`` for ``eager_attention_forward``'s
  concatenated sink logit, ``KVCache`` / ``RotatingKVCache`` (the window's size) for the
  full / sliding-window layers, and ``SwitchGLU`` for the routed experts.
- q, k and v are three projections, as the MLX conversions name them (``q_proj``,
  ``k_proj``, ``v_proj``). ``sanitize`` splits the official checkpoint's ``qkv_proj``.
  It is not the reference's plain ``[q; k; v]``: the checkpoint stores it interleaved by
  ``num_key_value_heads`` (4) tensor-parallel shards, each shard ``[q_s; k_s; v_s]``, and
  each shard's fp8 128x128 block scales padded to whole blocks on their own (the
  full-attention layers' 13568 rows have 108 scale rows, not 106). This is SGLang's reading
  of it; the reference's split does not load it.
- The router's logits are computed in float32, as the reference's
  ``F.linear(hidden_states.float(), weight.float())``. (SGLang's ``moe_router_dtype:
  bfloat16`` multiplies the same bfloat16 values with a float32 output: the same products.)
  The routed experts' weighted sum is accumulated in float32 and rounded once, as the
  reference's ``index_add_`` into a float32 buffer.
- The official checkpoint's routed experts are mxfp4 (E2M1 in uint8 pairs, E8M0 scales per
  32), which is MLX's mxfp4 bit for bit: when config.json's ``quantization_config`` says
  ``store_dtype: mxfp4`` the experts are built as mxfp4 ``QuantizedSwitchLinear`` and the
  packed bytes loaded as they are. Every other fp8 weight (``weight_scale_inv``, 128x128
  blocks) is dequantized to bfloat16.
- The vision and audio towers, the speech embeddings and the multi-token-prediction layers
  (``model.mtp.*``) are dropped: the model is text only.
- The attention masks are built from the first layer of each kind among the layers this
  node runs, so a pipeline stage with no full-attention (or no sliding-window) layer needs
  no fixup.
- Group-limited routing (``topk_group < n_group``) and RoPE types other than ``default`` are
  not implemented: no MiMo checkpoint uses them (``n_group: 1``). Attention dropout and
  training-only paths are gone.
"""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import mlx.core as mx
from mlx import nn
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

__all__ = [
    "MLP",
    "Attention",
    "AttentionShape",
    "DecoderLayer",
    "MiMoV2Model",
    "MoE",
    "MoEGate",
    "Model",
    "ModelArgs",
]

# The fp8 block size of the official checkpoints' weight_scale_inv
_FP8_BLOCK = 128
# The mxfp4 group size of the official checkpoints' routed experts
_MXFP4_GROUP = 32
# What a text-only model does not run: the vision and audio towers, the speech embeddings,
# the multi-token-prediction layers
_DROPPED_PREFIXES = (
    "visual.",
    "audio_encoder.",
    "audio_tokenizer.",
    "speech_embeddings.",
    "model.mtp.",
)
_LAYER_INDEX = re.compile(r"^model\.layers\.(\d+)\.")
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")

LayerCache = KVCache | RotatingKVCache


@dataclass(frozen=True)
class AttentionShape:
    """One kind of layer's attention: full or sliding-window."""

    heads: int
    kv_heads: int
    head_dim: int
    v_head_dim: int
    rope_theta: float
    sinks: bool


@dataclass
class ModelArgs(BaseModelArgs):
    """config.json's text-model fields, with configuration_mimo_v2.py's defaults."""

    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    # Per layer: 1 for sliding-window attention, 0 for full
    hybrid_layer_pattern: list[int]
    # Per layer: 1 for a mixture of experts, 0 for the dense MLP
    moe_layer_freq: list[int]
    layernorm_epsilon: float = 1e-6
    head_dim: int | None = None
    v_head_dim: int | None = None
    swa_num_attention_heads: int | None = None
    swa_num_key_value_heads: int | None = None
    swa_head_dim: int | None = None
    swa_v_head_dim: int | None = None
    rope_theta: float = 10000.0
    swa_rope_theta: float | None = None
    # V2.6 writes the full-attention rope here as well as at the top level
    rope_parameters: dict[str, Any] | None = None
    partial_rotary_factor: float = 1.0
    sliding_window: int | None = None
    sliding_window_size: int | None = None
    add_full_attention_sink_bias: bool = False
    add_swa_attention_sink_bias: bool = False
    attention_value_scale: float | None = None
    attention_bias: bool = False
    hidden_act: str = "silu"
    n_routed_experts: int | None = None
    moe_intermediate_size: int | None = None
    num_experts_per_tok: int | None = None
    routed_scaling_factor: float | None = None
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    n_group: int | None = None
    topk_group: int | None = None
    norm_topk_prob: bool = True
    tie_word_embeddings: bool = False
    # "split" (V2-Flash; also None) or "fused_qkv" (V2.6): how the official checkpoint
    # stores q, k and v
    attention_projection_layout: str | None = "split"
    # The official checkpoints' (fp8, with mxfp4 experts in V2.6); MLX conversions' is
    # mlx-lm's own
    quantization_config: dict[str, Any] | None = None
    # mlx-lm's quantization of an MLX conversion, which some keep the official
    # quantization_config beside
    quantization: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        n = self.num_hidden_layers
        if len(self.hybrid_layer_pattern) != n or len(self.moe_layer_freq) != n:
            raise ValueError(
                "hybrid_layer_pattern and moe_layer_freq need one entry per layer"
            )
        if self.hidden_act != "silu":
            raise NotImplementedError(f"MiMo-V2 with hidden_act {self.hidden_act!r}")
        if self.attention_projection_layout not in (None, "split", "fused_qkv"):
            raise ValueError(
                f"attention_projection_layout {self.attention_projection_layout!r}"
            )
        rope = self.rope_parameters or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise NotImplementedError(f"MiMo-V2 with rope_type {rope_type!r}")
        factor = rope.get("partial_rotary_factor", self.partial_rotary_factor)
        if factor != self.partial_rotary_factor:
            # The reference sizes the rotary embedding from one and splits the heads by
            # the other: they cannot differ.
            raise ValueError(
                f"partial_rotary_factor {self.partial_rotary_factor} and "
                f"rope_parameters' {factor} differ"
            )
        if any(self.moe_layer_freq):
            if self.scoring_func != "sigmoid" or self.topk_method != "noaux_tc":
                raise NotImplementedError(
                    f"MiMo-V2 routing {self.scoring_func!r} / {self.topk_method!r}"
                )
            n_group = self.n_group or 1
            if (self.topk_group or n_group) < n_group:
                raise NotImplementedError("MiMo-V2 with group-limited routing")

    def attention_shape(self, sliding_window: bool) -> AttentionShape:
        """configuration_mimo_v2.py's defaults: the sliding-window layers default to the
        full ones' heads and head size, and their value head size to their own head size."""
        head_dim = self.head_dim or self.hidden_size // self.num_attention_heads
        if not sliding_window:
            rope = self.rope_parameters or {}
            return AttentionShape(
                heads=self.num_attention_heads,
                kv_heads=self.num_key_value_heads,
                head_dim=head_dim,
                v_head_dim=self.v_head_dim or head_dim,
                rope_theta=float(rope.get("rope_theta", self.rope_theta)),
                sinks=self.add_full_attention_sink_bias,
            )
        swa_head_dim = self.swa_head_dim or head_dim
        return AttentionShape(
            heads=self.swa_num_attention_heads or self.num_attention_heads,
            kv_heads=self.swa_num_key_value_heads or self.num_key_value_heads,
            head_dim=swa_head_dim,
            v_head_dim=self.swa_v_head_dim or swa_head_dim,
            rope_theta=float(
                self.swa_rope_theta
                if self.swa_rope_theta is not None
                else self.rope_theta
            ),
            sinks=self.add_swa_attention_sink_bias,
        )

    @property
    def window(self) -> int:
        window = self.sliding_window or self.sliding_window_size
        if window is None:
            raise ValueError("MiMo-V2 with sliding-window layers needs sliding_window")
        return window

    @property
    def experts_are_mxfp4(self) -> bool:
        """Whether the checkpoint is an official one whose routed experts are mxfp4.

        An MLX conversion that kept the official quantization_config has experts in
        mlx-lm's own quantization (or none), so its store_dtype says nothing of them."""
        if self.quantization is not None:
            return False
        config = self.quantization_config or {}
        return config.get("store_dtype") == "mxfp4"


class Attention(nn.Module):
    """``MiMoV2Attention``: grouped-query attention whose values are narrower than its
    queries and keys, scaled by ``attention_value_scale``, with a rotary embedding over a
    part of each head and, on some layers, a learned sink logit per head."""

    def __init__(self, args: ModelArgs, sliding_window: bool) -> None:
        super().__init__()
        shape = args.attention_shape(sliding_window)
        self.n_heads = shape.heads
        self.n_kv_heads = shape.kv_heads
        self.head_dim = shape.head_dim
        self.v_head_dim = shape.v_head_dim
        # As the reference's head_dim**-0.5: over the whole head, rotated part and not
        self.scale = math.pow(shape.head_dim, -0.5)
        self.value_scale = args.attention_value_scale
        hidden = args.hidden_size
        bias = args.attention_bias
        self.q_proj = nn.Linear(hidden, shape.heads * shape.head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden, shape.kv_heads * shape.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden, shape.kv_heads * shape.v_head_dim, bias=bias)
        self.o_proj = nn.Linear(shape.heads * shape.v_head_dim, hidden, bias=False)
        self.attention_sink_bias: mx.array | None = (
            mx.zeros((shape.heads,)) if shape.sinks else None
        )
        rope_dims = int(shape.head_dim * args.partial_rotary_factor)
        if rope_dims % 2:
            raise ValueError(f"MiMo-V2's rotary dimension must be even: {rope_dims}")
        self.rope = nn.RoPE(rope_dims, traditional=False, base=shape.rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: LayerCache | None = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        queries = self.q_proj(x).reshape(batch, length, self.n_heads, self.head_dim)
        keys = self.k_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)
        values = self.v_proj(x).reshape(batch, length, self.n_kv_heads, self.v_head_dim)
        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)
        if self.value_scale is not None:
            # Before the cache, as the reference
            values = values * self.value_scale

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=cast(mx.array | None, mask),
            sinks=self.attention_sink_bias,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output)


class MLP(nn.Module):
    """``MiMoV2MLP``: the dense layers' SwiGLU MLP."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


@mx.compile
def _select_experts(
    logits: mx.array,
    correction_bias: mx.array,
    top_k: int,
    norm_topk_prob: bool,
    scaling_factor: float,
) -> tuple[mx.array, mx.array]:
    """``MiMoV2MoEGate.forward`` after the logits, with one expert group: sigmoid scores,
    the top k chosen by the scores plus the correction bias, weighted by the chosen
    (unbiased) scores, normalised to sum 1 and scaled. All in float32."""
    scores = mx.sigmoid(logits)
    biased = scores + correction_bias.astype(mx.float32)
    indices = mx.stop_gradient(
        mx.argpartition(-biased, kth=top_k - 1, axis=-1)[..., :top_k]
    )
    weights = mx.take_along_axis(scores, indices, axis=-1)
    if top_k > 1 and norm_topk_prob:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return indices, weights * scaling_factor


class MoEGate(nn.Module):
    """``MiMoV2MoEGate``: sigmoid routing with a correction bias (``noaux_tc``)."""

    def __init__(self, args: ModelArgs, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.norm_topk_prob = args.norm_topk_prob
        self.scaling_factor = (
            args.routed_scaling_factor
            if args.routed_scaling_factor is not None
            else 1.0
        )
        self.weight = mx.zeros((n_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((n_experts,), dtype=mx.float32)

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """The chosen experts' indices and their (float32) weights."""
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        return _select_experts(
            logits,
            self.e_score_correction_bias,
            self.top_k,
            self.norm_topk_prob,
            self.scaling_factor,
        )


class MoE(nn.Module):
    """``MiMoV2MoE``: routed experts only (``n_shared_experts`` is null)."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        n_experts = args.n_routed_experts
        top_k = args.num_experts_per_tok
        intermediate = args.moe_intermediate_size or args.intermediate_size
        if n_experts is None or top_k is None:
            raise ValueError("MiMo-V2's MoE layers need n_routed_experts and top k")
        self.gate = MoEGate(args, n_experts, top_k)
        self.switch_mlp = SwitchGLU(args.hidden_size, intermediate, n_experts)
        if args.experts_are_mxfp4:
            # The official checkpoint's experts load packed: no bfloat16 copy is made
            for name in _PROJECTIONS:
                input_dims, output_dims = (
                    (intermediate, args.hidden_size)
                    if name == "down_proj"
                    else (args.hidden_size, intermediate)
                )
                setattr(
                    self.switch_mlp,
                    name,
                    QuantizedSwitchLinear(
                        input_dims,
                        output_dims,
                        n_experts,
                        bias=False,
                        group_size=_MXFP4_GROUP,
                        bits=4,
                        mode="mxfp4",
                    ),
                )

    def __call__(self, x: mx.array) -> mx.array:
        indices, weights = self.gate.route(x)
        experts = self.switch_mlp(x, indices)
        return (experts * weights[..., None]).sum(axis=-2).astype(x.dtype)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_index: int) -> None:
        super().__init__()
        self.is_sliding_window = args.hybrid_layer_pattern[layer_index] == 1
        self.self_attn = Attention(args, self.is_sliding_window)
        self.mlp: MoE | MLP = (
            MoE(args)
            if args.moe_layer_freq[layer_index] and args.n_routed_experts is not None
            else MLP(args.hidden_size, args.intermediate_size)
        )
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.layernorm_epsilon)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.layernorm_epsilon
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: LayerCache | None = None,
    ) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MiMoV2Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.layernorm_epsilon)
        self.window = args.window if any(args.hybrid_layer_pattern) else None

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )
        layer_caches: Sequence[LayerCache | None] = (
            cache if cache is not None else [None] * len(self.layers)
        )
        # From the first layer of each kind this node runs: a pipeline stage may have
        # none of one kind, and then needs no mask for it
        full = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_sliding_window),
            None,
        )
        sliding = next(
            (i for i, layer in enumerate(self.layers) if layer.is_sliding_window), None
        )
        full_mask = (
            create_attention_mask(h, layer_caches[full]) if full is not None else None
        )
        sliding_mask = (
            create_attention_mask(h, layer_caches[sliding], window_size=self.window)
            if sliding is not None
            else None
        )
        for layer, layer_cache in zip(self.layers, layer_caches, strict=True):
            mask = sliding_mask if layer.is_sliding_window else full_mask
            h = layer(h, mask, layer_cache)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MiMoV2Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    @property
    def cast_predicate(self) -> Callable[[str], bool]:
        def predicate(name: str) -> bool:
            return "e_score_correction_bias" not in name

        return predicate

    def make_cache(self) -> list[LayerCache]:
        return [
            RotatingKVCache(max_size=self.args.window)
            if layer.is_sliding_window
            else KVCache()
            for layer in self.layers
        ]

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """The official checkpoint's weights as this model's: the fused qkv_proj split
        into q, k and v, fp8 weights dequantized to bfloat16, the experts stacked (their
        mxfp4 bytes kept packed). MLX conversions already have this model's names."""
        n_layers = self.args.num_hidden_layers
        sanitized: dict[str, mx.array] = {}
        for name, value in weights.items():
            if name.startswith(_DROPPED_PREFIXES):
                continue
            match = _LAYER_INDEX.match(name)
            if match is not None and int(match.group(1)) >= n_layers:
                continue
            sanitized[name] = value

        for layer in range(n_layers):
            prefix = f"model.layers.{layer}.self_attn"
            fused = sanitized.pop(f"{prefix}.qkv_proj.weight", None)
            if fused is None:
                continue
            scale_inv = sanitized.pop(f"{prefix}.qkv_proj.weight_scale_inv", None)
            shape = self.args.attention_shape(
                self.args.hybrid_layer_pattern[layer] == 1
            )
            q, k, v = _split_fused_qkv(
                fused, scale_inv, shape, self.args.num_key_value_heads, f"{prefix}"
            )
            sanitized[f"{prefix}.q_proj.weight"] = q
            sanitized[f"{prefix}.k_proj.weight"] = k
            sanitized[f"{prefix}.v_proj.weight"] = v

        for name in [n for n in sanitized if n.endswith(".weight_scale_inv")]:
            weight_name = name.removesuffix("_scale_inv")
            sanitized[weight_name] = _dequantize_fp8(
                sanitized[weight_name], sanitized.pop(name)
            )

        n_experts = self.args.n_routed_experts or 0
        for layer in range(n_layers):
            prefix = f"model.layers.{layer}.mlp"
            for projection in _PROJECTIONS:
                if f"{prefix}.experts.0.{projection}.weight" not in sanitized:
                    continue
                target = f"{prefix}.switch_mlp.{projection}"
                weight = mx.stack(
                    [
                        sanitized.pop(f"{prefix}.experts.{e}.{projection}.weight")
                        for e in range(n_experts)
                    ]
                )
                if f"{prefix}.experts.0.{projection}.weight_scale" in sanitized:
                    if not self.args.experts_are_mxfp4:
                        raise ValueError(
                            "The checkpoint's experts are mxfp4 but its config.json's "
                            "quantization_config does not say store_dtype: mxfp4"
                        )
                    # E2M1 pairs in uint8, read as MLX's mxfp4 words; E8M0 scales as
                    # they are
                    sanitized[f"{target}.weight"] = weight.view(mx.uint32)
                    sanitized[f"{target}.scales"] = mx.stack(
                        [
                            sanitized.pop(
                                f"{prefix}.experts.{e}.{projection}.weight_scale"
                            )
                            for e in range(n_experts)
                        ]
                    )
                else:
                    sanitized[f"{target}.weight"] = weight

        if self.args.tie_word_embeddings:
            sanitized.pop("lm_head.weight", None)
        return sanitized


def _dequantize_fp8(weight: mx.array, scale_inv: mx.array) -> mx.array:
    """An fp8 (E4M3) weight with one scale per 128x128 block, in bfloat16."""
    values = mx.from_fp8(weight, dtype=mx.bfloat16)
    rows, columns = values.shape
    pad_rows, pad_columns = (-rows) % _FP8_BLOCK, (-columns) % _FP8_BLOCK
    values = mx.pad(values, [(0, pad_rows), (0, pad_columns)])
    blocks = values.reshape(
        (rows + pad_rows) // _FP8_BLOCK,
        _FP8_BLOCK,
        (columns + pad_columns) // _FP8_BLOCK,
        _FP8_BLOCK,
    )
    scaled = (blocks * scale_inv[:, None, :, None]).reshape(
        rows + pad_rows, columns + pad_columns
    )
    return scaled[:rows, :columns].astype(mx.bfloat16)


def _split_fused_qkv(
    fused: mx.array,
    scale_inv: mx.array | None,
    shape: AttentionShape,
    shards: int,
    name: str,
) -> tuple[mx.array, mx.array, mx.array]:
    """q, k and v of a fused qkv_proj stored as ``shards`` tensor-parallel shards, each
    ``[q_s; k_s; v_s]`` and, in fp8, with its block scales padded to whole blocks on its
    own (SGLang: the shard count is num_key_value_heads)."""
    if shape.heads % shards or shape.kv_heads % shards:
        raise ValueError(
            f"{name}: {shape.heads} heads / {shape.kv_heads} KV heads do not split into "
            f"{shards} fused-qkv shards"
        )
    q_rows = shape.heads // shards * shape.head_dim
    k_rows = shape.kv_heads // shards * shape.head_dim
    v_rows = shape.kv_heads // shards * shape.v_head_dim
    shard_rows = q_rows + k_rows + v_rows
    rows, columns = fused.shape
    if rows != shards * shard_rows:
        raise ValueError(
            f"{name}: qkv_proj has {rows} rows, not {shards} shards of {shard_rows}"
        )
    if scale_inv is None:
        values = fused.reshape(shards, shard_rows, columns)
    else:
        row_blocks = -(-shard_rows // _FP8_BLOCK)
        column_blocks = -(-columns // _FP8_BLOCK)
        if tuple(scale_inv.shape) != (shards * row_blocks, column_blocks):
            raise ValueError(
                f"{name}: qkv_proj's scales are {tuple(scale_inv.shape)}, not "
                f"{(shards * row_blocks, column_blocks)} for {shards} shards of "
                f"{shard_rows} rows"
            )
        values = mx.from_fp8(fused, dtype=mx.bfloat16).reshape(
            shards, shard_rows, columns
        )
        values = mx.pad(
            values,
            [
                (0, 0),
                (0, row_blocks * _FP8_BLOCK - shard_rows),
                (0, column_blocks * _FP8_BLOCK - columns),
            ],
        )
        blocks = values.reshape(
            shards, row_blocks, _FP8_BLOCK, column_blocks, _FP8_BLOCK
        )
        scales = scale_inv.reshape(shards, row_blocks, 1, column_blocks, 1)
        values = (
            (blocks * scales)
            .reshape(shards, row_blocks * _FP8_BLOCK, column_blocks * _FP8_BLOCK)[
                :, :shard_rows, :columns
            ]
            .astype(mx.bfloat16)
        )
    q = values[:, :q_rows].reshape(-1, columns)
    k = values[:, q_rows : q_rows + k_rows].reshape(-1, columns)
    v = values[:, q_rows + k_rows :].reshape(-1, columns)
    return q, k, v
