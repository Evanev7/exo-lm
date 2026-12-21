"""Mistral 5 "NemoChonk" (config model_type ``mistral_large5``), text only: MLX model.

Provenance
----------
- The module layout, parameter names and checkpoint layout are those of oMLX's
  ``mistral_large5`` patch (omlx/patches/mistral_large5/{config,language,gdp,sparse_mqa,moe,
  kernels}.py), which the mlx-community ``NemoChonk-*-oQ4e-mtp`` conversions were written
  for: https://github.com/jundot/omlx/pull/6567, merged as commit
  89611ae6cfb9dba6bff1f8c2133d68789b54c715 of https://github.com/jundot/omlx. Licence:
  Apache License 2.0, "oMLX, Copyright 2025 oMLX contributors" (the repository's NOTICE).
- The arithmetic follows Mistral's reference vLLM fork, the ground truth where the two
  differ: https://github.com/mistral/Mistral5-NemoChonk-Preview at commit
  16916ca8d880553d3fa46e40715654c1b6d2f2c3, files vllm/models/mistral/mistral_large5/nvidia/
  {model,gdp,gdp_log_decay,sparse_mqa,indexer,moe,mlp,wide_residual}.py,
  vllm/models/mistral/common/layer_pattern.py and vllm/transformers_utils/configs/mistral.py
  (``_remap_mistral_large5_args``). Licence: Apache License 2.0, "Copyright contributors to
  the vLLM project".
- Both licences: "Licensed under the Apache License, Version 2.0 (the "License"); you may not
  use this file except in compliance with the License. You may obtain a copy of the License
  at http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed
  to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied."
- Ported on 2026-12-21. This file is a modified version: a re-implementation in MLX.

The architecture
----------------
``hybrid_layer_pattern`` lists sublayers: a mixer, ``M`` (Gated DeltaProduct linear
attention) or ``*`` (NoPE multi-query attention with DeepSeek sparse attention), optionally
followed by its feed-forward, ``-`` (dense) or ``E`` (latent MoE). A block is a mixer and the
feed-forward after it, if any: the config's ``layer_types`` / ``ffn_layer_types`` (``none``
for a mixer followed by another mixer). ``index_topk_pattern`` gives each block's sparse
attention: ``F`` runs its own indexer, ``S`` reuses the top-k of the closest preceding ``F``,
``D`` attends densely (linear blocks are ``D``). In the released checkpoints every attention
block is ``F``.

- Three residual streams. A sublayer reads one input from them (sigmoid weights, then an
  RMSNorm) and writes its output back to each, scaled by ``2 * sigmoid(write_logit)``, after
  discounting each stream by ``1 - max_forget * sigmoid(-retention_logit)``. A final read
  and norm replace the final norm.
- Gated DeltaProduct: the gated delta rule with ``linear_num_householder`` rank-one
  (Householder) updates per token. The token's decay is applied once, before its first
  update; its query reads the state after its last. q and k are L2-normalised (k per update);
  depthwise causal conv (SiLU) over q, k, v; Mamba2-style gated RMSNorm on the output.
- Attention: one KV head (head_dim 256), no positional encoding at all ("nope"), scale
  head_dim**-0.5. The indexer (LayerNorm on q's input and on k, ReLU scores weighted per
  head by ``weights_proj * head_dim**-0.5 * n_heads**-0.5``, no rope) picks ``index_topk``
  keys per query once a query sees more than that.
- Latent MoE: sigmoid router (in float32) with a load-balancing bias added in score or logit
  space (``router_bias_space``) for the choice only, the chosen sigmoid scores renormalised
  and scaled by ``routed_scaling_factor``. The router and the routed experts read a
  "shortcut" input, a third read of the streams taken at the start of the block (before the
  mixer writes): down-projected to ``moe_latent_size``, experts there, RMSNorm, up-projected.
  The shared expert reads the usual post-mixer input. Experts and dense FFNs are non-gated:
  ``w2(relu(s * tanh(w1(x) / s)) ** 2)``, s = ``activation_tanh_clamp_scale``.
- The LM head runs in float32 (``unemb_logits_in_fp32``).

Local changes against the references
------------------------------------
- Plain MLX ops instead of oMLX's Metal kernels (fused wide-residual reads/writes, gated
  norm, clamped ReLU², GDP recurrence) and vLLM's Triton/CUDA ones. The GDP recurrence is
  mlx-lm's gated delta rule (``gated_delta_kernel`` on Metal, ``gated_delta_ops`` elsewhere)
  run over each token's Householder updates laid out as consecutive steps, as vLLM's
  ``_expand_householder_updates`` lays them out for FLA: the decay on the first step only,
  q (zero elsewhere) on the last.
- Rounding points follow vLLM's fused CUDA paths: the stream read factors are rounded to the
  streams' dtype, the read is accumulated in float32 and rounded once before its RMSNorm; the
  stream write is computed in float32 from float32 coefficients and rounded once; the routed
  and shared expert outputs are added in float32 before the write. q/k are L2-normalised in
  float32 (FLA does it in-kernel), the causal conv runs in float32 and is rounded after its
  SiLU (as causal_conv1d), the router logits are a float32 matmul (GateLinear), the indexer
  scores are float32. The clamped ReLU² rounds where each of vLLM's two kernels does: the
  routed experts' rounds the clamp to the model dtype before the ReLU and the square
  (``moe.py:clamped_relu2``); the dense FFNs' and the shared expert's round once, after
  the square (``mlp.py:_clamped_relu2_kernel``).
- Sparse attention is dense attention under a boolean mask of the selected keys (as
  qwen4_exp's), not a gather of the selected keys. The indexer's queries are scored in
  chunks so that its float32 scores stay small at long context.
- The released params.json sets ``dsa.fp8_indexer`` and ``dsa.fp8_kv_cache``, so vLLM keeps
  the indexer's keys and the attention's K/V cache in fp8 (e4m3); this port keeps both in
  the model's dtype. Every attention output differs from vLLM's by the fp8 rounding of the
  keys and values it reads, not only where the indexer's top-k has near-ties (which fp8
  indexer scores can also break differently).
- No MTP head, no vision tower: their weights are dropped. Loading the official
  consolidated (``params.json``) layout is not supported; the mlx-community / oMLX
  ``config.json`` layout is.
- Caches: mlx-lm's ArraysCache (conv state, recurrent state) for GDP blocks; a KVCache, in a
  CacheList with a second KVCache of the indexer's keys for ``F`` blocks. All of them merge
  into mlx-lm's batch caches, so sequences of different lengths decode together; the indexer
  takes its validity (causal, left padding) from the attention mask.
- Strict typing.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Self, cast

import mlx.core as mx
from mlx import nn
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
)
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops
from mlx_lm.models.switch_layers import SwitchLinear

AttentionMask = mx.array | Literal["causal"] | None
# A block's cache: GDP blocks an ArraysCache, attention blocks a KVCache (or its batch form),
# blocks with an indexer a CacheList of the attention's and the indexer's
LayerCache = ArraysCache | CacheList | KVCache

_MIXERS = {"M": "linear_attention", "*": "full_attention"}
_FFNS = {"-": "dense", "E": "moe"}
_INDEX_MODES = frozenset({"F", "S", "D"})
# The reference's L2 norm epsilon (FLA's l2norm), added to the sum of squares
_L2_NORM_EPS = 1e-6
# Float32 indexer scores per chunk of queries: 2**26 is 256 MB
_INDEXER_SCORES_PER_CHUNK = 1 << 26


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """The blocks' mixers and feed-forwards (``none`` for a mixer followed by a mixer)."""
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXERS:
            mixers.append(_MIXERS[symbol])
            ffns.append("none")
        elif symbol in _FFNS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFNS[symbol]
        else:
            raise ValueError(
                f"mistral_large5: unexpected {symbol!r} at {index} of hybrid_layer_pattern "
                f"{pattern!r}: a block is a mixer (M or *) and at most one FFN (- or E)"
            )
    return mixers, ffns


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "mistral_large5"
    vocab_size: int = 262144
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    v_head_dim: int | None = None
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    hybrid_layer_pattern: str = ""
    layer_types: list[str] = field(default_factory=list[str])
    ffn_layer_types: list[str] = field(default_factory=list[str])
    index_topk_pattern: list[str] = field(default_factory=list[str])
    activation_tanh_clamp_scale: float = 16.0
    # Wide residual streams
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    # Gated DeltaProduct
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: float | None = None
    # Latent MoE
    n_routed_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    use_load_balancing_bias: bool = True
    # vLLM's params.json remap defaults to "score"; the released configs all set it
    router_bias_space: str = "score"
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    # DeepSeek sparse attention (None: every attention block is dense)
    index_topk: int | None = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    unemb_logits_in_fp32: bool = True

    def __post_init__(self) -> None:
        if not self.layer_types or not self.ffn_layer_types:
            if not self.hybrid_layer_pattern:
                raise ValueError(
                    "mistral_large5: the config needs hybrid_layer_pattern or "
                    "layer_types and ffn_layer_types"
                )
            self.layer_types, self.ffn_layer_types = parse_hybrid_layer_pattern(
                self.hybrid_layer_pattern
            )
        if not self.index_topk_pattern:
            self.index_topk_pattern = [
                "F" if kind == "full_attention" and self.index_topk is not None else "D"
                for kind in self.layer_types
            ]
        n = self.num_hidden_layers
        for name in ("layer_types", "ffn_layer_types", "index_topk_pattern"):
            values = cast(list[str], getattr(self, name))
            if len(values) < n:
                raise ValueError(
                    f"mistral_large5: {name} has {len(values)} entries for {n} layers"
                )
            # A truncated config keeps the first num_hidden_layers entries
            setattr(self, name, values[:n])
        if self.v_head_dim is None:
            self.v_head_dim = self.head_dim

        if self.scoring_func != "sigmoid" or not self.norm_topk_prob:
            raise ValueError(
                "mistral_large5: only sigmoid routing with renormalised top-k weights "
                f"(NORMALIZED_SIGMOID) is supported, got {self.scoring_func!r}, "
                f"norm_topk_prob={self.norm_topk_prob}"
            )
        if self.router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"mistral_large5: unknown router_bias_space {self.router_bias_space!r}"
            )
        if self.linear_num_key_heads != self.linear_num_value_heads:
            raise ValueError(
                "mistral_large5: GDP needs as many key heads as value heads (as vLLM)"
            )
        if self.n_shared_experts < 1:
            raise ValueError("mistral_large5: the latent MoE has a shared expert")
        has_indexer = False
        for index, (kind, mode) in enumerate(
            zip(self.layer_types, self.index_topk_pattern, strict=True)
        ):
            if mode not in _INDEX_MODES:
                raise ValueError(f"mistral_large5: unknown index_topk mode {mode!r}")
            if kind != "full_attention" or self.index_topk is None:
                continue
            has_indexer = has_indexer or mode == "F"
            if mode == "S" and not has_indexer:
                raise ValueError(
                    f"mistral_large5: layer {index} shares the top-k of an indexer, but "
                    "no layer before it has one"
                )

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> Self:
        return cast(Self, super().from_dict(params))

    @property
    def value_head_dim(self) -> int:
        assert self.v_head_dim is not None
        return self.v_head_dim

    def index_mode(self, layer_idx: int) -> str:
        """``F``, ``S`` or ``D`` for an attention block: its sparse attention."""
        if self.index_topk is None:
            return "D"
        return self.index_topk_pattern[layer_idx]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict[str, object]

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> Self:
        # A text-only config (MistralLarge5ForCausalLM) has the text model's fields at the top
        if "text_config" not in params:
            params = {**params, "text_config": params}
        return cast(Self, super().from_dict(params))


# ---------------------------------------------------------------------- wide residuals


class WideResidualReadout(nn.Module):
    """Mixes the residual streams (..., streams, hidden) into one input."""

    def __init__(self, num_streams: int):
        super().__init__()
        self.read_logit = mx.zeros((num_streams,), dtype=mx.float32)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        # As vLLM's fused read: the factors rounded to the streams' dtype, the mix accumulated
        # in float32 and rounded to the norm's dtype once
        factors = mx.sigmoid(self.read_logit.astype(mx.float32)).astype(streams.dtype)
        mixed = (streams.astype(mx.float32) * factors.astype(mx.float32)[:, None]).sum(
            axis=-2
        )
        return norm(mixed.astype(norm.weight.dtype))


class WideResidualConnection(WideResidualReadout):
    """Reads a sublayer's input from the streams and writes its output to them."""

    def __init__(self, num_streams: int, max_forget: float):
        super().__init__(num_streams)
        self.max_forget = max_forget
        self.write_logit = mx.zeros((num_streams,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_streams,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        write = 2.0 * mx.sigmoid(self.write_logit.astype(mx.float32))
        retention = 1.0 - self.max_forget * mx.sigmoid(
            -self.retention_logit.astype(mx.float32)
        )
        written = (
            streams.astype(mx.float32) * retention[:, None]
            + update.astype(mx.float32)[..., None, :] * write[:, None]
        )
        return written.astype(streams.dtype)


# ------------------------------------------------------------------------ feed-forward


def clamped_relu2(x: mx.array, clamp_scale: float) -> mx.array:
    """``relu(s * tanh(x / s)) ** 2`` for the routed experts: the clamp in float32, rounded
    to x's dtype before the ReLU and the square, which are in x's dtype (vLLM's
    ``moe.py:clamped_relu2``, the routed experts' activation)."""
    clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(
        x.dtype
    )
    relu = mx.maximum(clamped, 0)
    return relu * relu


def clamped_relu2_rounded_once(x: mx.array, clamp_scale: float) -> mx.array:
    """``relu(s * tanh(x / s)) ** 2`` for the dense FFNs and the shared expert: the clamp,
    the ReLU and the square all in float32, rounded to x's dtype once (vLLM's
    ``mlp.py:_clamped_relu2_kernel``, ClampedReLU2FeedForward's activation)."""
    clamped = clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)
    relu = mx.maximum(clamped, 0)
    return (relu * relu).astype(x.dtype)


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated feed-forward (dense FFNs, shared expert):
    ``w2(clamped_relu2_rounded_once(w1(x)))``."""

    def __init__(self, hidden_size: int, intermediate_size: int, clamp_scale: float):
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_relu2_rounded_once(self.w1(x), self.clamp_scale))


class SwitchClampedReLU2MLP(nn.Module):
    """The routed experts: a non-gated clamped-ReLU² MLP each, on the latent input."""

    def __init__(
        self, input_dims: int, hidden_dims: int, num_experts: int, clamp_scale: float
    ):
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """(..., dims), (..., k) -> (..., k, dims)."""
        x = mx.expand_dims(x, (-2, -3))
        # Many tokens: sorted by expert, so that each expert's rows are read in order (as
        # mlx-lm's SwitchGLU)
        sort = indices.size >= 64
        idx = indices
        inverse: mx.array | None = None
        if sort:
            k = indices.shape[-1]
            flat = indices.flatten()
            order = mx.argsort(flat)
            inverse = mx.argsort(order)
            x = x.flatten(0, -3)[order // k]
            idx = flat[order]
        h = cast(mx.array, self.w1(x, idx, sorted_indices=sort))
        h = clamped_relu2(h, self.clamp_scale)
        y = cast(mx.array, self.w2(h, idx, sorted_indices=sort))
        if inverse is not None:
            y = mx.unflatten(y[inverse], 0, indices.shape)
        return y.squeeze(-2)


class LatentMoE(nn.Module):
    """Shortcut latent MoE: routed experts in the latent space on the shortcut input, plus a
    shared expert on the block's FFN input. Returns their sum, in float32."""

    def __init__(self, args: TextArgs):
        super().__init__()
        hidden, latent = args.hidden_size, args.moe_latent_size
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = args.routed_scaling_factor
        self.bias_on_logits = args.router_bias_space == "logit"
        self.shortcut_wide_residual = WideResidualReadout(args.num_residual_streams)
        self.shortcut_norm = nn.RMSNorm(hidden, eps=args.rms_norm_eps)
        # A conversion that quantizes the router replaces it with a QuantizedLinear
        self.gate: nn.Linear | nn.QuantizedLinear = nn.Linear(
            hidden, args.n_routed_experts, bias=False
        )
        self.router_biases: mx.array | None = (
            mx.zeros((args.n_routed_experts,), dtype=mx.float32)
            if args.use_load_balancing_bias
            else None
        )
        self.routed_expert_down_proj = nn.Linear(hidden, latent, bias=False)
        self.routed_expert_norm = nn.RMSNorm(latent, eps=args.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(latent, hidden, bias=False)
        self.switch_mlp = SwitchClampedReLU2MLP(
            latent,
            args.moe_intermediate_size,
            args.n_routed_experts,
            args.activation_tanh_clamp_scale,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            hidden,
            args.moe_intermediate_size * args.n_shared_experts,
            args.activation_tanh_clamp_scale,
        )
        # Set by tensor parallelism: the ranks' partial expert sums are added in the latent
        # space, before the latent norm
        self.sharding_group: mx.distributed.Group | None = None

    def _router_logits(self, x: mx.array) -> mx.array:
        if isinstance(self.gate, nn.Linear):
            # A float32 matmul, as the reference's GateLinear(force_fp32_compute=True).
            # Model.sanitize stores the weight in float32 once, so that it isn't converted
            # on every call (a model whose weights didn't go through sanitize still is).
            weight = self.gate.weight
            if weight.dtype != mx.float32:
                weight = weight.astype(mx.float32)
            return x.astype(mx.float32) @ weight.T
        # A quantized router (a conversion that quantized it): its own matmul
        return self.gate(x).astype(mx.float32)

    def route(self, shortcut: mx.array) -> tuple[mx.array, mx.array]:
        """The experts (..., k) and their weights (..., k), in float32."""
        logits = self._router_logits(shortcut)
        scores = mx.sigmoid(logits)
        keys = scores
        if self.router_biases is not None:
            bias = self.router_biases.astype(mx.float32)
            keys = logits + bias if self.bias_on_logits else scores + bias
        k = self.top_k
        indices = mx.stop_gradient(mx.argpartition(-keys, kth=k - 1, axis=-1)[..., :k])
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        return indices, weights * self.routed_scaling_factor

    def __call__(self, ffn_input: mx.array, shortcut: mx.array) -> mx.array:
        indices, weights = self.route(shortcut)
        latent = self.routed_expert_down_proj(shortcut)
        experts = self.switch_mlp(latent, indices)
        routed = (experts.astype(mx.float32) * weights[..., None]).sum(axis=-2)
        routed = routed.astype(latent.dtype)
        if self.sharding_group is not None:
            routed = mx.distributed.all_sum(routed, group=self.sharding_group)
        routed = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        shared = self.shared_experts(ffn_input)
        return routed.astype(mx.float32) + shared.astype(mx.float32)


# ------------------------------------------------------------------- Gated DeltaProduct


class GroupedGatedRMSNorm(nn.Module):
    """Mamba2-order gated RMSNorm per head: ``rms_norm(x * silu(gate)) * weight``, in
    float32 (vLLM's RMSNormGated, norm_before_gate=False)."""

    def __init__(self, dims: int, group_size: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        gated = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        groups = gated.reshape(*gated.shape[:-1], -1, self.group_size)
        normed = mx.fast.rms_norm(groups, None, self.eps).reshape(*gated.shape)
        return (normed * self.weight.astype(mx.float32)).astype(x.dtype)


def _l2_normalised(x: mx.array, scale: float = 1.0) -> mx.array:
    x = x.astype(mx.float32)
    return x * (mx.rsqrt((x * x).sum(axis=-1, keepdims=True) + _L2_NORM_EPS) * scale)


class GatedDeltaProduct(nn.Module):
    """Gated DeltaNet with ``num_householder`` delta-rule (Householder) updates per token."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.num_k_heads = args.linear_num_key_heads
        self.num_v_heads = args.linear_num_value_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.num_householder = args.linear_num_householder
        self.decay_lower_bound = args.linear_decay_lower_bound
        self.set_head_counts(self.num_k_heads, self.num_v_heads)
        hidden = args.hidden_size
        self.wqkv_gate = nn.Linear(hidden, self.conv_dim + self.output_dim, bias=False)
        self.w_decay_beta = nn.Linear(
            hidden, self.num_v_heads * (1 + self.num_householder), bias=False
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.o_norm = GroupedGatedRMSNorm(
            self.output_dim, self.head_v_dim, args.rms_norm_eps
        )
        self.o_proj = nn.Linear(self.output_dim, hidden, bias=False)

    def set_head_counts(self, num_k_heads: int, num_v_heads: int) -> None:
        """Set the head counts (this rank's, under tensor parallelism) and the widths that
        follow from them. wqkv_gate's output is [q | k | v | gate]; the conv runs over
        [q | k | v]; k and v are (heads, householder, dim) within theirs."""
        self.num_k_heads, self.num_v_heads = num_k_heads, num_v_heads
        self.q_dim = num_k_heads * self.head_k_dim
        self.k_dim = num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = num_v_heads * self.num_householder * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = num_v_heads * self.head_v_dim

    def _causal_conv(
        self, mixed: mx.array, mask: mx.array | None, cache: ArraysCache | None
    ) -> mx.array:
        batch, length, _ = mixed.shape
        n_keep = self.conv_kernel_size - 1
        state = cast(mx.array | None, cache[0]) if cache is not None else None
        if state is None:
            state = mx.zeros((batch, n_keep, self.conv_dim), dtype=mixed.dtype)
        if mask is not None:
            mixed = mx.where(mask[..., None], mixed, 0)
        conv_input = mx.concatenate([state, mixed], axis=1)
        if cache is not None:
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, length)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        # Accumulated in float32 and rounded once after the SiLU, as causal_conv1d
        out = mx.conv1d(
            conv_input.astype(mx.float32),
            self.conv1d.weight.astype(mx.float32),
            groups=self.conv1d.groups,
        )
        return nn.silu(out).astype(mixed.dtype)

    def __call__(
        self, x: mx.array, mask: mx.array | None, cache: ArraysCache | None
    ) -> mx.array:
        batch, length, _ = x.shape
        steps = self.num_householder
        qkv_gate = self.wqkv_gate(x)
        mixed, gate = qkv_gate[..., : self.conv_dim], qkv_gate[..., self.conv_dim :]
        decay_beta = self.w_decay_beta(x)
        decay = decay_beta[..., : self.num_v_heads]
        beta_logits = decay_beta[..., self.num_v_heads :].reshape(
            batch, length, self.num_v_heads, steps
        )

        conv_out = self._causal_conv(mixed, mask, cache)
        q, k, v = mx.split(conv_out, [self.q_dim, self.q_dim + self.k_dim], axis=-1)
        q = _l2_normalised(
            q.reshape(batch, length, self.num_k_heads, self.head_k_dim),
            self.head_k_dim**-0.5,
        )
        k = _l2_normalised(
            k.reshape(batch, length, self.num_k_heads, steps, self.head_k_dim)
        )
        v = v.reshape(batch, length, self.num_v_heads, steps, self.head_v_dim)

        log_decay = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            decay.astype(mx.float32) + self.dt_bias.astype(mx.float32)
        )
        if self.decay_lower_bound is not None:
            log_decay = mx.maximum(log_decay, self.decay_lower_bound)
        g = mx.exp(log_decay)
        beta = mx.sigmoid(beta_logits.astype(mx.float32))

        # Each token's updates as consecutive steps of the gated delta rule: its decay on
        # the first, its query (zero on the others) on the last
        total = length * steps
        q_steps = mx.concatenate(
            [
                mx.zeros((batch, length, steps - 1, *q.shape[2:]), q.dtype),
                q[:, :, None],
            ],
            axis=2,
        ).reshape(batch, total, self.num_k_heads, self.head_k_dim)
        k_steps = k.transpose(0, 1, 3, 2, 4).reshape(
            batch, total, self.num_k_heads, self.head_k_dim
        )
        v_steps = (
            v.astype(mx.float32)
            .transpose(0, 1, 3, 2, 4)
            .reshape(batch, total, self.num_v_heads, self.head_v_dim)
        )
        g_steps = mx.concatenate(
            [g[:, :, None], mx.ones((batch, length, steps - 1, self.num_v_heads))],
            axis=2,
        ).reshape(batch, total, self.num_v_heads)
        beta_steps = beta.transpose(0, 1, 3, 2).reshape(batch, total, self.num_v_heads)
        mask_steps = mx.repeat(mask, steps, axis=1) if mask is not None else None

        state = cast(mx.array | None, cache[1]) if cache is not None else None
        if state is None:
            state = mx.zeros(
                (batch, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                dtype=mx.float32,
            )
        use_kernel = (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and self.head_k_dim % 32 == 0
        )
        recurrence = gated_delta_kernel if use_kernel else gated_delta_ops
        out, state = recurrence(
            q_steps, k_steps, v_steps, g_steps, beta_steps, state, mask_steps
        )
        if cache is not None:
            cache[1] = state
            cache.advance(length)

        # The output of each token's last step, rounded to the model's dtype (vLLM's buffer)
        out = out.reshape(batch, length, steps, self.num_v_heads, self.head_v_dim)
        out = out[:, :, -1].reshape(batch, length, -1).astype(x.dtype)
        return self.o_proj(self.o_norm(out, gate))


# --------------------------------------------------------------- sparse attention (DSA)


def _key_validity(mask: AttentionMask, length: int, n_keys: int) -> mx.array:
    """(B or 1, L, K): the keys each query may attend to, from the attention mask (an
    array in a batch: causal and left padding) or, failing one, causally."""
    if isinstance(mask, mx.array):
        # (B, 1, L, K) from a batch cache, (L, K) from create_causal_mask without padding
        if mask.ndim == 4:
            return mask[:, 0]
        return mask if mask.ndim == 3 else mask[None]
    positions = mx.arange(n_keys - length, n_keys)
    return (mx.arange(n_keys)[None] <= positions[:, None])[None]


class Indexer(nn.Module):
    """The lightning indexer: picks ``index_topk`` keys per query (no positional
    encoding). Returns the selection as a boolean mask (B, 1, L, K), or None while every
    query sees no more keys than that (dense attention is then the same)."""

    def __init__(self, args: TextArgs):
        super().__init__()
        assert args.index_topk is not None
        hidden = args.hidden_size
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.index_topk = args.index_topk
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        self.q_input_norm = nn.LayerNorm(hidden, eps=args.indexer_norm_eps)
        self.wq_b = nn.Linear(hidden, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(hidden, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden, self.n_heads, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.indexer_norm_eps)

    def select(
        self, x: mx.array, mask: AttentionMask, cache: KVCache | None
    ) -> mx.array | None:
        batch, length, _ = x.shape
        queries = self.wq_b(self.q_input_norm(x)).reshape(
            batch, length, self.n_heads, self.head_dim
        )
        keys = self.k_norm(self.wk(x)).reshape(batch, 1, length, self.head_dim)
        if cache is not None:
            # The indexer's keys only: no values
            keys, _ = cache.update_and_fetch(
                keys, mx.zeros((batch, 1, length, 0), dtype=keys.dtype)
            )
        n_keys = keys.shape[2]
        if n_keys <= self.index_topk:
            return None

        weights = self.weights_proj(x).astype(mx.float32) * self.weights_scale
        keys_t = keys[:, 0].astype(mx.float32).swapaxes(-1, -2)
        queries = queries.astype(mx.float32)
        valid = _key_validity(mask, length, n_keys)
        rows = max(1, _INDEXER_SCORES_PER_CHUNK // (batch * n_keys))
        selected: list[mx.array] = []
        for start in range(0, length, rows):
            stop = min(start + rows, length)
            scores = mx.zeros((batch, stop - start, n_keys), dtype=mx.float32)
            for head in range(self.n_heads):
                dots = queries[:, start:stop, head] @ keys_t
                scores = (
                    scores + mx.maximum(dots, 0) * weights[:, start:stop, head, None]
                )
            chunk_valid = valid[:, start:stop]
            scores = mx.where(chunk_valid, scores, -mx.inf)
            top = mx.argpartition(-scores, kth=self.index_topk - 1, axis=-1)[
                ..., : self.index_topk
            ]
            keep = mx.put_along_axis(
                mx.zeros(scores.shape, dtype=mx.bool_), top, mx.array(True), axis=-1
            )
            # A query that sees fewer keys than index_topk picked some it may not see
            selected.append(keep & chunk_valid)
        selection = selected[0] if len(selected) == 1 else mx.concatenate(selected, 1)
        return selection[:, None]


class SparseMQA(nn.Module):
    """NoPE multi-query attention, sparse under its own indexer's selection (``F``), the
    preceding indexer's (``S``), or dense (``D``)."""

    def __init__(self, args: TextArgs, index_mode: str):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.v_head_dim = args.value_head_dim
        self.scale = self.head_dim**-0.5
        self.q_size = self.n_heads * self.head_dim
        self.k_size = self.n_kv_heads * self.head_dim
        self.v_size = self.n_kv_heads * self.v_head_dim
        hidden = args.hidden_size
        self.qkv_proj = nn.Linear(
            hidden, self.q_size + self.k_size + self.v_size, bias=False
        )
        self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, hidden, bias=False)
        self.index_mode = index_mode
        self.indexer: Indexer | None = Indexer(args) if index_mode == "F" else None

    # Returns the selection too, for the blocks that share it
    def __call__(  # type: ignore[override]
        self,
        x: mx.array,
        mask: AttentionMask,
        cache: CacheList | KVCache | None,
        shared_selection: mx.array | None,
    ) -> tuple[mx.array, mx.array | None]:
        """The output and, for an ``F`` block, its selection (None while dense)."""
        batch, length, _ = x.shape
        qkv = self.qkv_proj(x)
        queries, keys, values = mx.split(
            qkv, [self.q_size, self.q_size + self.k_size], axis=-1
        )
        queries = queries.reshape(batch, length, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(batch, length, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(batch, length, self.n_kv_heads, -1).transpose(
            0, 2, 1, 3
        )

        kv_cache: KVCache | None
        index_cache: KVCache | None = None
        if isinstance(cache, CacheList):
            kv_cache = cast(KVCache, cache[0])
            index_cache = cast(KVCache, cache[1])
        else:
            kv_cache = cache
        if kv_cache is not None:
            keys, values = kv_cache.update_and_fetch(keys, values)

        selection: mx.array | None = None
        if self.indexer is not None:
            selection = self.indexer.select(x, mask, index_cache)
        elif self.index_mode == "S":
            selection = shared_selection
        # The selection is within the mask (causal, padding) by construction
        attention_mask = selection if selection is not None else mask
        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=attention_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out), selection


# ------------------------------------------------------------------------------ blocks


class DecoderLayer(nn.Module):
    """A block: a mixer (GDP or sparse MQA) and its optional FFN (dense or latent MoE),
    reading from and writing to the residual streams."""

    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        streams, max_forget = args.num_residual_streams, args.wide_residual_max_forget
        self.is_linear = args.layer_types[layer_idx] == "linear_attention"
        self.index_mode = "D" if self.is_linear else args.index_mode(layer_idx)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(streams, max_forget)
        self.self_attn: GatedDeltaProduct | SparseMQA = (
            GatedDeltaProduct(args)
            if self.is_linear
            else SparseMQA(args, self.index_mode)
        )
        ffn = args.ffn_layer_types[layer_idx]
        self.mlp: LatentMoE | ClampedReLU2FeedForward | None = None
        if ffn != "none":
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(streams, max_forget)
            self.mlp = (
                LatentMoE(args)
                if ffn == "moe"
                else ClampedReLU2FeedForward(
                    args.hidden_size,
                    args.intermediate_size,
                    args.activation_tanh_clamp_scale,
                )
            )

    # Returns the streams and the selection later ``S`` blocks share, which pipeline
    # parallelism's PipelineLastLayer passes on as a tuple's extra entries
    def __call__(  # type: ignore[override]
        self,
        streams: mx.array,
        mask: AttentionMask = None,
        cache: LayerCache | None = None,
        shared_selection: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        # The MoE's shortcut is read before the mixer writes (shortcut_moe_pos1)
        shortcut: mx.array | None = None
        if isinstance(self.mlp, LatentMoE):
            shortcut = self.mlp.shortcut_wide_residual.read_normed(
                streams, self.mlp.shortcut_norm
            )
        x = self.attention_wide_residual.read_normed(streams, self.input_layernorm)
        if isinstance(self.self_attn, GatedDeltaProduct):
            assert cache is None or isinstance(cache, ArraysCache)
            linear_mask = mask if isinstance(mask, mx.array) else None
            out = self.self_attn(x, linear_mask, cache)
        else:
            assert not isinstance(cache, ArraysCache)
            out, selection = self.self_attn(x, mask, cache, shared_selection)
            if self.index_mode == "F":
                shared_selection = selection
        streams = self.attention_wide_residual.write(streams, out)

        if self.mlp is not None:
            ffn_input = self.ffn_wide_residual.read_normed(
                streams, self.post_attention_layernorm
            )
            if isinstance(self.mlp, LatentMoE):
                assert shortcut is not None
                update = self.mlp(ffn_input, shortcut)
            else:
                update = self.mlp(ffn_input)
            streams = self.ffn_wide_residual.write(streams, update)
        return streams, shared_selection


def _first_kv_cache(cache: LayerCache | None) -> KVCache | None:
    if isinstance(cache, CacheList):
        return cast(KVCache, cache[0])
    assert not isinstance(cache, ArraysCache)
    return cache


class MistralLarge5Model(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.wide_residual_readout = WideResidualReadout(args.num_residual_streams)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        # The layers whose caches the masks are made from (pipeline parallelism points them
        # at a stage's own layers; None when it has none of that kind)
        self.fa_idx: int | None = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), None
        )
        self.ssm_idx: int | None = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), None
        )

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
        fa_mask: AttentionMask = None
        ssm_mask: mx.array | None = None
        if self.fa_idx is not None:
            fa_mask = create_attention_mask(
                h, _first_kv_cache(layer_caches[self.fa_idx])
            )
        if self.ssm_idx is not None:
            ssm_mask = create_ssm_mask(h, layer_caches[self.ssm_idx])

        batch, length, hidden = h.shape
        streams = mx.broadcast_to(
            h[:, :, None, :], (batch, length, self.args.num_residual_streams, hidden)
        )
        shared_selection: mx.array | None = None
        for layer, layer_cache in zip(self.layers, layer_caches, strict=True):
            mask = ssm_mask if layer.is_linear else fa_mask
            streams, shared_selection = layer(
                streams, mask, layer_cache, shared_selection
            )
        return self.wide_residual_readout.read_normed(streams, self.norm)


class LanguageModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MistralLarge5Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = self.model(inputs, cache, input_embeddings)
        if self.args.unemb_logits_in_fp32:
            out = out.astype(mx.float32)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)


_DROPPED_PREFIXES = (
    "vision_tower.",
    "multi_modal_projector.",
    "language_model.mtp.",
    "mtp.",
)
# Consolidated checkpoints' fp8 activation/weight scales (oMLX drops them too)
_DROPPED_SUFFIXES = (".qscale_weight", ".qscale_act")
_LAYER = re.compile(r"^language_model\.model\.layers\.(\d+)\.")
# The MoE router's weight (LatentMoE.gate), which runs in float32
_ROUTER_WEIGHT = re.compile(r"\.mlp\.gate\.weight$")


def _rename(key: str) -> str:
    """mlx-community keys are the model's own; a text-only Hugging Face layout's are mapped
    onto them."""
    if key.startswith("language_model."):
        return key
    if key.startswith("lm_head."):
        return "language_model." + key
    return "language_model.model." + key.removeprefix("model.")


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = LanguageModel(TextArgs.from_dict(args.text_config))

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        return self.language_model(inputs, cache, input_embeddings)

    @property
    def model(self) -> MistralLarge5Model:
        return self.language_model.model

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.language_model.model.layers

    def make_cache(self) -> list[LayerCache]:
        caches: list[LayerCache] = []
        for layer in self.layers:
            if layer.is_linear:
                caches.append(ArraysCache(size=2))
            elif layer.index_mode == "F":
                # The attention's keys and values, then the indexer's keys
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                caches.append(KVCache())
        return caches

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Drop the vision tower, projector and MTP head; keep the text model's layers;
        store the routers' (unquantized) weights in float32, as they run."""
        text_args = self.language_model.args
        out: dict[str, mx.array] = {}
        for key, tensor in weights.items():
            if key.startswith(_DROPPED_PREFIXES) or key.endswith(_DROPPED_SUFFIXES):
                continue
            name = _rename(key)
            layer = _LAYER.match(name)
            if layer is not None and int(layer[1]) >= text_args.num_hidden_layers:
                continue
            value = tensor
            # A PyTorch-layout depthwise conv (channels, 1, kernel) in MLX's layout
            if (
                name.endswith("conv1d.weight")
                and value.ndim == 3
                and value.shape[1] == 1
                and value.shape[2] != 1
            ):
                value = value.swapaxes(1, 2)
            # Once here rather than on every forward pass. A quantized router's packed
            # weight (an integer) stays as it is.
            if _ROUTER_WEIGHT.search(name) and mx.issubdtype(value.dtype, mx.floating):
                value = value.astype(mx.float32)
            out[name] = value
        if text_args.tie_word_embeddings:
            out.pop("language_model.lm_head.weight", None)
        return out

    @property
    def cast_predicate(self) -> Callable[[str], bool]:
        """Parameters the checkpoint keeps in float32 stay in float32."""

        def predicate(path: str) -> bool:
            return not path.endswith(
                (
                    "A_log",
                    "dt_bias",
                    "read_logit",
                    "write_logit",
                    "retention_logit",
                    "router_biases",
                )
            )

        return predicate


__all__ = [
    "DecoderLayer",
    "GatedDeltaProduct",
    "Indexer",
    "LatentMoE",
    "MistralLarge5Model",
    "Model",
    "ModelArgs",
    "SparseMQA",
    "TextArgs",
]
