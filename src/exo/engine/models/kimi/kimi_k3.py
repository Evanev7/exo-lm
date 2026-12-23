# type: ignore
"""Kimi K3 (config model_type ``kimi_k3``) and Kimi K3.1 (``kimi_k31``), text only, for MLX.

Provenance
----------
- Kimi K3 is mlx-lm's ``mlx_lm/models/kimi_k3.py`` at ml-explore/mlx-lm commit
  6b572ab1b531dd8fd2d13f6f36a89c2eccda18ea (exo's pinned mlx-lm), MIT licence, Copyright (c)
  2026 Apple Inc. Its attention, MoE, decoder layer, attention residuals, ``sanitize`` and
  argument classes are imported from there unchanged; only the text model's shell (the
  layer loop, its masks and its pipeline split) is rewritten here, from that file's
  ``KimiK3TextModel``, ``LanguageModel`` and ``Model``.
- Kimi K3.1 (moonshotai/Kimi-K3.1-Pro at revision c51ef0766d2cef8b78c972f97710245f9866c939,
  modified MIT licence) is K3 with DeepSeek sparse attention (DSA) on its full-attention
  layers. The checkpoint ships no modeling code. The indexer and the sparse MLA follow vLLM's
  Kimi K3.1 implementation, ``vllm/models/kimi_k3/nvidia/dsa.py`` (``KimiK3DSAIndexer``,
  ``KimiK3DSAIndexerKNorm``, ``KimiK3DSAAttention``) and
  ``vllm/transformers_utils/configs/kimi_linear.py`` (``KimiLinearDSAConfig``,
  ``is_dsa_layer``) at vllm-project/vllm commit c32251b5d192f0f72f9ca8c5595d1d43f1dd37b8,
  Apache License 2.0, "SPDX-FileCopyrightText: Copyright contributors to the vLLM project".
  Cross-read against SGLang's ``python/sglang/srt/configs/kimi_linear.py`` (``_init_dsa``)
  and ``python/sglang/srt/layers/attention/dsa/dsa_indexer.py`` at sgl-project/sglang commit
  1fea1ec933b56b1e2fe91f930b309f893dd641b6 (Apache License 2.0), and against the open mlx-lm
  pull request ml-explore/mlx-lm#2111 (jasonjhofmann/mlx-lm commit
  42566a82002cff08134f03f3896ea90d8e6ad71d, MIT), which this port does not copy.
- MLX precedents for the indexer's blocked top-k and the gathered sparse MLA: mlx-lm's
  ``deepseek_v32.py`` / ``dsa.py`` (same mlx-lm commit) and exo's GLM-5.3-Flash
  (``exo/engine/models/glm/glm5_next.py``).
- Written for exo on 2026-12-21.

What K3.1 adds to K3 (``dsa_config``)
------------------------------------
Each layer in ``dsa_layers`` (1-based, the same list as ``full_attn_layers``) keeps K3's
gated NoPE MLA and adds an indexer. The indexer scores every earlier key of the query:
``sum_h relu(q_h . k) * w_h``, with ``q = wq_b(q_a_layernorm(q_a_proj(x)))`` (32 heads of
128), ``k = LayerNorm(wk(x))`` (one head of 128; a LayerNorm with a bias, in float32, eps
``rms_norm_eps``) and ``w = weights_proj(x) * heads**-0.5 * head_dim**-0.5``. The query
attends only to its ``index_topk`` (2048) best keys; with at most that many keys it attends
to all of them, i.e. densely. ``index_rope_dim`` is 0: no RoPE anywhere (the MLA is NoPE
too). ``index_topk_freq`` is 1: every DSA layer has its own indexer, and
``index_skip_topk_offset`` (which only places shared layers) has nothing to do. vLLM and
SGLang reject any other value of these three, and so does this file. It also refuses a config
without ``index_k_norm_type`` (vLLM would take it for rmsnorm) or without ``dsa_layers`` (it
would otherwise run as a dense K3), and DSA layers that aren't full-attention layers.

Local changes against the references
------------------------------------
- Pipeline parallelism in exo's rank order (rank 0 runs the first layers) and on exo's
  layer split: each stage sends the next one the hidden state and the attention-residual
  blocks completed so far (``ResidualBlocks``), packed as mlx-lm's own ``pipeline`` packs
  them. mlx-lm's split runs the first layers on the last rank and picks its own layer
  ranges, so it is not used; exo's generic split (PipelineFirstLayer / PipelineLastLayer)
  carries only the hidden state.
- The attention mask comes from each layer kind's first cache in the stage, unwrapping a
  ``CacheList`` (K3.1's DSA caches): mlx-lm's K3 reads ``cache.make_mask`` directly, which a
  ``CacheList`` lacks, so a chunked prefill would restart its causal mask at position 0.
- The indexer scores in float32, in blocks of queries and keys with a running top-k (so the
  [queries, heads, keys] scores are never whole), and marks the slots of a query that sees
  fewer than ``index_topk`` keys with -1. vLLM quantises the indexer's queries and keys to
  fp8 (or mxfp4) and scores them in float32; its head weights are bf16 products here as there.
- Sparse attention gathers each query's selected latents and attends to them in MLA's
  absorbed form (queries folded into the batch, as the decode path of mlx-lm's K3 MLA), for
  prefill and decode alike. vLLM runs FlashMLA's sparse kernels; same arithmetic.
- The MLA's q_a / kv_a RMSNorms keep mlx-lm's (and Moonshot's K3 ``modeling_kimi_linear.py``)
  epsilon 1e-6. vLLM and SGLang use ``rms_norm_eps`` (1e-5) for them.
- Only the language model: the vision tower and projector are dropped by mlx-lm's
  ``sanitize``. The checkpoints have no MTP layers (``num_nextn_predict_layers`` 0).
"""

import functools
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models import kimi_k3 as mlx_k3
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from exo.engine.caches.recurrent import RecurrentCache

__all__ = [
    "KimiK3DeltaAttention",
    "KimiK3Model",
    "KimiK3ModelArgs",
    "KimiK3SparseMoE",
    "KimiK31Model",
    "KimiK31ModelArgs",
    "PipelineStage",
]

KimiK3ModelArgs = mlx_k3.ModelArgs
# mlx-lm's, for the family's sharding (mlx-lm's kimi_k3 has no type stubs in exo)
KimiK3SparseMoE = mlx_k3.KimiK3SparseMoE

# Bounds on the indexer's float32 score blocks ([batch, queries, heads, keys] elements) and on
# the keys per block, and the queries per block of gathered sparse attention.
_INDEX_SCORE_ELEMENTS = 1 << 27
_INDEX_KEY_BLOCK = 32768
_SPARSE_QUERY_BLOCK = 256


# ---------------------------------------------------------------------------------------
# Kimi Delta Attention


class KimiK3DeltaAttention(mlx_k3.KimiK3DeltaAttention):
    """mlx-lm's, writing its cache by tail and fold (exo.engine.caches.recurrent). The two
    forward paths of mlx-lm's ``__call__`` and ``_decode_core`` are here in three parts:
    before the recurrence, the recurrence, and after it."""

    def __call__(self, x, mask=None, cache=None):
        # mlx-lm's decoder layer passes a mask: a RecurrentCache has none
        assert mask is None
        if cache is None:
            cache = RecurrentCache(2)
        window = cache.tail(0, self.qkv_proj(x), keep=self.conv_kernel - 1)
        if x.shape[1] == 1 and not self.training and mx.metal.is_available():
            return cache.fold(1, functools.partial(self._one_token, window), x)
        return self._after(cache.fold(1, self._recur, *self._before(window, x)), x)

    def _one_token(self, window, state, x):
        """The whole layer after the convolution's inputs, compiled. A pass of one token is
        never cut short, so `window` need not be one of what is folded."""
        if state is None:
            shape = (x.shape[0], self.num_heads, self.head_dim, self.head_dim)
            state = mx.zeros(shape, dtype=mx.float32)
        if self._step is None:
            self._step = mx.compile(self._decode_core)
        return self._step(window, state, x)

    def _decode_core(self, window, state, x):
        out, state = self._recur(state, *self._before(window, x))
        return self._after(out, x), state

    def _before(self, window, x):
        heads = (*x.shape[:2], self.num_heads, self.head_dim)
        q, k, v = (
            t.reshape(heads)
            for t in mx.split(nn.silu(self.qkv_conv.conv(window)), 3, axis=-1)
        )
        q, k = normalize_qk(q, k, inv_scale=self.scale, eps=1e-6)
        a = self.f_b_proj(self.f_a_proj(x)).reshape(heads)
        return q, k, v, a, self.b_proj(x)

    def _recur(self, state, q, k, v, a, b):
        return gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log.reshape(self.num_heads, 1),
            self.dt_bias.reshape(self.num_heads, self.head_dim),
            state=state,
            use_kernel=not self.training,
            lower_bound=self.lower_bound,
        )

    def _after(self, out, x):
        gate = (
            self.g_proj(x)
            if self.use_full_rank_gate
            else self.g_b_proj(self.g_a_proj(x))
        )
        out = self.o_norm(out.reshape(*x.shape[:2], self.num_heads, self.head_dim))
        out = out * mx.sigmoid(gate.reshape(out.shape))
        return self.o_proj(out.reshape(*x.shape[:2], -1))


class KimiK3DecoderLayer(mlx_k3.KimiK3DecoderLayer):
    def __init__(self, args, layer_idx: int):
        super().__init__(args, layer_idx)
        if self.is_linear:
            # The same parameters, by the same names
            self.self_attn = KimiK3DeltaAttention(args, layer_idx)


# ---------------------------------------------------------------------------------------
# Kimi K3.1: DSA


@dataclass
class KimiK31TextArgs(mlx_k3.TextArgs):
    dsa_config: dict[str, Any] | None = None

    def __post_init__(self):
        super().__post_init__()
        dsa = self.dsa_config
        # A K3.1 without DSA layers would load as a dense K3 and run without complaint, on
        # weights trained for sparse attention: refuse it instead.
        if not dsa or not dsa.get("dsa_layers"):
            raise ValueError("kimi_k31: the config has no dsa_config.dsa_layers")
        unsupported = []
        if dsa.get("index_rope_dim", 0) != 0:
            unsupported.append(f"index_rope_dim {dsa['index_rope_dim']}")
        if dsa.get("index_topk_freq", 1) != 1:
            unsupported.append(f"index_topk_freq {dsa['index_topk_freq']}")
        # vLLM defaults a missing index_k_norm_type to rmsnorm, and the indexer here is a
        # LayerNorm, so a config that doesn't say which can't be taken for either.
        if "index_k_norm_type" not in dsa:
            unsupported.append("no index_k_norm_type")
        elif dsa["index_k_norm_type"] != "layernorm":
            unsupported.append(f"index_k_norm_type {dsa['index_k_norm_type']}")
        if self.q_lora_rank is None:
            unsupported.append("no q_lora_rank (the indexer's queries read q_a)")
        # The indexer sits on K3's MLA, which only the full-attention layers have.
        not_full = set(dsa["dsa_layers"]) - set(
            self.linear_attn_config["full_attn_layers"]
        )
        if not_full:
            unsupported.append(
                f"DSA layers {sorted(not_full)} that aren't full-attention layers"
            )
        if set(dsa["dsa_layers"]) & set(self.linear_attn_config["kda_layers"]):
            unsupported.append("DSA on a KDA layer")
        if unsupported:
            raise ValueError(f"kimi_k31: unsupported config: {', '.join(unsupported)}")


@dataclass
class KimiK31ModelArgs(mlx_k3.ModelArgs):
    model_type: str = "kimi_k31"

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = KimiK31TextArgs.from_dict(self.text_config)


class Indexer(nn.Module):
    """vLLM's KimiK3DSAIndexer without its fp8 quantisation and fused kernels. Cache:
    KVCache with the normalised keys as keys and empty values."""

    def __init__(self, args: KimiK31TextArgs):
        super().__init__()
        dsa = args.dsa_config
        self.n_heads = dsa["index_num_heads"]
        self.head_dim = dsa["index_head_dim"]
        self.index_topk = dsa["index_topk"]
        self.wq_b = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        # KimiK3DSAIndexerKNorm: a LayerNorm with a bias, computed in float32
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.rms_norm_eps)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)
        self.weight_scale = self.n_heads**-0.5 * self.head_dim**-0.5

    def __call__(self, x, qr, mask, cache=None):
        """Each query's selected key positions, [B, L, index_topk] int32 (-1 for an empty
        slot), or None when no query sees more than index_topk keys (dense attention).
        mask: the boolean attention mask ([L, N] or [B, 1, L, N]), or None (all visible)."""
        batch, length, _ = x.shape
        keys = self.wk(x)
        keys = self.k_norm(keys.astype(mx.float32)).astype(keys.dtype)
        if cache is not None:
            keys, _ = cache.update_and_fetch(
                keys[:, None], mx.zeros((batch, 1, length, 0), dtype=keys.dtype)
            )
            keys = keys[:, 0]
        n_keys = keys.shape[1]
        if n_keys <= self.index_topk:
            return None
        return self._select(x, qr, keys, mask)

    def _select(self, x, qr, keys, mask):
        batch, length, _ = x.shape
        heads, width, topk = self.n_heads, self.head_dim, self.index_topk
        n_keys = keys.shape[1]
        q = self.wq_b(qr).reshape(batch, length, heads, width).astype(mx.float32)
        # bf16 projection, scaled in float32: [B, L, 1, H]
        weights = (self.weights_proj(x).astype(mx.float32) * self.weight_scale)[
            :, :, None, :
        ]
        visible = None if mask is None else mask.reshape(-1, length, n_keys)

        # Decode (a few queries) scores every key in one block; prefill in blocks of keys
        key_block = min(
            n_keys,
            max(
                topk,
                _INDEX_KEY_BLOCK,
                _INDEX_SCORE_ELEMENTS // (batch * heads * length),
            ),
        )
        query_block = max(
            1, min(length, _INDEX_SCORE_ELEMENTS // (batch * heads * key_block))
        )
        chunks = []
        for s in range(0, length, query_block):
            e = min(length, s + query_block)
            q_c, w_c = q[:, s:e], weights[:, s:e]
            best_v = best_i = None
            for k0 in range(0, n_keys, key_block):
                k1 = min(n_keys, k0 + key_block)
                block = keys[:, None, k0:k1].astype(mx.float32)  # [B, 1, Kb, D]
                scores = mx.maximum(q_c @ block.swapaxes(-1, -2), 0)  # [B, Lc, H, Kb]
                scores = (w_c @ scores)[:, :, 0]  # [B, Lc, Kb]
                if visible is not None:
                    scores = mx.where(visible[:, s:e, k0:k1], scores, -mx.inf)
                ids = mx.broadcast_to(mx.arange(k0, k1), scores.shape)
                if best_v is not None:
                    scores = mx.concatenate([best_v, scores], axis=-1)
                    ids = mx.concatenate([best_i, ids], axis=-1)
                top = mx.stop_gradient(
                    mx.argpartition(-scores, kth=topk - 1, axis=-1)[..., :topk]
                )
                best_v = mx.take_along_axis(scores, top, axis=-1)
                best_i = mx.take_along_axis(ids, top, axis=-1)
            chunk = mx.where(best_v > -mx.inf, best_i, -1).astype(mx.int32)
            if length > query_block:
                mx.eval(chunk)
            chunks.append(chunk)
        topk_idx = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=1)
        return mx.stop_gradient(topk_idx)


class KimiK31Attention(mlx_k3.KimiK3MLAAttention):
    """K3's gated NoPE MLA attending to the indexer's selection (vLLM's
    KimiK3DSAAttention). Cache: CacheList(latent KVCache, indexer KVCache)."""

    def __init__(self, args: KimiK31TextArgs):
        super().__init__(args)
        self.indexer = Indexer(args)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape

        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr)
        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = mx.expand_dims(self.kv_a_layernorm(compressed_kv), axis=1)

        if cache is not None:
            kv_latent, k_pe = cache[0].update_and_fetch(kv_latent, k_pe)
            topk = self.indexer(x, qr, mask, cache[1])
        else:
            topk = self.indexer(x, qr, mask)

        if topk is None:
            output = self._dense(q_nope, q_pe, kv_latent, k_pe, mask)
        else:
            output = self._sparse(q_nope, q_pe, kv_latent, k_pe, topk)

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        if self.use_gate:
            output = output * mx.sigmoid(self.g_proj(x))
        return self.o_proj(output)

    def _dense(self, q_nope, q_pe, kv_latent, k_pe, mask):
        """mlx-lm's K3 MLA: every key the mask lets through."""
        L = q_nope.shape[2]
        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )
        if L == 1:
            q_nope = self.embed_q(q_nope)
            k = v = kv_latent
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)
        output = mx.fast.scaled_dot_product_attention(
            q_nope, k, v, scale=self.scale, mask=pe_scores
        )
        if L == 1:
            output = self.unembed_out(output)
        return output

    def _sparse(self, q_nope, q_pe, kv_latent, k_pe, topk):
        """Each query attends to its selected keys only: their latents and rope parts are
        gathered, and the query, folded into the batch, attends to them in the absorbed form
        (the decode path above, with the rope scores as the additive mask). Queries go in
        blocks of _SPARSE_QUERY_BLOCK, which bounds the gathered latents."""
        B, H, L, _ = q_nope.shape
        K = topk.shape[-1]
        q_abs = self.embed_q(q_nope)  # [B, H, L, C]
        latent = kv_latent[:, 0][:, None]  # [B, 1, N, C]
        rope = k_pe[:, 0][:, None]  # [B, 1, N, R]
        outs = []
        for s in range(0, L, _SPARSE_QUERY_BLOCK):
            e = min(L, s + _SPARSE_QUERY_BLOCK)
            rows = B * (e - s)
            idx = topk[:, s:e]  # [B, Lb, K]
            safe = mx.maximum(idx, 0)[..., None]
            keys = mx.take_along_axis(latent, safe, axis=2)  # [B, Lb, K, C]
            keys = keys.reshape(rows, 1, K, -1)
            pe = mx.take_along_axis(rope, safe, axis=2).reshape(rows, 1, K, -1)
            q = q_abs[:, :, s:e].transpose(0, 2, 1, 3).reshape(rows, H, 1, -1)
            q_rope = q_pe[:, :, s:e].transpose(0, 2, 1, 3).reshape(rows, H, 1, -1)
            pe_scores = (q_rope * self.scale) @ pe.swapaxes(-1, -2)  # [rows, H, 1, K]
            pe_scores = mx.where(
                (idx >= 0).reshape(rows, 1, 1, K),
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )
            out = mx.fast.scaled_dot_product_attention(
                q, keys, keys, scale=self.scale, mask=pe_scores
            )
            out = self.unembed_out(out)  # [rows, H, 1, V]
            out = out.reshape(B, e - s, H, -1).transpose(0, 2, 1, 3)  # [B, H, Lb, V]
            if L > _SPARSE_QUERY_BLOCK:
                mx.eval(out)
            outs.append(out)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


class KimiK31DecoderLayer(KimiK3DecoderLayer):
    def __init__(self, args: KimiK31TextArgs, layer_idx: int):
        super().__init__(args, layer_idx)
        dsa_layers = (args.dsa_config or {}).get("dsa_layers", ())
        # 1-based, as kda_layers (vLLM's is_dsa_layer)
        self.is_dsa = (layer_idx + 1) in dsa_layers
        if self.is_dsa:
            self.self_attn = KimiK31Attention(args)


# ---------------------------------------------------------------------------------------
# The text model, with exo's pipeline stages


@dataclass
class PipelineStage:
    """Where a rank sits in a pipeline: its layers [start, end) and its neighbours."""

    group: mx.distributed.Group
    start: int
    end: int
    previous_rank: int | None  # runs the layers before `start`
    next_rank: int | None  # runs the layers from `end`
    last_rank: int  # runs the final layer


def _first(cache):
    """The cache entry a layer's mask is made from (a DSA layer's latent cache)."""
    return cache[0] if isinstance(cache, CacheList) else cache


class TextModel(nn.Module):
    """mlx-lm's KimiK3TextModel with exo's pipeline stages (see the module docstring)."""

    def __init__(self, args, layer_class=KimiK3DecoderLayer):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [layer_class(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.use_attn_res = args.attn_res_block_size is not None
        if self.use_attn_res:
            self.output_attn_res_proj = nn.Linear(args.hidden_size, 1, bias=False)
            self.output_attn_res_norm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self._output_res_w_eff = None
        # Read by mlx-lm's LanguageModel.layers
        self.start_idx = 0
        self.end_idx = len(self.layers)
        self._stage = None

    @property
    def pipeline_layers(self):
        return self.layers[self.start_idx : self.end_idx]

    def set_pipeline_stage(self, stage: PipelineStage) -> None:
        """Keep layers [stage.start, stage.end) only. The others become None, so the kept
        ones keep their indices (and their parameters their names)."""
        self._stage = stage
        self.start_idx, self.end_idx = stage.start, stage.end
        self.layers = [
            layer if stage.start <= i < stage.end else None
            for i, layer in enumerate(self.layers)
        ]

    def _blocks_before(self, layer_idx: int) -> int:
        """The attention-residual blocks the layers before layer_idx complete: one is
        started at every multiple of attn_res_block_size."""
        size = self.args.attn_res_block_size
        return (layer_idx + size - 1) // size

    def _receive(self, stage, like):
        """The hidden state (and the completed residual blocks) from the previous stage."""
        blocks = None
        if self.use_attn_res:
            n_blocks = self._blocks_before(stage.start)
            packed = mx.distributed.recv(
                (n_blocks + 1, *like.shape),
                like.dtype,
                stage.previous_rank,
                group=stage.group,
            )
            # A rank waiting for the previous stage must not wait inside a GPU command buffer
            mx.eval(packed)
            h = packed[-1]
            blocks = mlx_k3.ResidualBlocks(self.args.rms_norm_eps)
            if n_blocks:
                # As mlx-lm's pipeline: the norms are recomputed from the blocks
                blocks.raw = packed[:-1]
                xf = blocks.raw.astype(mx.float32)
                blocks.inv_rms = mx.rsqrt(
                    (xf * xf).mean(axis=-1) + self.args.rms_norm_eps
                )
        else:
            h = mx.distributed.recv_like(like, stage.previous_rank, group=stage.group)
            mx.eval(h)
        return h, blocks

    def _send(self, stage, h, blocks, dtype):
        if blocks is not None and blocks.raw is not None:
            packed = mx.concatenate([blocks.raw, h[None]]).astype(dtype)
        elif self.use_attn_res:
            packed = h[None].astype(dtype)
        else:
            packed = h.astype(dtype)
        mx.eval(packed)
        sent = mx.distributed.send(packed, stage.next_rank, group=stage.group)
        mx.eval(sent)

    def __call__(self, inputs, cache=None):
        h = self.embed_tokens(inputs)
        boundary_dtype = h.dtype
        layers = self.pipeline_layers
        if cache is None:
            cache = [None] * len(layers)

        attn_cache = next(
            (
                _first(c)
                for layer, c in zip(layers, cache, strict=True)
                if not layer.is_linear
            ),
            None,
        )
        attn_mask = create_attention_mask(h, attn_cache, return_array=True)

        blocks = (
            mlx_k3.ResidualBlocks(self.args.rms_norm_eps) if self.use_attn_res else None
        )
        stage = self._stage
        if stage is not None and stage.previous_rank is not None:
            h, blocks = self._receive(stage, h)

        for layer, layer_cache in zip(layers, cache, strict=True):
            mask = None if layer.is_linear else attn_mask
            h, blocks = layer(h, mask=mask, cache=layer_cache, blocks=blocks)

        if stage is not None and stage.next_rank is not None:
            self._send(stage, h, blocks, boundary_dtype)
        elif blocks is not None:
            if self.training or self._output_res_w_eff is None:
                self._output_res_w_eff = self.output_attn_res_norm.weight.astype(
                    mx.float32
                ) * self.output_attn_res_proj.weight.reshape(-1)
            h = mlx_k3._attn_res_mix(
                blocks,
                h,
                self._output_res_w_eff,
                self.args.rms_norm_eps,
                not self.training,
            )

        if stage is not None and stage.group.size() > 1:
            # Every rank needs the last stage's output. Wait for it on the CPU, as
            # PipelineLastLayer does: a GPU command buffer waiting for the slowest rank
            # can time out.
            batch = h.shape[0]
            gathered = mx.distributed.all_gather(
                h.astype(boundary_dtype), group=stage.group
            )
            mx.eval(gathered)
            h = gathered[stage.last_rank * batch : (stage.last_rank + 1) * batch]
        return self.norm(h)


class _LanguageModel(mlx_k3.LanguageModel):
    """mlx-lm's LanguageModel (sanitize, predicates, caches) around this file's TextModel."""

    def __init__(self, args, layer_class=KimiK3DecoderLayer):
        # Not mlx-lm's __init__, which builds its own text model
        nn.Module.__init__(self)
        self.args = args
        self.model = TextModel(args, layer_class)
        if args.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def make_cache(self):
        return [self._layer_cache(layer) for layer in self.layers]

    def _layer_cache(self, layer):
        return RecurrentCache(2) if layer.is_linear else KVCache()


class _KimiK31LanguageModel(_LanguageModel):
    def __init__(self, args):
        super().__init__(args, KimiK31DecoderLayer)

    def _layer_cache(self, layer):
        if layer.is_dsa:
            return CacheList(KVCache(), KVCache())
        return super()._layer_cache(layer)


class KimiK3Model(mlx_k3.Model):
    """mlx-lm's Kimi K3 Model with this file's text model. mlx-lm's own ``shard`` is not
    used: exo shards the model with the family's strategy (sharding.py)."""

    language_model_class = _LanguageModel

    def __init__(self, args):
        # Not mlx-lm's __init__, which builds its own language model
        nn.Module.__init__(self)
        self.args = args
        self.model_type = args.model_type
        self.language_model = self.language_model_class(args.text_config)

    def set_pipeline_stage(self, stage: PipelineStage) -> None:
        self.language_model.model.set_pipeline_stage(stage)


class KimiK31Model(KimiK3Model):
    """Kimi K3.1: K3 with DSA on the full-attention layers."""

    language_model_class = _KimiK31LanguageModel
