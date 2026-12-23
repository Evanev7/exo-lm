"""Qwen3-Next (config model_type ``qwen3_next``): mlx-lm's model, whose Gated DeltaNets write
their cache as exo.engine.caches.recurrent has it.

Provenance: ``GatedDeltaNet.__call__`` is ``Qwen3NextGatedDeltaNet``'s of
``mlx_lm/models/qwen3_next.py`` at ml-explore/mlx-lm 6b572ab1b531dd8fd2d13f6f36a89c2eccda18ea,
MIT licence, Copyright (c) 2023-2026 Apple Inc. Copied 2026-12-23. Local changes: the
convolution's inputs and the state go through the cache, and there is no padding.
"""

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.qwen3_next import Model as MlxLmModel
from mlx_lm.models.qwen3_next import ModelArgs, Qwen3NextGatedDeltaNet

from exo.engine.caches.recurrent import RecurrentCache

__all__ = ["GatedDeltaNet", "Model", "ModelArgs"]


class GatedDeltaNet(Qwen3NextGatedDeltaNet):
    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: RecurrentCache | None = None,
    ) -> mx.array:
        # mlx-lm's decoder layer passes the mask that RecurrentCache.make_mask gave
        assert mask is None
        if cache is None:
            cache = RecurrentCache(2)
        batch, length, _ = inputs.shape
        q, k, v, z, b, a = self.fix_query_key_value_ordering(
            self.in_proj_qkvz(inputs), self.in_proj_ba(inputs)
        )
        qkv = mx.concatenate([x.reshape(batch, length, -1) for x in (q, k, v)], axis=-1)
        window = cache.tail(0, qkv, keep=self.conv_kernel_size - 1)
        q, k, v = mx.split(
            nn.silu(self.conv1d(window)), [self.key_dim, 2 * self.key_dim], axis=-1
        )
        q, k = normalize_qk(
            q.reshape(batch, length, self.num_k_heads, self.head_k_dim),
            k.reshape(batch, length, self.num_k_heads, self.head_k_dim),
            inv_scale=self.head_k_dim**-0.5,
            eps=1e-6,
        )
        v = v.reshape(batch, length, self.num_v_heads, self.head_v_dim)
        out = self.norm(cache.fold(1, self._recur, q, k, v, a, b), z)
        return self.out_proj(out.reshape(batch, length, -1))

    def _recur(
        self,
        state: mx.array | None,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        a: mx.array,
        b: mx.array,
    ) -> tuple[mx.array, mx.array]:
        return gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            use_kernel=not self.training,
        )


class Model(MlxLmModel):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__(args)
        for layer in self.layers:
            if layer.is_linear:
                # The same parameters, by the same names
                layer.linear_attn = GatedDeltaNet(args)

    def make_cache(self) -> list[ArraysCache | KVCache]:
        return [
            RecurrentCache(2) if layer.is_linear else KVCache() for layer in self.layers
        ]
