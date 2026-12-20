from collections.abc import Generator
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx_lm.models.llama import Model as LlamaModel
from mlx_lm.models.ministral3 import Model as Ministral3Model
from mlx_lm.models.ministral3 import _shard_linear as ministral3_shard_linear

from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.runner_response import ModelLoadingResponse


class LlamaShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(LlamaModel, model)
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            self.require_divides(layer.self_attn.n_heads, "attention heads")
            self.require_divides(layer.self_attn.n_kv_heads, "KV heads")
            # Force load weights before sharding to avoid FAST_SYNCH deadlock
            mx.eval(layer.parameters())
            layer.self_attn.q_proj = self.all_to_sharded_linear(layer.self_attn.q_proj)
            layer.self_attn.k_proj = self.all_to_sharded_linear(layer.self_attn.k_proj)
            layer.self_attn.v_proj = self.all_to_sharded_linear(layer.self_attn.v_proj)
            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)
            layer.self_attn.n_heads //= self.N
            layer.self_attn.n_kv_heads //= self.N

            layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
            layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
            layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)
            mx.eval(layer)
            mx.clear_cache()

            yield ModelLoadingResponse(layers_loaded=i, total=total)
        return model


class Ministral3ShardingStrategy(TensorParallelShardingStrategy):
    """mlx-lm's own Ministral 3 ``Model.shard``, one layer at a time, with its own linear
    split (``_shard_linear``).

    Its ``sanitize`` fuses an fp8 checkpoint's q, k and v into ``qkv_proj`` and its gate
    and up projections into ``gate_up_proj``: each rank takes its heads of q, k and v, and
    its half-rows of gate and up. fp8 layers scale their output (``output_scale``, one per
    output row in a fused layer), and the split keeps each rank's rows' scales. The LM head
    stays whole on every rank.
    """

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(Ministral3Model, model)
        layers = cast(list[nn.Module], model.layers)
        for i, layer in enumerate(layers):
            attn = cast(nn.Module, layer.self_attn)
            n_heads = cast(int, attn.n_heads)
            n_kv_heads = cast(int, attn.n_kv_heads)
            self.require_divides(n_heads, "attention heads")
            self.require_divides(n_kv_heads, "KV heads")
            mx.eval(layer.parameters())

            if "qkv_proj" in attn:
                q = n_heads * cast(int, attn.head_dim)
                kv = n_kv_heads * cast(int, attn.head_dim)
                attn.qkv_proj = self._shard(
                    attn.qkv_proj, "all-to-sharded", [q, q + kv]
                )
            else:
                attn.q_proj = self._shard(attn.q_proj, "all-to-sharded")
                attn.k_proj = self._shard(attn.k_proj, "all-to-sharded")
                attn.v_proj = self._shard(attn.v_proj, "all-to-sharded")
            attn.o_proj = self._shard(attn.o_proj, "sharded-to-all")
            attn.n_heads = n_heads // self.N
            attn.n_kv_heads = n_kv_heads // self.N

            mlp = cast(nn.Module, layer.mlp)
            if "gate_up_proj" in mlp:
                mlp.gate_up_proj = self._shard(mlp.gate_up_proj, "all-to-sharded", 2)
            else:
                mlp.gate_proj = self._shard(mlp.gate_proj, "all-to-sharded")
                mlp.up_proj = self._shard(mlp.up_proj, "all-to-sharded")
            mlp.down_proj = self._shard(mlp.down_proj, "sharded-to-all")

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
        return model

    def _shard(
        self, linear: nn.Module, sharding: str, segments: int | list[int] = 1
    ) -> nn.Module:
        return ministral3_shard_linear(linear, sharding, self.group, segments=segments)
