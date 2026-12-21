from collections.abc import Generator
from typing import cast

import mlx.core as mx
from mlx import nn

from exo.engine.models.mimo.model import MLP, Model, MoE
from exo.engine.sharding.blocks import ShardedMoE, replace_layer
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.runner_response import ModelLoadingResponse


class MiMoV2ShardingStrategy(TensorParallelShardingStrategy):
    """Attention split by heads, each rank keeping its heads' sink logits (the node count
    must divide both kinds of layer's KV heads: 4 full, 8 sliding-window in MiMo-V2.6-Flash);
    the dense MLP and every routed expert split along their intermediate dimension; the
    router and the norms whole on every rank."""

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(Model, model)
        for sliding_window in (False, True):
            shape = model.args.attention_shape(sliding_window)
            kind = "sliding-window" if sliding_window else "full-attention"
            self.require_divides(shape.heads, f"{kind} attention heads")
            self.require_divides(shape.kv_heads, f"{kind} KV heads")
        rank = self.group.rank()
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())

            attention = layer.self_attn
            attention.q_proj = self.all_to_sharded_linear(attention.q_proj)
            attention.k_proj = self.all_to_sharded_linear(attention.k_proj)
            attention.v_proj = self.all_to_sharded_linear(attention.v_proj)
            attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
            attention.n_heads //= self.N
            attention.n_kv_heads //= self.N
            if attention.attention_sink_bias is not None:
                heads = attention.n_heads
                attention.attention_sink_bias = attention.attention_sink_bias[
                    rank * heads : (rank + 1) * heads
                ]

            mlp = layer.mlp
            if isinstance(mlp, MoE):
                self.all_to_sharded_linear_in_place(mlp.switch_mlp.gate_proj)
                self.all_to_sharded_linear_in_place(mlp.switch_mlp.up_proj)
                self.sharded_to_all_linear_in_place(mlp.switch_mlp.down_proj)
                sharded = replace_layer(layer, "mlp", ShardedMoE(mlp))
                sharded.sharding_group = self.group
            else:
                assert isinstance(mlp, MLP)
                mlp.gate_proj = self.all_to_sharded_linear(mlp.gate_proj)
                mlp.up_proj = self.all_to_sharded_linear(mlp.up_proj)
                mlp.down_proj = self.sharded_to_all_linear(mlp.down_proj)

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        return model
