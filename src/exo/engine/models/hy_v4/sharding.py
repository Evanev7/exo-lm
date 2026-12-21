from collections.abc import Generator
from typing import cast

import mlx.core as mx
from mlx import nn

from exo.engine.models.hy_v4.model import Attention, DenseMLP, Model, MoE
from exo.engine.sharding.blocks import ShardedMoE, replace_layer
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.runner_response import ModelLoadingResponse


class HyV4FlashShardingStrategy(TensorParallelShardingStrategy):
    """Attention split by heads on both kinds of layer (the node count must divide the
    indexed layers' 32 heads and the sliding layers' 64): the query up-projection, the
    output gate, the per-head halves of kv_b_proj (embed_q / unembed_out) and the sinks,
    with the output projection summed across ranks. The latent down-projections (q_a,
    kv_a), the compressed indexers, the hyper-connections, the Engram layers, the router,
    the MoE's latent projections, the embeddings and the LM head are whole on every rank:
    each rank caches the full latent and picks the same groups. The dense MLP, every
    routed expert and the shared expert are split along their intermediate dimension; a
    MoE block's routed and shared partial sums are all-reduced once (ShardedMoE), before
    its output norm (the decoder layer applies it)."""

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(Model, model)
        rank = self.group.rank()
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())

            attention = layer.self_attn
            assert isinstance(attention, Attention)
            self.require_divides(attention.num_heads, "attention heads")
            heads = attention.num_heads // self.N
            start, end = rank * heads, (rank + 1) * heads

            def shard_heads(
                w: mx.array, start: int = start, end: int = end
            ) -> mx.array:
                return w[start:end]

            attention.q_b_proj = self.all_to_sharded_linear(attention.q_b_proj)
            attention.linear_gate = self.all_to_sharded_linear(attention.linear_gate)
            attention.embed_q.apply(shard_heads)
            attention.unembed_out.apply(shard_heads)
            attention.learnable_sink_param = attention.learnable_sink_param[start:end]
            attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
            attention.num_heads = heads

            mlp = layer.mlp
            if isinstance(mlp, MoE):
                self.all_to_sharded_linear_in_place(mlp.switch_mlp.gate_proj)
                self.all_to_sharded_linear_in_place(mlp.switch_mlp.up_proj)
                self.sharded_to_all_linear_in_place(mlp.switch_mlp.down_proj)
                self.all_to_sharded_linear_in_place(mlp.shared_experts.gate_proj)
                self.all_to_sharded_linear_in_place(mlp.shared_experts.up_proj)
                self.sharded_to_all_linear_in_place(mlp.shared_experts.down_proj)
                sharded = replace_layer(layer, "mlp", ShardedMoE(mlp))
                sharded.sharding_group = self.group
            else:
                assert isinstance(mlp, DenseMLP)
                mlp.gate_proj = self.all_to_sharded_linear(mlp.gate_proj)
                mlp.up_proj = self.all_to_sharded_linear(mlp.up_proj)
                # Its sandwich norm runs after this projection's all-reduce
                mlp.down_proj = self.sharded_to_all_linear(mlp.down_proj)

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        # The ranks meet after their host Engram reads (HYV4FlashModel.__call__)
        model.model.tensor_group = self.group
        return model
