"""Tensor and pipeline parallelism for Mistral Large 4 (``mistral_large4``)."""

from collections.abc import Generator

import mlx.core as mx
from mlx import nn

from exo.engine.models.mistral_large4.model import MLP, Model, MoE, PipelineStage
from exo.engine.sharding.blocks import ShardedMoE, replace_layer
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.model import ModelSpec
from exo.types.runner_response import ModelLoadingResponse


class MistralLarge4ShardingStrategy(TensorParallelShardingStrategy):
    """Attention split by heads: ``q_proj``'s output, the absorbed ``kv_b_proj``
    (``embed_q`` / ``unembed_out``), the per-head softmax scaling and ``o_proj``'s input.
    The latent KV projection and its cache, the KV sharing and the DSA indexers (and their
    caches) are whole on every rank: every rank chooses the same top-k. The dense MLP,
    every routed expert and the shared expert split along their intermediate dimension;
    the router, the norms, the embedding and the head whole.

    The node count must divide the 64 attention heads and the intermediate sizes (24576
    dense, 6144 per expert) in whole quantization groups: 2, 4, 8, 16 or 32 nodes for the
    released checkpoint (group size 64 in the MLX conversions, 32 for mxfp8)."""

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        assert isinstance(model, Model)
        text = model.args.text
        # Check before the first change, so that a failure leaves the model whole
        self.require_divides(text.num_attention_heads, "attention heads")
        self.require_divides(text.intermediate_size, "dense MLP intermediate size")
        self.require_divides(text.moe_intermediate_size, "expert intermediate size")
        rank = self.group.rank()
        layers = model.layers
        total = len(layers)
        for i, layer in enumerate(layers):
            mx.eval(layer.parameters())

            attention = layer.self_attn
            heads = attention.num_heads // self.N
            start, end = rank * heads, (rank + 1) * heads

            def shard_heads(
                w: mx.array, start: int = start, end: int = end
            ) -> mx.array:
                return w[start:end]

            attention.q_proj = self.all_to_sharded_linear(attention.q_proj)
            attention.embed_q.apply(shard_heads)
            attention.unembed_out.apply(shard_heads)
            attention.softmax_scaling.apply(shard_heads)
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
                # The routed and shared partial sums are added before ShardedMoE's
                # all-reduce: one all-reduce per MoE layer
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


def pipeline_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: ModelSpec,
) -> Generator[ModelLoadingResponse, None, nn.Module]:
    """Keep the node's layers, and let the model pass to the next stage, with the hidden
    state, what its later layers read of earlier ones (PipelineStage): the new latent rows
    of KV source layers (layers 39, 43, ..., 71 read layer 35's) and the indexer's top-k
    when the next stage starts on a layer that reuses it. Rank r runs the layers just
    before rank r + 1's. Any split works."""
    assert isinstance(model, Model)
    rank, size = model_shard_meta.device_rank, model_shard_meta.world_size
    assert rank == group.rank() and size == group.size()
    model.model.set_pipeline_stage(
        PipelineStage.plan(
            model.args.text,
            group,
            model_shard_meta.start_layer,
            model_shard_meta.end_layer,
            rank,
            size,
        )
    )
    layers = model.layers
    for i, layer in enumerate(layers):
        mx.eval(layer.parameters())
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
    return model
