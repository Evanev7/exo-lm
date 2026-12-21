"""Tensor and pipeline parallelism for Kimi K3 and K3.1 (kimi_k3.py in this folder)."""

from collections.abc import Generator

import mlx.core as mx
from mlx import nn

from exo.engine.models.kimi.kimi_k3 import (
    KimiK3DeltaAttention,
    KimiK3Model,
    KimiK3SparseMoE,
    PipelineStage,
)
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.model import ModelSpec
from exo.types.runner_response import ModelLoadingResponse


class KimiK3ShardingStrategy(TensorParallelShardingStrategy):
    """mlx-lm's own ``Model.shard`` for Kimi K3, one layer at a time:

    - KDA layers: their heads (the fused q/k/v projection segment by segment, its short
      convolution's channels, the forget-gate, beta and output-gate projections, A_log and
      dt_bias) and the output projection.
    - MLA layers: their query and output-gate heads, the absorbed key / value projections
      (embed_q, unembed_out) and the output projection. The latent projections and norms
      are replicated, and so is a K3.1 DSA layer's indexer and its cache: every rank
      selects the same keys.
    - The MoE: every expert's and the shared experts' intermediate dimension. The router
      and the latent projections around the experts (routed_expert_down_proj / _norm /
      _up_proj) stay whole: the MoE block itself sums the experts' and shared experts'
      outputs across ranks before its latent norm (mlx-lm's ``sharding_group``).
    - Dense MLPs on their intermediate dimension. The attention-residual projections, the
      embeddings and the LM head are replicated.
    """

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        assert isinstance(model, KimiK3Model)
        rank = self.group.rank()
        layers = model.layers
        # Check before the first change, so that a failure leaves the model whole.
        for layer in layers:
            attention = layer.self_attn
            if layer.is_linear:
                self.require_divides(attention.num_heads, "linear-attention heads")
            else:
                self.require_divides(attention.num_heads, "attention heads")

        for i, layer in enumerate(layers):
            mx.eval(layer.parameters())
            attention = layer.self_attn
            if isinstance(attention, KimiK3DeltaAttention):
                width = attention.head_dim
                projection = attention.projection_dim
                heads = attention.num_heads // self.N
                start, end = rank * heads, (rank + 1) * heads
                attention.qkv_proj = self.all_to_sharded_linear(
                    attention.qkv_proj, segments=3
                )
                conv = attention.qkv_conv.conv
                conv.weight = mx.concatenate(
                    [
                        conv.weight[
                            segment * projection + start * width : segment * projection
                            + end * width
                        ]
                        for segment in range(3)
                    ],
                    axis=0,
                )
                conv.groups = 3 * heads * width
                attention.f_b_proj = self.all_to_sharded_linear(attention.f_b_proj)
                if attention.use_full_rank_gate:
                    attention.g_proj = self.all_to_sharded_linear(attention.g_proj)
                else:
                    attention.g_b_proj = self.all_to_sharded_linear(attention.g_b_proj)
                attention.b_proj = self.all_to_sharded_linear(attention.b_proj)
                attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
                attention.A_log = attention.A_log.reshape(-1)[start:end]
                attention.dt_bias = attention.dt_bias.reshape(-1)[
                    start * width : end * width
                ]
                attention.num_heads = heads
                attention.projection_dim = heads * width
            else:
                if attention.q_lora_rank is not None:
                    attention.q_b_proj = self.all_to_sharded_linear(attention.q_b_proj)
                else:
                    attention.q_proj = self.all_to_sharded_linear(attention.q_proj)
                if attention.use_gate:
                    attention.g_proj = self.all_to_sharded_linear(attention.g_proj)
                attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
                heads = attention.num_heads // self.N
                start, end = rank * heads, (rank + 1) * heads

                def shard_heads(
                    w: mx.array, start: int = start, end: int = end
                ) -> mx.array:
                    return w[start:end]

                attention.embed_q.apply(shard_heads)
                attention.unembed_out.apply(shard_heads)
                attention.num_heads = heads

            mlp = layer.mlp
            if isinstance(mlp, KimiK3SparseMoE):
                self.all_to_sharded_linear_in_place(mlp.switch_mlp.gate_proj)
                self.all_to_sharded_linear_in_place(mlp.switch_mlp.up_proj)
                self.sharded_to_all_linear_in_place(mlp.switch_mlp.down_proj)
                if mlp.shared_experts is not None:
                    self.all_to_sharded_linear_in_place(mlp.shared_experts.gate_proj)
                    self.all_to_sharded_linear_in_place(mlp.shared_experts.up_proj)
                    self.sharded_to_all_linear_in_place(mlp.shared_experts.down_proj)
                mlp.sharding_group = self.group
            else:
                mlp.gate_proj = self.all_to_sharded_linear(mlp.gate_proj)
                mlp.up_proj = self.all_to_sharded_linear(mlp.up_proj)
                mlp.down_proj = self.sharded_to_all_linear(mlp.down_proj)

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
        return model


def pipeline_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: ModelSpec,
) -> Generator[ModelLoadingResponse, None, nn.Module]:
    """Keep the node's layers and let the model pass the hidden state and its completed
    attention-residual blocks to the next stage itself (rank r runs the layers just before
    rank r + 1's): the generic split carries the hidden state alone."""
    assert isinstance(model, KimiK3Model)
    rank, size = model_shard_meta.device_rank, model_shard_meta.world_size
    assert rank == group.rank() and size == group.size()
    model.set_pipeline_stage(
        PipelineStage(
            group=group,
            start=model_shard_meta.start_layer,
            end=model_shard_meta.end_layer,
            previous_rank=rank - 1 if rank > 0 else None,
            next_rank=rank + 1 if rank < size - 1 else None,
            last_rank=size - 1,
        )
    )
    layers = model.layers
    for i, layer in enumerate(layers):
        mx.eval(layer.parameters())
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
    return model
