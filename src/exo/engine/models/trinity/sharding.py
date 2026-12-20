from collections.abc import Generator
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx_lm.models.afmoe import MLP, AfmoeModel
from mlx_lm.models.afmoe import Model as AfmoeCausalModel
from mlx_lm.models.switch_layers import SwitchGLU

from exo.engine.sharding.blocks import ShardedMoE, replace_layer
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.runner_response import ModelLoadingResponse


class TrinityShardingStrategy(TensorParallelShardingStrategy):
    """Splits the attention heads together with their output gate, the dense MLPs of the
    first layers, and every routed expert and the shared expert along their intermediate
    dimension."""

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(AfmoeCausalModel, model)
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            self.require_divides(layer.self_attn.n_heads, "attention heads")
            self.require_divides(layer.self_attn.n_kv_heads, "KV heads")
            mx.eval(layer.parameters())

            # Each rank keeps a contiguous block of query heads and the KV heads they read.
            # The output is gated per dimension before o_proj (sigmoid(gate_proj(x))), so
            # the gate's rows go with the heads whose output they scale.
            attention = layer.self_attn
            attention.q_proj = self.all_to_sharded_linear(attention.q_proj)
            attention.k_proj = self.all_to_sharded_linear(attention.k_proj)
            attention.v_proj = self.all_to_sharded_linear(attention.v_proj)
            attention.gate_proj = self.all_to_sharded_linear(attention.gate_proj)
            attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
            attention.n_heads //= self.N
            attention.n_kv_heads //= self.N

            if isinstance(layer.mlp, MLP):
                layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
                layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
                layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)
            else:
                # The router and the expert bias stay whole on every rank, so every rank
                # picks the same experts and weighs them the same. The routed experts are
                # split along their intermediate dimension, and so is the shared expert;
                # the weighting and the sum of the two are linear, so one all-reduce of the
                # block's output completes it.
                moe = layer.mlp
                # In place, without an all-reduce of their own: ShardedMoE's covers both
                parts: list[SwitchGLU | MLP] = [moe.experts]
                if moe.args.num_shared_experts > 0:
                    parts.append(moe.shared_experts)
                for experts in parts:
                    self.all_to_sharded_linear_in_place(experts.gate_proj)
                    self.sharded_to_all_linear_in_place(experts.down_proj)
                    self.all_to_sharded_linear_in_place(experts.up_proj)
                sharded = replace_layer(layer, "mlp", ShardedMoE(moe))
                sharded.sharding_group = self.group

            mx.eval(layer)
            mx.clear_cache()

            yield ModelLoadingResponse(layers_loaded=i, total=total)
        return model


def fix_pipeline_shard(
    model: nn.Module,
    inner_model_instance: nn.Module,
    layers: list[nn.Module],
    start_layer: int,
    end_layer: int,
) -> None:
    """Trinity builds its full-attention and sliding-window masks from the cache entries of
    the first layer of each kind, found in the whole model's layer list. Find them in the
    shard's layers instead.

    A shard without a full-attention layer never uses the full-attention mask, so it is
    built from the first sliding layer's entry (mlx-lm indexes the cache with it
    unconditionally). A shard without a sliding layer gets ``swa_idx = None``, which
    mlx-lm already handles."""
    if isinstance(inner_model_instance, AfmoeModel):
        sliding = [cast(bool, getattr(layer, "use_sliding")) for layer in layers]  # noqa: B009
        swa_idx = sliding.index(True) if True in sliding else None
        fa_idx = sliding.index(False) if False in sliding else swa_idx
        assert fa_idx is not None
        inner_model_instance.swa_idx = swa_idx
        inner_model_instance.fa_idx = fa_idx
