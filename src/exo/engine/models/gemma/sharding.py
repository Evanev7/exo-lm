from collections.abc import Generator
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import sum_gradients
from mlx_lm.models.gemma4 import Model as Gemma4Model

from exo.engine.sharding.blocks import CustomMlxLayer, replace_layer
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.model import ModelSpec
from exo.types.runner_response import ModelLoadingResponse


class WrappedGemma4Experts(CustomMlxLayer):
    def __init__(self, layer: nn.Module):
        super().__init__(layer)
        self.sharding_group: mx.distributed.Group | None = None

    def __call__(
        self, x: mx.array, top_k_indices: mx.array, top_k_weights: mx.array
    ) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        y: mx.array = self.original_layer(x, top_k_indices, top_k_weights)
        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        return y


class Gemma4ShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(Gemma4Model, model)
        layers = model.language_model.model.layers
        total = len(layers)
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            self.require_divides(attn.n_heads, "attention heads")
            self.require_divides(attn.n_kv_heads, "KV heads")
            mx.eval(layer.parameters())

            attn.q_proj = self.all_to_sharded_linear(attn.q_proj)
            has_kv: bool = cast(bool, attn.has_kv)
            if has_kv:
                attn.k_proj = self.all_to_sharded_linear(attn.k_proj)
                if not attn.use_k_eq_v:
                    attn.v_proj = self.all_to_sharded_linear(attn.v_proj)
            attn.o_proj = self.sharded_to_all_linear(attn.o_proj)
            attn.n_heads //= self.N
            attn.n_kv_heads //= self.N

            layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
            layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)
            layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)

            if layer.enable_moe:
                self.all_to_sharded_linear_in_place(layer.experts.switch_glu.gate_proj)
                self.sharded_to_all_linear_in_place(layer.experts.switch_glu.down_proj)
                self.all_to_sharded_linear_in_place(layer.experts.switch_glu.up_proj)
                sharded = replace_layer(
                    layer, "experts", WrappedGemma4Experts(layer.experts)
                )
                sharded.sharding_group = self.group

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        return model


def pipeline_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: ModelSpec,
) -> Generator[ModelLoadingResponse, None, nn.Module]:
    """Gemma 4 runs on one rank, or across several with tensor parallelism only.

    mlx-lm's Gemma 4 reads its whole-model layer list where a stage needs its own: the
    cache types (``make_cache`` follows ``args.layer_types``), the per-layer inputs of
    E2B/E4B (indexed by the position in ``layers``) and the KV-shared layers (which read
    an earlier layer's keys, on another stage). A stage would run with the wrong cache or
    inputs, so a split across ranks is refused. On one rank the model is whole and only
    its layers are evaluated."""
    if model_shard_meta.world_size > 1:
        raise ValueError(
            "Pipeline parallelism is not supported for Gemma 4; use tensor "
            "parallelism instead."
        )
    layers = cast(Gemma4Model, model).layers
    for i, layer in enumerate(layers):
        mx.eval(layer)
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
    return model
