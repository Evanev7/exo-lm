"""Tensor and pipeline parallelism for Mistral 5 (``mistral_large5``).

Tensor parallelism splits, as vLLM's reference does:
- GDP blocks by heads: wqkv_gate's q, k, v and gate sections, w_decay_beta's decay and beta
  sections, the conv channels, A_log, dt_bias and the output norm's gain; o_proj gathers.
- Attention blocks by query heads. The one KV head, and the indexer, are replicated: every
  rank keeps the K and V rows of the fused qkv_proj and makes the same selection.
- Dense FFNs and the shared expert by their hidden dimension.
- The routed experts by their hidden dimension; their partial sums are added in the latent
  space, before the latent norm (the MoE does it: ``LatentMoE.sharding_group``). The router,
  latent projections and norms are replicated.
Wide-residual parameters, norms, embeddings and the LM head are replicated.
"""

from collections.abc import Generator
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import shard_linear

from exo.engine.models.mistral_large5.model import (
    DecoderLayer,
    GatedDeltaProduct,
    LatentMoE,
    MistralLarge5Model,
    Model,
    SparseMQA,
)
from exo.engine.sharding.blocks import CustomMlxLayer
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.runner_response import ModelLoadingResponse


def _take_output_rows(linear: nn.Module, rows: mx.array) -> None:
    """Keep only these output rows of a Linear or QuantizedLinear (quantization groups run
    along the input, so its scales and biases are cut by the same rows)."""
    for name in ("weight", "scales", "biases", "bias"):
        if name in linear:
            setattr(linear, name, cast(mx.array, linear[name])[rows])


def _rank_range(start: int, size: int, rank: int, n: int) -> mx.array:
    part = size // n
    return mx.arange(start + rank * part, start + (rank + 1) * part)


class MistralLarge5ShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        assert isinstance(model, Model)
        args = model.language_model.args
        self.require_divides(args.num_attention_heads, "attention heads")
        self.require_divides(args.linear_num_key_heads, "GDP heads")
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())
            if isinstance(layer.self_attn, GatedDeltaProduct):
                self._shard_gated_delta_product(layer.self_attn)
            else:
                self._shard_attention(layer.self_attn)

            if isinstance(layer.mlp, LatentMoE):
                moe = layer.mlp
                self.all_to_sharded_linear_in_place(moe.switch_mlp.w1)
                self.sharded_to_all_linear_in_place(moe.switch_mlp.w2)
                moe.sharding_group = self.group
                moe.shared_experts.w1 = self.all_to_sharded_linear(
                    moe.shared_experts.w1
                )
                moe.shared_experts.w2 = self.sharded_to_all_linear(
                    moe.shared_experts.w2
                )
            elif layer.mlp is not None:
                layer.mlp.w1 = self.all_to_sharded_linear(layer.mlp.w1)
                layer.mlp.w2 = self.sharded_to_all_linear(layer.mlp.w2)

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        return model

    def _shard_attention(self, attention: SparseMQA) -> None:
        """This rank's query heads, and the whole (single) KV head."""
        rank, n = self.group.rank(), self.N
        q_size, kv_size = attention.q_size, attention.k_size + attention.v_size
        rows = mx.concatenate(
            [_rank_range(0, q_size, rank, n), mx.arange(q_size, q_size + kv_size)]
        )
        _take_output_rows(attention.qkv_proj, rows)
        attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
        attention.n_heads //= n
        attention.q_size //= n

    def _shard_gated_delta_product(self, gdp: GatedDeltaProduct) -> None:
        rank, n = self.group.rank(), self.N
        q_dim, k_dim, v_dim = gdp.q_dim, gdp.k_dim, gdp.v_dim
        # [q | k | v | gate], each (heads, ...) within its section
        gdp.wqkv_gate = shard_linear(
            gdp.wqkv_gate,
            "all-to-sharded",
            segments=[q_dim, q_dim + k_dim, q_dim + k_dim + v_dim],
            group=self.group,
        )
        # [decay (heads) | beta (heads, householder)]
        gdp.w_decay_beta = shard_linear(
            gdp.w_decay_beta,
            "all-to-sharded",
            segments=[gdp.num_v_heads],
            group=self.group,
        )
        channels = mx.concatenate(
            [
                _rank_range(0, q_dim, rank, n),
                _rank_range(q_dim, k_dim, rank, n),
                _rank_range(q_dim + k_dim, v_dim, rank, n),
            ]
        )
        gdp.conv1d.weight = gdp.conv1d.weight[channels]
        heads = _rank_range(0, gdp.num_v_heads, rank, n)
        gdp.A_log = gdp.A_log[heads]
        gdp.dt_bias = gdp.dt_bias[heads]
        gdp.o_norm.weight = gdp.o_norm.weight[_rank_range(0, gdp.output_dim, rank, n)]
        gdp.o_proj = self.sharded_to_all_linear(gdp.o_proj)
        gdp.set_head_counts(gdp.num_k_heads // n, gdp.num_v_heads // n)
        gdp.conv1d.groups = gdp.conv_dim


def _unwrapped(layer: nn.Module) -> DecoderLayer:
    while isinstance(layer, CustomMlxLayer):
        layer = layer.original_layer
    assert isinstance(layer, DecoderLayer)
    return layer


def fix_pipeline_shard(
    model: nn.Module,
    inner_model_instance: nn.Module,
    layers: list[nn.Module],
    start_layer: int,
    end_layer: int,
) -> None:
    """Point the attention and linear-attention masks at this stage's own layers (None when
    it has none of that kind). A stage whose first sparse block shares an earlier block's
    top-k (``S``) can't run: the selection isn't passed between stages."""
    assert isinstance(inner_model_instance, MistralLarge5Model)
    blocks = [_unwrapped(layer) for layer in layers]
    inner_model_instance.fa_idx = next(
        (i for i, block in enumerate(blocks) if not block.is_linear), None
    )
    inner_model_instance.ssm_idx = next(
        (i for i, block in enumerate(blocks) if block.is_linear), None
    )
    for offset, block in enumerate(blocks):
        if block.index_mode == "F":
            return
        if block.index_mode == "S":
            raise ValueError(
                f"mistral_large5: layer {start_layer + offset} shares the top-k of an "
                f"indexer before this pipeline stage (layers {start_layer}-"
                f"{end_layer - 1}); split the layers elsewhere"
            )
