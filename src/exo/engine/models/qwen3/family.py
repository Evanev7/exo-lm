from pathlib import Path

from mlx import nn
from mlx_lm.models.qwen3 import Model as Qwen3Model
from mlx_lm.models.qwen3_5 import Model as Qwen3_5TextModel
from mlx_lm.models.qwen3_5_moe import Model as Qwen3_5MoeModel
from mlx_lm.models.qwen3_moe import Model as Qwen3MoeModel
from mlx_lm.models.qwen3_next import Model as Qwen3NextModel
from mlx_lm.models.qwen3_vl import Model as Qwen3VLModel

from exo.engine.models.family import Architecture, EosRule, ModelClasses, ModelFamily
from exo.engine.models.qwen3.qwen4_exp import Model as Qwen4ExpModel
from exo.engine.models.qwen3.qwen4_exp import (
    ModelArgs as Qwen4ExpModelArgs,
)
from exo.engine.models.qwen3.reasoning import HOOK as REASONING_EFFORT_HOOK
from exo.engine.models.qwen3.sharding import (
    Qwen4ExpShardingStrategy,
    QwenShardingStrategy,
    fix_pipeline_shard,
    fix_qwen4_exp_pipeline_shard,
)


def _attach_ngram_table(model: nn.Module, model_path: Path) -> None:
    assert isinstance(model, Qwen4ExpModel)
    model.attach_ngram_table(model_path)


FAMILY = ModelFamily(
    name="qwen3",
    model_types=frozenset(
        {
            "qwen3",
            "qwen3_moe",
            "qwen3_next",
            "qwen3_vl",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4_exp",
        }
    ),
    eos_rules=(
        # For Qwen3.5 / Qwen3.6 / Qwen3.8: 248046 (<|im_end|>), 248044 (<|endoftext|>)
        EosRule(
            ("qwen3.5", "qwen-3.5", "qwen3.6", "qwen-3.6", "qwen3.8", "qwen-3.8"),
            (248046, 248044),
        ),
    ),
    architectures=(
        Architecture(
            model_type="qwen3",
            model_class=Qwen3Model,
            tensor_parallel=QwenShardingStrategy,
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": True,
            },
        ),
        Architecture(
            model_type="qwen3_moe",
            model_class=Qwen3MoeModel,
            tensor_parallel=QwenShardingStrategy,
            pipeline_layer_count="num_hidden_layers",
            # A dense layer before the mixtures of experts
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [0],
                "norm_topk_prob": True,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": False,
            },
        ),
        # The hybrid (Gated DeltaNet + full attention) models.
        Architecture(
            model_type="qwen3_next",
            model_class=Qwen3NextModel,
            tensor_parallel=QwenShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # Three Gated DeltaNet layers, then one of full attention: split in two by
            # pipeline, the first half has no attention layer for the model to build its
            # mask from. A dense layer before the mixtures of experts.
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "full_attention_interval": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "norm_topk_prob": True,
                "mlp_only_layers": [0],
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        ),
        Architecture(
            model_type="qwen3_5",
            model_class=Qwen3_5TextModel,
            tensor_parallel=QwenShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # As qwen3_next's, with dense layers throughout
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "full_attention_interval": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
            },
        ),
        Architecture(
            model_type="qwen3_5_moe",
            model_class=Qwen3_5MoeModel,
            tensor_parallel=QwenShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # As qwen3_5's, with a mixture of experts in every layer
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "full_attention_interval": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "norm_topk_prob": True,
            },
        ),
        Architecture(
            model_type="qwen3_vl",
            model_class=Qwen3VLModel,
            tensor_parallel=QwenShardingStrategy,
            # The text model is qwen3's; no vision tower is loaded
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": True,
            },
        ),
        # Qwen3.8-Flash-Next
        Architecture(
            model_type="qwen4_exp",
            model_class=Qwen4ExpModel,
            tensor_parallel=Qwen4ExpShardingStrategy,
            fix_pipeline_shard=fix_qwen4_exp_pipeline_shard,
            # Three Gated DeltaNet layers, then one of full attention whose indexer keeps
            # fewer blocks of keys than a prompt has: split in two by pipeline, the first
            # half has no attention layer. No layer has the hashed n-gram embedding: its
            # table is read from files a tiny checkpoint does not have.
            tiny_config={
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "full_attention_interval": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                    "linear_conv_kernel_dim": 4,
                    "num_experts": 8,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                    "hc_count": 4,
                    "hc_lowrank": 8,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 8,
                    "indexer_budget": 16,
                    "indexer_compress_ratio": 4,
                    "ple_layer_ids": [],
                    "max_position_embeddings": 512,
                },
            },
            # The n-gram table is read from the checkpoint files while running
            post_load=_attach_ngram_table,
        ),
    ),
    # mlx-lm has no qwen4_exp: the model is in this folder's qwen4_exp.py
    model_classes=(
        ModelClasses(
            model_type="qwen4_exp",
            model_class=Qwen4ExpModel,
            model_args_class=Qwen4ExpModelArgs,
        ),
    ),
    # Qwen3.8's template rejects reasoning_effort values other than xhigh/medium/low
    reasoning_effort_hook=REASONING_EFFORT_HOOK,
)
