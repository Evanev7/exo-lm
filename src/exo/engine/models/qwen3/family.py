from pathlib import Path

from mlx import nn
from mlx_lm.models.qwen3 import Model as Qwen3Model
from mlx_lm.models.qwen3_moe import Model as Qwen3MoeModel
from mlx_lm.models.qwen3_vl import Model as Qwen3VLModel

from exo.engine.models.family import (
    Architecture,
    EosRule,
    Media,
    ModelClasses,
    ModelFamily,
    TokenizerLoader,
)
from exo.engine.models.qwen3 import tokenizer
from exo.engine.models.qwen3.images import load_images, make_tower
from exo.engine.models.qwen3.qwen3_5 import Model as Qwen3_5TextModel
from exo.engine.models.qwen3.qwen3_5 import ModelArgs as Qwen3_5ModelArgs
from exo.engine.models.qwen3.qwen3_5 import MoeModel as Qwen3_5MoeModel
from exo.engine.models.qwen3.qwen3_5 import MoeModelArgs as Qwen3_5MoeModelArgs
from exo.engine.models.qwen3.qwen3_next import Model as Qwen3NextModel
from exo.engine.models.qwen3.qwen3_next import ModelArgs as Qwen3NextModelArgs
from exo.engine.models.qwen3.qwen4_exp import Model as Qwen4ExpModel
from exo.engine.models.qwen3.qwen4_exp import (
    ModelArgs as Qwen4ExpModelArgs,
)
from exo.engine.models.qwen3.qwen4_moe import Model as Qwen4MoeModel
from exo.engine.models.qwen3.qwen4_moe import ModelArgs as Qwen4MoeModelArgs
from exo.engine.models.qwen3.reasoning import QWEN3_8_HOOK, QWEN4_HOOK
from exo.engine.models.qwen3.sharding import (
    Qwen4ExpShardingStrategy,
    QwenShardingStrategy,
    fix_pipeline_shard,
    fix_qwen4_exp_pipeline_shard,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
    LANGUAGE_MODEL_TAPS,
)


def _attach_ngram_table(model: nn.Module, model_path: Path) -> None:
    # Qwen4MoeModel is a Qwen4ExpModel
    assert isinstance(model, Qwen4ExpModel)
    model.attach_ngram_table(model_path)


# The one tower of Qwen3.5 to Qwen4 (vision.py)
_IMAGES = Media(
    load=load_images,
    tower=make_tower,
    # An image is resized to between 2 by 2 and 8 by 8 tokens' worth of pixels
    tiny_preprocessor={
        "size": {"shortest_edge": 16 * 16, "longest_edge": 64 * 64},
        "patch_size": 4,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
    },
)
# What a tiny_config that takes images has beside its text_config. Patches of 4 pixels,
# merged two by two: a token is 8 pixels by 8. The placeholder is <|unknown|> of
# tests/tiny.py's vocabulary, which no text there has. The text model's attention heads, of
# 64, rotate 16 features, 8 frequencies: 3 of them turn with an image's rows and 2 with its
# columns. A head of 8 has one frequency, which turns with neither.
_TINY_IMAGES: dict[str, object] = {
    "image_token_id": 97,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 2,
        "hidden_size": 32,
        "in_channels": 3,
        "intermediate_size": 48,
        "num_heads": 4,
        "num_position_embeddings": 25,
        "out_hidden_size": 32,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
}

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
            "qwen4_moe",
        }
    ),
    eos_rules=(
        # For Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen4: 248046 (<|im_end|>), 248044
        # (<|endoftext|>). Qwen4-35B-A3B's tokenizer ends on <|im_end|> alone;
        # generation_config.json lists both.
        EosRule(
            (248046, 248044),
            frozenset({"qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe"}),
        ),
    ),
    architectures=(
        Architecture(
            model_type="qwen3",
            taps=DEFAULT_TAPS,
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
            taps=DEFAULT_TAPS,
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
            taps=DEFAULT_TAPS,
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
                # Heads of 32, not 8, in every Gated DeltaNet tiny config of this family:
                # mlx-lm takes its Metal gated-delta kernel only from a key head of 32, and
                # with heads of 8 the tests on a GPU ran its ops instead
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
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
            taps=LANGUAGE_MODEL_TAPS,
            model_class=Qwen3_5TextModel,
            tensor_parallel=QwenShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            media=_IMAGES,
            # As qwen3_next's, with dense layers throughout
            tiny_config={
                **_TINY_IMAGES,
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "full_attention_interval": 4,
                    "intermediate_size": 64,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "max_position_embeddings": 512,
                    "rms_norm_eps": 1e-6,
                },
            },
        ),
        Architecture(
            model_type="qwen3_5_moe",
            taps=LANGUAGE_MODEL_TAPS,
            model_class=Qwen3_5MoeModel,
            tensor_parallel=QwenShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            media=_IMAGES,
            # As qwen3_5's, with a mixture of experts in every layer
            tiny_config={
                **_TINY_IMAGES,
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "full_attention_interval": 4,
                    "intermediate_size": 64,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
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
            },
        ),
        Architecture(
            model_type="qwen3_vl",
            taps=LANGUAGE_MODEL_TAPS,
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
            media=_IMAGES,
            # Three Gated DeltaNet layers, then one of full attention whose indexer keeps
            # fewer blocks of keys than a prompt has: split in two by pipeline, the first
            # half has no attention layer. The second and third have the hashed n-gram
            # embedding, one in each half. Its tables (4 heads of 131 to 167 rows, padded
            # to 640, of 8 columns: 20 KB a layer) are saved in the checkpoint, and read
            # from its files as a real one's are. The n-gram context starts again after
            # eos_token_id: <|im_end|> of tests/tiny.py's vocabulary, which the model's
            # has (the tokenizer's own end of sequence is past it), so prompts reset it.
            # Thresholds: a whole bigram from the 2nd token on, a whole trigram from the
            # 3rd; the n-gram short convolution's 4 taps, 3 tokens apart, from the 10th;
            # the indexer's 16 keys, in blocks of 4, are a choice from the 20th.
            tiny_config={
                **_TINY_IMAGES,
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "full_attention_interval": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "num_experts": 8,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                    "hc_count": 4,
                    "hc_lowrank": 8,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 32,
                    "indexer_budget": 16,
                    "indexer_compress_ratio": 4,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 128,
                    "ple_layer_ids": [2, 3],
                    "eos_token_id": 99,
                    # A quarter of each head, which fits the indexer's: transformers, which
                    # reads the config for the tokenizer, takes all of it unless told
                    "rope_parameters": {
                        "mrope_interleaved": True,
                        "mrope_section": [11, 11, 10],
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000,
                        "rope_type": "default",
                    },
                    "max_position_embeddings": 512,
                },
            },
            # The n-gram table is read from the checkpoint files while running
            post_load=_attach_ngram_table,
        ),
        # Qwen4-35B-A3B: qwen4_exp's model (qwen4_moe.py), at other sizes
        Architecture(
            model_type="qwen4_moe",
            model_class=Qwen4MoeModel,
            tensor_parallel=Qwen4ExpShardingStrategy,
            fix_pipeline_shard=fix_qwen4_exp_pipeline_shard,
            media=_IMAGES,
            # As qwen4_exp's, at Qwen4-35B-A3B's ratios: 8 query heads to 2 KV heads,
            # twice the Gated DeltaNet value heads to key heads, equal routed and shared
            # expert widths, an indexer head half the attention head, a quarter of each
            # head rotated. The config carries the release's rope_parameters (with the
            # mrope fields only an image's tokens use) and MTP fields (MTP is not loaded).
            # The hashed n-gram embedding and its thresholds are qwen4_exp's.
            tiny_config={
                **_TINY_IMAGES,
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                    "full_attention_interval": 4,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "num_experts": 8,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 8,
                    "shared_expert_intermediate_size": 8,
                    "output_gate_type": "sigmoid",
                    "hc_count": 4,
                    "hc_lowrank": 4,
                    "indexer_n_heads": 4,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 32,
                    "indexer_budget": 16,
                    "indexer_compress_ratio": 4,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 128,
                    "ple_layer_ids": [2, 3],
                    "eos_token_id": 99,
                    "rope_parameters": {
                        "mrope_interleaved": True,
                        "mrope_section": [11, 11, 10],
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000,
                        "rope_type": "default",
                    },
                    "mtp_num_hidden_layers": 1,
                    "rms_norm_eps": 1e-6,
                    "tie_word_embeddings": False,
                    "max_position_embeddings": 512,
                },
                "tie_word_embeddings": False,
            },
            post_load=_attach_ngram_table,
        ),
    ),
    # qwen3_next is mlx-lm's with this folder's Gated DeltaNet (qwen3_next.py).
    # qwen3_5 and qwen3_5_moe are mlx-lm's with positions that are given to them, in this
    # folder's qwen3_5.py. mlx-lm has no qwen4_exp or qwen4_moe: the model is in qwen4_exp.py
    model_classes=(
        ModelClasses(
            model_type="qwen3_next",
            model_class=Qwen3NextModel,
            model_args_class=Qwen3NextModelArgs,
        ),
        ModelClasses(
            model_type="qwen3_5",
            model_class=Qwen3_5TextModel,
            model_args_class=Qwen3_5ModelArgs,
        ),
        ModelClasses(
            model_type="qwen3_5_moe",
            model_class=Qwen3_5MoeModel,
            model_args_class=Qwen3_5MoeModelArgs,
        ),
        ModelClasses(
            model_type="qwen4_exp",
            model_class=Qwen4ExpModel,
            model_args_class=Qwen4ExpModelArgs,
        ),
        ModelClasses(
            model_type="qwen4_moe",
            model_class=Qwen4MoeModel,
            model_args_class=Qwen4MoeModelArgs,
        ),
    ),
    # Qwen3.8's template rejects reasoning_effort values other than xhigh/medium/low,
    # Qwen4's other than xhigh/high/low/off
    reasoning_effort_hooks=(QWEN3_8_HOOK, QWEN4_HOOK),
    # Qwen4's Hugging Face tokenizer, in tokenizer-compat/ in the official checkpoint,
    # rather than its remote-code one
    tokenizer_loader=TokenizerLoader(
        load=tokenizer.load_tokenizer, model_types=frozenset({"qwen4_moe"})
    ),
)
