from exo.engine.models.family import (
    AddedEosTokens,
    Architecture,
    ModelClasses,
    ModelFamily,
    TokenizerLoader,
)
from exo.engine.models.mimo import tokenizer
from exo.engine.models.mimo.model import Model as MiMoV2Model
from exo.engine.models.mimo.model import ModelArgs as MiMoV2ModelArgs
from exo.engine.models.mimo.sharding import MiMoV2ShardingStrategy

# exo's mlx-lm has no mimo_v2 model: model.py is a port of the checkpoint's remote code.
# MiMo-V2-Flash (mimo_v2_flash) is the same text model with q, k and v stored apart, and
# loads with it too, in place of mlx-lm's mimo_v2_flash.py.
# Pipeline parallelism needs no fixup: the model builds each kind of layer's mask from the
# first such layer the node runs.
# The tokenizer's eos_token is <|im_end|> (151645). generation_config.json also stops at
# <|endoftext|> (151643) and <|mimo_audio_eod|> (151672, V2.6 only): added where the
# tokenizer has them.
FAMILY = ModelFamily(
    name="mimo",
    model_types=frozenset({"mimo_v2", "mimo_v2_flash"}),
    added_eos_tokens=(
        AddedEosTokens(
            ("mimo-v2",),
            ((151643, "<|endoftext|>"), (151672, "<|mimo_audio_eod|>")),
        ),
    ),
    architectures=(
        Architecture(
            model_type="mimo_v2",
            model_class=MiMoV2Model,
            tensor_parallel=MiMoV2ShardingStrategy,
            # A dense layer, then mixtures of experts; one full-attention layer, then
            # sliding-window layers with sinks whose window the prompt outruns, and whose
            # KV heads and value heads differ from the full layer's. Split in two by
            # pipeline, the second half has no full-attention layer. The fused-qkv layout
            # is V2.6's config: the tiny checkpoint, as the MLX conversions, has q, k and
            # v apart. Threshold: the window of 8 keys from the 9th token on (sliding_window; the model does
            # not read sliding_window_size).
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "moe_intermediate_size": 16,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 12,
                "v_head_dim": 8,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 4,
                "swa_head_dim": 12,
                "swa_v_head_dim": 8,
                "hybrid_layer_pattern": [0, 1, 1, 1],
                "moe_layer_freq": [0, 1, 1, 1],
                "sliding_window": 8,
                "sliding_window_size": 8,
                "add_full_attention_sink_bias": False,
                "add_swa_attention_sink_bias": True,
                "attention_value_scale": 0.707,
                "attention_projection_layout": "fused_qkv",
                "partial_rotary_factor": 0.334,
                "rope_parameters": {
                    "partial_rotary_factor": 0.334,
                    "rope_theta": 10000000.0,
                    "rope_type": "default",
                    "type": "default",
                },
                "rope_theta": 10000000.0,
                "swa_rope_theta": 10000.0,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": True,
                "topk_method": "noaux_tc",
                "scoring_func": "sigmoid",
                "layernorm_epsilon": 1e-6,
                "max_position_embeddings": 512,
                "tie_word_embeddings": False,
            },
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="mimo_v2",
            model_class=MiMoV2Model,
            model_args_class=MiMoV2ModelArgs,
        ),
        ModelClasses(
            model_type="mimo_v2_flash",
            model_class=MiMoV2Model,
            model_args_class=MiMoV2ModelArgs,
        ),
    ),
    tokenizer_loader=TokenizerLoader(
        applies_to=tokenizer.applies_to, load=tokenizer.load_tokenizer
    ),
)
