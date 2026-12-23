from mlx_lm.models.gemma4 import Model as Gemma4Model

from exo.engine.models.family import Architecture, EosRule, ModelFamily
from exo.engine.models.gemma.sharding import Gemma4ShardingStrategy, pipeline_parallel
from exo.engine.models.taps import (
    EMBEDDING_SCALE,
    LANGUAGE_MODEL_TAPS,
    Taps,
)

# What a drafter may read of the loaded model (exo.engine.models.taps): Gemma scales its
# embedding
_TAPS: Taps = {
    **LANGUAGE_MODEL_TAPS,
    EMBEDDING_SCALE: lambda m: m.language_model.model.embed_scale,
}

FAMILY = ModelFamily(
    name="gemma",
    # Gemma 3 (gemma3, its text-only gemma3_text, and gemma3n) is here for its EOS tokens
    # alone: mlx-lm's classes run it, with no sharding of exo's.
    model_types=frozenset({"gemma4", "gemma3", "gemma3_text", "gemma3n"}),
    # 1 <eos>, 106 <end_of_turn>, and 50: generation_config.json's eos_token_id
    eos_rules=(EosRule((1, 106, 50)),),
    architectures=(
        Architecture(
            model_type="gemma4",
            taps=_TAPS,
            model_class=Gemma4Model,
            tensor_parallel=Gemma4ShardingStrategy,
            # Refuses a split across ranks (see pipeline_parallel).
            pipeline_parallel=pipeline_parallel,
            # What no one checkpoint has together: the small models' inputs to every
            # layer and last layers that read the keys and values of earlier ones (and are
            # twice as wide), and the large ones' mixture of experts beside the dense MLP
            # and full-attention layers whose values are their keys. A window shorter than
            # a prompt. Split in two by pipeline, the last two layers are not with the
            # layers whose keys and values they read. Threshold: the window of 8 keys from the 9th token on.
            tiny_config={
                "text_config": {
                    "layer_types": [
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "hidden_size": 32,
                    "num_hidden_layers": 6,
                    "intermediate_size": 64,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "num_global_key_value_heads": 2,
                    "head_dim": 8,
                    "global_head_dim": 16,
                    "num_kv_shared_layers": 2,
                    "use_double_wide_mlp": True,
                    "hidden_size_per_layer_input": 8,
                    # No smaller than the vocabulary the tests give it
                    "vocab_size_per_layer_input": 128,
                    "attention_k_eq_v": True,
                    "enable_moe_block": True,
                    "num_experts": 8,
                    "top_k_experts": 2,
                    "moe_intermediate_size": 32,
                    "sliding_window": 8,
                    "max_position_embeddings": 512,
                },
            },
        ),
    ),
)
