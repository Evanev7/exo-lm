from mlx_lm.models.step3p5 import Model as Step35Model

from exo.engine.models.family import Architecture, ModelFamily
from exo.engine.models.step.sharding import (
    Step35ShardingStrategy,
    fix_pipeline_shard,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

FAMILY = ModelFamily(
    name="step",
    model_types=frozenset({"step3p5"}),
    architectures=(
        Architecture(
            model_type="step3p5",
            taps=DEFAULT_TAPS,
            model_class=Step35Model,
            tensor_parallel=Step35ShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # A dense layer before the mixtures of experts, and sliding-window layers
            # with more heads than the full-attention ones and a window shorter than a
            # prompt. Split in two by pipeline, one half has no sliding-window layer and
            # the other no full-attention layer. Threshold: the window of 8 keys from the 9th token on.
            tiny_config={
                "layer_types": [
                    "full_attention",
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_attention_groups": 2,
                "head_dim": 8,
                "attention_other_setting": {
                    "num_attention_heads": 8,
                    "num_attention_groups": 2,
                },
                "use_head_wise_attn_gate": True,
                "partial_rotary_factors": [0.5, 0.5, 1.0, 1.0],
                "moe_num_experts": 8,
                "moe_top_k": 2,
                "moe_intermediate_size": 32,
                "share_expert_dim": 32,
                "swiglu_limits": [0.0, 0.0, 7.0, 7.0],
                "swiglu_limits_shared": [0.0, 0.0, 7.0, 7.0],
                "sliding_window": 8,
                "max_position_embeddings": 512,
            },
        ),
    ),
)
