from mlx_lm.models.laguna import Model as LagunaModel

from exo.engine.models.family import Architecture, EosRule, ModelFamily
from exo.engine.models.laguna.sharding import (
    LagunaShardingStrategy,
    fix_pipeline_shard,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

# Tool calls (<tool_call>name<arg_key>..</arg_key><arg_value>..</arg_value></tool_call>) go
# through mlx-lm's glm47 parser, which mlx-lm picks from the chat template. Reasoning is
# <think>…</think>, which the generic thinking parser handles.
#
# With thinking off, the template closes each assistant turn's (empty) reasoning with a
# bare </think> that is never opened: `<assistant></think>answer`. That is the format the
# model was trained on, so exo must not put a <think> before it.
FAMILY = ModelFamily(
    name="laguna",
    model_types=frozenset({"laguna"}),
    eos_rules=(
        # 2 〈|EOS|〉, 24 </assistant>: config.json's eos_token_id. Laguna ends a turn with
        # </assistant>, and its tokenizer config names only 〈|EOS|〉.
        EosRule((2, 24)),
    ),
    architectures=(
        Architecture(
            model_type="laguna",
            taps=DEFAULT_TAPS,
            model_class=LagunaModel,
            tensor_parallel=LagunaShardingStrategy,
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
                "num_attention_heads_per_layer": [4, 4, 8, 8],
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "gating": True,
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 0.5,
                    },
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0,
                    },
                },
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "moe_routed_scaling_factor": 2.5,
                "sliding_window": 8,
                "max_position_embeddings": 512,
            },
            exact_think_tags=True,
        ),
    ),
)
