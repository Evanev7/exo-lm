from exo.engine.models.family import Architecture, EosRule, ModelClasses, ModelFamily
from exo.engine.models.flint.model import Model as FlintModel
from exo.engine.models.flint.model import ModelArgs as FlintModelArgs
from exo.engine.models.flint.sharding import (
    FlintShardingStrategy,
    fix_pipeline_shard,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

# Tool calls (<tool_call>name<arg_key>..</arg_key><arg_value>..</arg_value></tool_call>) go
# through mlx-lm's glm47 parser, which mlx-lm picks from the chat template.
FAMILY = ModelFamily(
    name="flint",
    model_types=frozenset({"flint"}),
    eos_rules=(
        # 150001 <|end_of_text|>, 150003 <|user|>, 150005 <|observation|>,
        # 150018 <|developer|>: config.json's eos_token_id. Flint ends a turn by starting
        # the next one, and its tokenizer config names only <|end_of_text|>.
        EosRule((150001, 150003, 150005, 150018)),
    ),
    architectures=(
        Architecture(
            model_type="flint",
            taps=DEFAULT_TAPS,
            model_class=FlintModel,
            tensor_parallel=FlintShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # A dense layer before the mixtures of experts, and a window shorter than a
            # prompt. Split in two by pipeline, one half has no sliding-window layer and
            # the other no full-attention layer. Threshold: the window of 8 keys from the 9th token on.
            tiny_config={
                "layer_types": [
                    "full_attention",
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
                "mlp_only_layers": [0],
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "sliding_window": 8,
                "rms_norm_eps": 1e-5,
            },
        ),
    ),
    # mlx-lm's Flint with its RMSNorms computed as the reference does (model.py).
    model_classes=(
        ModelClasses(
            model_type="flint",
            model_class=FlintModel,
            model_args_class=FlintModelArgs,
        ),
    ),
)
