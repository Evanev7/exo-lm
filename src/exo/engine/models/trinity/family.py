from mlx_lm.models.afmoe import Model as AfmoeModel

from exo.engine.models.family import Architecture, ModelFamily
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)
from exo.engine.models.trinity.sharding import (
    TrinityShardingStrategy,
    fix_pipeline_shard,
)

# The chat template is ChatML and says nothing of thinking. Tool calls are a JSON object in
# <tool_call>…</tool_call>, which mlx-lm's default tool parser reads.
FAMILY = ModelFamily(
    name="trinity",
    model_types=frozenset({"afmoe"}),
    architectures=(
        Architecture(
            model_type="afmoe",
            taps=DEFAULT_TAPS,
            model_class=AfmoeModel,
            tensor_parallel=TrinityShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # One dense layer before the mixtures of experts, and a window shorter than a
            # prompt. Split in two by pipeline, one half has no sliding-window layer and the
            # other no full-attention layer, and the first sliding layer is not among the
            # first half's: what fix_pipeline_shard is for. Threshold: the window of 8 keys from the 9th token on.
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
                "moe_intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 512,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "num_dense_layers": 1,
                "sliding_window": 8,
            },
        ),
    ),
)
