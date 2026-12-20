from mlx_lm.models.afmoe import Model as AfmoeModel

from exo.engine.models.family import Architecture, ModelFamily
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
            model_class=AfmoeModel,
            tensor_parallel=TrinityShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
        ),
    ),
)
