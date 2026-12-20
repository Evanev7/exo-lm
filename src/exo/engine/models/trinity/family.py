from mlx_lm.models.afmoe import Model as AfmoeModel

from exo.engine.models.family import Architecture, ModelFamily
from exo.engine.models.trinity.sharding import (
    TrinityShardingStrategy,
    fix_pipeline_shard,
)
from exo.engine.models.trinity.spec import SPEC

# The chat template is ChatML and says nothing of thinking. Tool calls are a JSON object in
# <tool_call>…</tool_call>, which mlx-lm's default tool parser reads.
FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        Architecture(
            model_type="afmoe",
            model_class=AfmoeModel,
            tensor_parallel=TrinityShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
        ),
    ),
)
