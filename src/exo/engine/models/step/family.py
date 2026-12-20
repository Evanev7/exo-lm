from mlx_lm.models.step3p5 import Model as Step35Model

from exo.engine.models.family import Architecture, ModelFamily
from exo.engine.models.step.sharding import (
    Step35ShardingStrategy,
    fix_pipeline_shard,
)

FAMILY = ModelFamily(
    name="step",
    model_types=frozenset({"step3p5"}),
    architectures=(
        Architecture(
            model_type="step3p5",
            model_class=Step35Model,
            tensor_parallel=Step35ShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
        ),
    ),
)
