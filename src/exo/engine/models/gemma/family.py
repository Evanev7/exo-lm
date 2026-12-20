from mlx_lm.models.gemma4 import Model as Gemma4Model

from exo.engine.models.family import Architecture, EosRule, ModelFamily
from exo.engine.models.gemma.sharding import Gemma4ShardingStrategy, pipeline_parallel

FAMILY = ModelFamily(
    name="gemma",
    model_types=frozenset({"gemma4"}),
    eos_rules=(EosRule(("gemma-4", "gemma-3"), (1, 106, 50)),),
    architectures=(
        Architecture(
            model_type="gemma4",
            model_class=Gemma4Model,
            tensor_parallel=Gemma4ShardingStrategy,
            # Refuses a split across ranks (see pipeline_parallel).
            pipeline_parallel=pipeline_parallel,
        ),
    ),
)
