from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
)
from exo.engine.models.nemotron_h import omni
from exo.engine.models.nemotron_h.model import Model as NemotronHModel
from exo.engine.models.nemotron_h.model import (
    ModelArgs as NemotronHModelArgs,
)
from exo.engine.models.nemotron_h.sharding import (
    NemotronHShardingStrategy,
    fix_pipeline_shard,
)

FAMILY = ModelFamily(
    name="nemotron_h",
    model_types=frozenset({"nemotron_h", "nemotron_h_omni"}),
    architectures=(
        Architecture(
            model_type="nemotron_h",
            model_class=NemotronHModel,
            tensor_parallel=NemotronHShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
        ),
    ),
    model_classes=(
        # mlx-lm's model with the router logits in float32 (model.py in this folder)
        ModelClasses(
            model_type="nemotron_h",
            model_class=NemotronHModel,
            model_args_class=NemotronHModelArgs,
        ),
        # mlx-lm has no nemotron_h_omni: the language model of the Omni checkpoints
        # (omni.py). Its class subclasses the one above, so it shards like it.
        ModelClasses(
            model_type="nemotron_h_omni",
            model_class=omni.Model,
            model_args_class=omni.ModelArgs,
        ),
    ),
)
