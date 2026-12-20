from exo.engine.models.family import Architecture, EosRule, ModelClasses, ModelFamily
from exo.engine.models.flint.model import Model as FlintModel
from exo.engine.models.flint.model import ModelArgs as FlintModelArgs
from exo.engine.models.flint.sharding import (
    FlintShardingStrategy,
    fix_pipeline_shard,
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
        EosRule(("recursivesi/flint", "/flint-"), (150001, 150003, 150005, 150018)),
    ),
    architectures=(
        Architecture(
            model_type="flint",
            model_class=FlintModel,
            tensor_parallel=FlintShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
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
