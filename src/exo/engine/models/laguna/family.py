from mlx_lm.models.laguna import Model as LagunaModel

from exo.engine.models.family import Architecture, EosRule, ModelFamily
from exo.engine.models.laguna.sharding import (
    LagunaShardingStrategy,
    fix_pipeline_shard,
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
        EosRule(("/laguna-",), (2, 24)),
    ),
    architectures=(
        Architecture(
            model_type="laguna",
            model_class=LagunaModel,
            tensor_parallel=LagunaShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            exact_think_tags=True,
        ),
    ),
)
