from exo.engine.models.deepseek_v4 import prompt
from exo.engine.models.deepseek_v4.model import Model as DeepseekV4Model
from exo.engine.models.deepseek_v4.model import (
    ModelArgs as DeepseekV4ModelArgs,
)
from exo.engine.models.deepseek_v4.parser import parse_deepseek_v4
from exo.engine.models.deepseek_v4.sharding import (
    DeepseekV4ShardingStrategy,
)
from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
    PromptEncoder,
)

FAMILY = ModelFamily(
    name="deepseek_v4",
    model_types=frozenset({"deepseek_v4"}),
    architectures=(
        Architecture(
            model_type="deepseek_v4",
            model_class=DeepseekV4Model,
            tensor_parallel=DeepseekV4ShardingStrategy,
            output_parser=OutputParser(
                parse=parse_deepseek_v4, after_thinking_parser=True
            ),
        ),
    ),
    # mlx-lm has no deepseek_v4: the model is in this folder's model.py
    model_classes=(
        ModelClasses(
            model_type="deepseek_v4",
            model_class=DeepseekV4Model,
            model_args_class=DeepseekV4ModelArgs,
        ),
    ),
    prompt_encoder=PromptEncoder(
        applies_to=prompt.applies_to,
        encode=prompt.encode_prompt,
        model_types=frozenset({"deepseek_v4"}),
        # Chat mode and earlier turns end the assistant prefix with a bare `</think>`.
        exact_think_tags=True,
    ),
)
