from mlx_lm.models.gpt_oss import Model as GptOssModel

from exo.engine.models.family import (
    Architecture,
    EosRule,
    ModelFamily,
    OutputParser,
    TemplateMessagesHook,
)
from exo.engine.models.gpt_oss import prompt
from exo.engine.models.gpt_oss.parser import parse_gpt_oss
from exo.engine.models.gpt_oss.sharding import (
    GptOssShardingStrategy,
    fix_pipeline_shard,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

FAMILY = ModelFamily(
    name="gpt_oss",
    model_types=frozenset({"gpt_oss"}),
    # 200002 <|return|>, 200012 <|call|>
    eos_rules=(EosRule((200002, 200012)),),
    architectures=(
        Architecture(
            model_type="gpt_oss",
            taps=DEFAULT_TAPS,
            model_class=GptOssModel,
            tensor_parallel=GptOssShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # A window shorter than a prompt. Split in two by pipeline, one half has no
            # full-attention layer and the other no sliding-window layer. Threshold: the window of 8 keys from the 9th token on.
            tiny_config={
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "full_attention",
                ],
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "sliding_window": 8,
            },
            # Harmony carries reasoning and tool calls in its own channels.
            output_parser=OutputParser(
                parse=parse_gpt_oss, after_thinking_parser=False
            ),
        ),
    ),
    template_messages_hooks=(
        TemplateMessagesHook(
            applies_to=prompt.applies_to, prepare=prompt.prepare_template_messages
        ),
    ),
)
