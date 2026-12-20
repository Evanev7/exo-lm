from exo.engine.models.family import (
    Architecture,
    EosRule,
    ModelClasses,
    ModelFamily,
    OutputParser,
    TemplateMessagesHook,
)
from exo.engine.models.inkling import reasoning
from exo.engine.models.inkling.model import Model as InklingModel
from exo.engine.models.inkling.model import ModelArgs as InklingModelArgs
from exo.engine.models.inkling.parser import parse_inkling
from exo.engine.models.inkling.sharding import InklingShardingStrategy
from exo.types.text_generation import TextGenerationTaskParams


def _is_inkling(normalized_model_id: str) -> bool:
    return "inkling" in normalized_model_id


def _is_inkling_task(task_params: TextGenerationTaskParams) -> bool:
    return "inkling" in task_params.model.lower()


def _keep_messages(_messages: list[dict[str, object]]) -> None:
    return None


FAMILY = ModelFamily(
    name="inkling",
    model_types=frozenset({"inkling_mm_model"}),
    eos_rules=(
        # 200006 <|content_model_end_sampling|>: config.json's eos_token_id, which the
        # chat template writes after every assistant turn. The tokenizer config names no
        # EOS token at all.
        EosRule(("inkling",), (200006,)),
    ),
    architectures=(
        Architecture(
            model_type="inkling_mm_model",
            model_class=InklingModel,
            tensor_parallel=InklingShardingStrategy,
            # Its reasoning, answers and tool calls are messages marked by special tokens
            # (parser.py); the generic thinking-tag and tool-call parsers don't apply.
            output_parser=OutputParser(
                parse=parse_inkling,
                after_thinking_parser=False,
                applies_to_model_id=_is_inkling,
            ),
        ),
    ),
    # mlx-lm has no Inkling: the text model is in this folder's model.py. A pipeline
    # shard builds its attention masks from its own layers, so it needs no fixup.
    model_classes=(
        ModelClasses(
            model_type="inkling_mm_model",
            model_class=InklingModel,
            model_args_class=InklingModelArgs,
        ),
    ),
    # An assistant prefill continues a text message: the template opens one with
    # <|message_model|><|content_text|>, and exo's generation prompt ends after the first.
    template_messages_hook=TemplateMessagesHook(
        applies_to=_is_inkling_task,
        prepare=_keep_messages,
        prefill_prefix="<|content_text|>",
    ),
    reasoning_effort_hook=reasoning.HOOK,
)
