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
            # A dense layer before the mixtures of experts, and sliding-window layers
            # with more heads than the global ones and a window shorter than a prompt.
            # Thresholds: the window of 8 keys, which is also the sliding layers' extent of
            # relative positions; the global layers' relative positions reach back 8 keys
            # (rel_extent), and their queries are scaled by length from the 17th token on
            # (log_scaling_n_floor).
            tiny_config={
                "text_config": {
                    "layer_types": [
                        "hybrid",
                        "hybrid",
                        "hybrid_sliding",
                        "hybrid_sliding",
                    ],
                    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "swa_num_attention_heads": 8,
                    "swa_num_key_value_heads": 2,
                    "swa_head_dim": 8,
                    "sliding_window_size": 8,
                    "d_rel": 4,
                    "rel_extent": 8,
                    "log_scaling_n_floor": 16,
                    "intermediate_size": 64,
                    "moe_intermediate_size": 32,
                    "n_routed_experts": 8,
                    "num_experts_per_tok": 2,
                    "n_shared_experts": 1,
                    "route_scale": 2.0,
                    "logits_mup_width_multiplier": 1.0,
                },
            },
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
