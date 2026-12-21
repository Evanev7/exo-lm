"""The model families: their checkpoints' model_types and EOS tokens, sharding, prompt
encoders, output parsers, tokenizer loaders and family-provided model classes. `identify`
asks them all what a loaded model is, once.
"""

from dataclasses import dataclass
from typing import Any, cast, final

from mlx import nn
from mlx_lm.utils import (
    _get_classes as mlx_lm_get_classes,
)

from exo.engine.models.deepseek_v3.family import FAMILY as DEEPSEEK_V3
from exo.engine.models.deepseek_v4.family import FAMILY as DEEPSEEK_V4
from exo.engine.models.deepseek_v41.family import FAMILY as DEEPSEEK_V41
from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    PromptEncoder,
    ReasoningEffortHook,
    TemplateKwargsHook,
    TemplateMessagesHook,
    TokenizerLoader,
)
from exo.engine.models.flint.family import FAMILY as FLINT
from exo.engine.models.gemma.family import FAMILY as GEMMA
from exo.engine.models.glm.family import FAMILY as GLM
from exo.engine.models.gpt_oss.family import FAMILY as GPT_OSS
from exo.engine.models.hy_v3.family import FAMILY as HY_V3
from exo.engine.models.hy_v4.family import FAMILY as HY_V4
from exo.engine.models.inkling.family import FAMILY as INKLING
from exo.engine.models.kimi.family import FAMILY as KIMI
from exo.engine.models.laguna.family import FAMILY as LAGUNA
from exo.engine.models.llama.family import FAMILY as LLAMA
from exo.engine.models.mimo.family import FAMILY as MIMO
from exo.engine.models.minimax.family import FAMILY as MINIMAX
from exo.engine.models.mistral_large4.family import FAMILY as MISTRAL_LARGE4
from exo.engine.models.mistral_large5.family import FAMILY as MISTRAL_LARGE5
from exo.engine.models.muse_spark.family import FAMILY as MUSE_SPARK
from exo.engine.models.nemotron_h.family import FAMILY as NEMOTRON_H
from exo.engine.models.qwen3.family import FAMILY as QWEN3
from exo.engine.models.step.family import FAMILY as STEP
from exo.engine.models.trinity.family import FAMILY as TRINITY
from exo.types.common import ModelId
from exo.types.text_generation import TextGenerationTaskParams

# Rules that match on the model id (EOS ids, prompt encoders, tokenizer loaders) are tried
# family by family in this order, first match wins.
FAMILIES: tuple[ModelFamily, ...] = (
    KIMI,
    GLM,
    GPT_OSS,
    QWEN3,
    GEMMA,
    DEEPSEEK_V3,
    DEEPSEEK_V41,
    DEEPSEEK_V4,
    LLAMA,
    MINIMAX,
    NEMOTRON_H,
    STEP,
    FLINT,
    LAGUNA,
    INKLING,
    HY_V3,
    HY_V4,
    MUSE_SPARK,
    TRINITY,
    MIMO,
    MISTRAL_LARGE5,
    MISTRAL_LARGE4,
)


def _families_by_model_type() -> dict[str, ModelFamily]:
    by_model_type: dict[str, ModelFamily] = {}
    for family in FAMILIES:
        for model_type in family.model_types:
            assert model_type not in by_model_type, (
                f"model_type {model_type} is in two families"
            )
            by_model_type[model_type] = family
    return by_model_type


_FAMILIES_BY_MODEL_TYPE = _families_by_model_type()


def fast_synch_allowed(model_type: str | None) -> bool:
    """Whether a checkpoint of this config.json model_type may run with MLX's fast synch."""
    family = _FAMILIES_BY_MODEL_TYPE.get(model_type) if model_type is not None else None
    return family is None or family.fast_synch


def eos_token_ids_for_model_id(model_id: str) -> list[int] | None:
    model_id_lower = model_id.lower()
    for family in FAMILIES:
        for rule in family.eos_rules:
            if any(
                substring in model_id_lower for substring in rule.model_id_substrings
            ):
                return list(rule.eos_token_ids)
    return None


def added_eos_tokens_for_model_id(model_id: str) -> tuple[tuple[int, str], ...]:
    """(token id, token) of the EOS tokens to add to the tokenizer's own where the
    tokenizer has them."""
    model_id_lower = model_id.lower()
    for family in FAMILIES:
        for rule in family.added_eos_tokens:
            if any(
                substring in model_id_lower for substring in rule.model_id_substrings
            ):
                return rule.tokens
    return ()


def _architectures_by_class() -> dict[type[nn.Module], Architecture]:
    by_class: dict[type[nn.Module], Architecture] = {}
    for family in FAMILIES:
        for architecture in family.architectures:
            assert architecture.model_type in family.model_types, (
                f"{architecture.model_type} is not among {family.name}'s model_types"
            )
            assert architecture.model_class not in by_class
            by_class[architecture.model_class] = architecture
    return by_class


def _model_classes_by_model_type() -> dict[str, ModelClasses]:
    by_model_type: dict[str, ModelClasses] = {}
    for family in FAMILIES:
        for classes in family.model_classes:
            assert classes.model_type not in by_model_type
            by_model_type[classes.model_type] = classes
    return by_model_type


_ARCHITECTURES_BY_CLASS = _architectures_by_class()
_MODEL_CLASSES_BY_MODEL_TYPE = _model_classes_by_model_type()


def architecture_for_model(model: nn.Module) -> Architecture | None:
    """The architecture registered for the model's class or, failing that, for its nearest
    registered base class."""
    for cls in type(model).__mro__:
        architecture = _ARCHITECTURES_BY_CLASS.get(cast(type[nn.Module], cls))
        if architecture is not None:
            return architecture
    return None


def get_model_classes(config: dict[str, Any]) -> tuple[type[nn.Module], type]:
    """mlx-lm's load_model hook: the family's own model classes for checkpoints whose
    model_type a family provides them for, otherwise mlx-lm's."""
    model_type = cast(str, config["model_type"])
    classes = _MODEL_CLASSES_BY_MODEL_TYPE.get(model_type)
    if classes is not None:
        return classes.model_class, classes.model_args_class
    return mlx_lm_get_classes(config)


@final
@dataclass(frozen=True)
class ServedModel:
    """What the loaded model is, as far as running requests on it goes: decided once, when it
    is loaded, from its id, its config.json model_type and the class it loaded as."""

    model_id: ModelId
    architecture: Architecture | None
    # Renders the prompt in place of the tokenizer's chat template
    prompt_encoder: PromptEncoder | None
    template_messages_hooks: tuple[TemplateMessagesHook, ...]
    reasoning_effort_hook: ReasoningEffortHook | None
    template_kwargs_hooks: tuple[TemplateKwargsHook, ...]

    # Whether a prompt keeps its think tags exactly as rendered: its prompt encoder says so,
    # or, for a model rendered through its Jinja chat template, its architecture does
    keeps_think_tags: bool


# model_types whose architecture renders exact think tags through its Jinja chat template.
_EXACT_THINK_TAG_MODEL_TYPES = frozenset(
    architecture.model_type
    for family in FAMILIES
    for architecture in family.architectures
    if architecture.exact_think_tags
)


def identify(model_id: ModelId, model: nn.Module) -> ServedModel:
    """Find what the families say of the model. Their rules are tried family by family, in
    FAMILIES' order. Most ask a request for its model's id; every request here is for this
    model, so they are asked once."""
    model_type: object = getattr(model, "model_type", None)  # mlx-lm models keep it
    request = TextGenerationTaskParams(model=model_id, input=[])

    def encodes(encoder: PromptEncoder | None) -> bool:
        if encoder is None:
            return False
        # An encoder that lists model_types is picked by the loaded model's type alone
        if encoder.model_types and isinstance(model_type, str):
            return model_type in encoder.model_types
        return encoder.applies_to(request)

    encoder = next(
        (f.prompt_encoder for f in FAMILIES if encodes(f.prompt_encoder)), None
    )
    return ServedModel(
        model_id=model_id,
        architecture=architecture_for_model(model),
        prompt_encoder=encoder,
        keeps_think_tags=(encoder is not None and encoder.exact_think_tags)
        or model_type in _EXACT_THINK_TAG_MODEL_TYPES,
        template_messages_hooks=tuple(
            f.template_messages_hook
            for f in FAMILIES
            if f.template_messages_hook and f.template_messages_hook.applies_to(request)
        ),
        reasoning_effort_hook=next(
            (
                f.reasoning_effort_hook
                for f in FAMILIES
                if f.reasoning_effort_hook
                and f.reasoning_effort_hook.applies_to(request)
            ),
            None,
        ),
        template_kwargs_hooks=tuple(
            f.template_kwargs_hook
            for f in FAMILIES
            if f.template_kwargs_hook and f.template_kwargs_hook.applies_to(request)
        ),
    )


def tokenizer_loader_for(model_id: ModelId) -> TokenizerLoader | None:
    for family in FAMILIES:
        loader = family.tokenizer_loader
        if loader is not None and loader.applies_to(model_id):
            return loader
    return None
