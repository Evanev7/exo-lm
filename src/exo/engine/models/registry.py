"""The model families: their checkpoints' model_types and EOS tokens, sharding, prompt
encoders, output parsers, tokenizer loaders and family-provided model classes.

A checkpoint's family is the one whose model_types has its config.json's top-level
model_type, read before anything loads (`family_for_checkpoint`); its tokenizer loader and
EOS tokens are the family's, and `identify` asks the family, once, which of its prompt
encoder and template hooks apply, by that model_type and the tokenizer's chat template. The
architecture (sharding, output parser) is the one registered for the loaded model's class.
The model's id is never asked: it is only shown.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, final

from mlx import nn
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.utils import (
    _get_classes as mlx_lm_get_classes,
)

from exo.engine.media import MediaModel
from exo.engine.models.deepseek_v3.family import FAMILY as DEEPSEEK_V3
from exo.engine.models.deepseek_v4.family import FAMILY as DEEPSEEK_V4
from exo.engine.models.deepseek_v41.family import FAMILY as DEEPSEEK_V41
from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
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
from exo.types.model import read_config

# Every family exo knows. A checkpoint's is found by its model_type, which no two share, so
# their order is only the order the tests run them in.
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


def _rule_model_types(family: ModelFamily) -> list[frozenset[str]]:
    """The model_types the family's rules name, each of which must be the family's own."""
    rules: list[frozenset[str]] = [rule.model_types for rule in family.eos_rules]
    rules += [rule.model_types for rule in family.added_eos_tokens]
    if family.tokenizer_loader is not None:
        rules.append(family.tokenizer_loader.model_types)
    if family.prompt_encoder is not None:
        rules.append(family.prompt_encoder.model_types)
    rules += [
        architecture.output_parser.model_types
        for architecture in family.architectures
        if architecture.output_parser is not None
    ]
    return rules


def _families_by_model_type() -> dict[str, ModelFamily]:
    by_model_type: dict[str, ModelFamily] = {}
    for family in FAMILIES:
        for model_types in _rule_model_types(family):
            assert model_types <= family.model_types, (
                f"{sorted(model_types - family.model_types)} are not among "
                f"{family.name}'s model_types"
            )
        for model_type in family.model_types:
            assert model_type not in by_model_type, (
                f"model_type {model_type} is in two families"
            )
            by_model_type[model_type] = family
    return by_model_type


_FAMILIES_BY_MODEL_TYPE = _families_by_model_type()


def family_for_model_type(model_type: str | None) -> ModelFamily | None:
    """The family whose model_types has this config.json model_type, if one has."""
    return None if model_type is None else _FAMILIES_BY_MODEL_TYPE.get(model_type)


def checkpoint_model_type(model_path: Path) -> str | None:
    """The top-level model_type of the checkpoint's config.json. Not the loaded model's:
    mlx-lm merges a text_config over the top level, so that e.g. Muse Glimmer
    (muse_glimmer) loads as muse_glimmer_text, and remaps others (Kimi K2's kimi_k2 loads as
    deepseek_v3)."""
    model_type = read_config(model_path).get("model_type")
    return model_type if isinstance(model_type, str) else None


def family_for_checkpoint(model_path: Path) -> ModelFamily | None:
    """The checkpoint's family, by its config.json's top-level model_type; None for a
    model_type no family has, which is served by the generic path."""
    return family_for_model_type(checkpoint_model_type(model_path))


def fast_synch_allowed(model_type: str | None) -> bool:
    """Whether a checkpoint of this config.json model_type may run with MLX's fast synch."""
    family = family_for_model_type(model_type)
    return family is None or family.fast_synch


def _admits(model_types: frozenset[str], model_type: str | None) -> bool:
    """Whether a family's rule for these model_types (empty: all of them) is for the
    checkpoint."""
    return not model_types or model_type in model_types


def eos_rule_token_ids(
    family: ModelFamily | None, model_type: str | None
) -> tuple[int, ...]:
    """The EOS token ids of the family's first rule for the checkpoint's model_type, to add
    to the tokenizer's own where the tokenizer has them."""
    if family is None:
        return ()
    for rule in family.eos_rules:
        if _admits(rule.model_types, model_type):
            return rule.eos_token_ids
    return ()


def added_eos_tokens(
    family: ModelFamily | None, model_type: str | None
) -> tuple[tuple[int, str], ...]:
    """(token id, token) of the EOS tokens to add to the tokenizer's own where the
    tokenizer has them, from the family's first rule for the checkpoint's model_type."""
    if family is None:
        return ()
    for rule in family.added_eos_tokens:
        if _admits(rule.model_types, model_type):
            return rule.tokens
    return ()


def tokenizer_loader_for(
    family: ModelFamily | None, model_type: str | None, model_path: Path
) -> TokenizerLoader | None:
    """The family's tokenizer loader, if it has one for this checkpoint."""
    loader = None if family is None else family.tokenizer_loader
    if (
        loader is not None
        and _admits(loader.model_types, model_type)
        and loader.applies_to(model_path)
    ):
        return loader
    return None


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
    is loaded, from its family, its config.json model_type, the class it loaded as and its
    tokenizer's chat template."""

    # Only shown (in responses and logs): nothing is decided by it.
    model_id: ModelId
    architecture: Architecture | None
    # The architecture's output parser, where it is for the checkpoint's model_type
    output_parser: OutputParser | None
    # Renders the prompt in place of the tokenizer's chat template
    prompt_encoder: PromptEncoder | None
    template_messages_hooks: tuple[TemplateMessagesHook, ...]
    reasoning_effort_hook: ReasoningEffortHook | None
    template_kwargs_hooks: tuple[TemplateKwargsHook, ...]

    # Whether a prompt keeps its think tags exactly as rendered: its prompt encoder says so,
    # or, for a model rendered through its Jinja chat template, its architecture does
    keeps_think_tags: bool
    # What it does with a request's media (images); None for a model that takes none
    # (its architecture's media.load, once the model is loaded)
    media: MediaModel | None = None


def chat_template_of(tokenizer: TokenizerWrapper) -> str | None:
    """The tokenizer's Jinja chat template, the one it renders with by default; None for a
    tokenizer that renders without one (in Python, or not at all)."""
    template = cast(object, getattr(tokenizer, "chat_template", None))
    if isinstance(template, dict):
        # Named templates: transformers renders the one named default unless asked
        template = cast(dict[str, object], template).get("default")
    return template if isinstance(template, str) else None


def identify(
    family: ModelFamily | None,
    model: nn.Module,
    tokenizer: TokenizerWrapper,
    *,
    model_type: str | None,
    model_id: ModelId,
) -> ServedModel:
    """What the family says of the loaded model: its prompt encoder and template hooks,
    chosen by the checkpoint's config.json model_type (top level, as family_for_checkpoint
    read it) and the tokenizer's chat template. The architecture is the one registered for
    the model's class. A checkpoint of no family gets none of a family's rules."""
    architecture = architecture_for_model(model)
    output_parser = None if architecture is None else architecture.output_parser
    if output_parser is not None and not _admits(output_parser.model_types, model_type):
        output_parser = None
    if family is None or model_type is None:
        return ServedModel(
            model_id=model_id,
            architecture=architecture,
            output_parser=output_parser,
            prompt_encoder=None,
            template_messages_hooks=(),
            reasoning_effort_hook=None,
            template_kwargs_hooks=(),
            keeps_think_tags=architecture is not None and architecture.exact_think_tags,
        )
    template = chat_template_of(tokenizer)
    encoder = family.prompt_encoder
    if encoder is not None and model_type not in encoder.model_types:
        encoder = None
    return ServedModel(
        model_id=model_id,
        architecture=architecture,
        output_parser=output_parser,
        prompt_encoder=encoder,
        keeps_think_tags=(encoder is not None and encoder.exact_think_tags)
        or (architecture is not None and architecture.exact_think_tags),
        template_messages_hooks=tuple(
            hook
            for hook in family.template_messages_hooks
            if hook.applies_to(model_type, template)
        ),
        reasoning_effort_hook=next(
            (
                hook
                for hook in family.reasoning_effort_hooks
                if hook.applies_to(model_type, template)
            ),
            None,
        ),
        template_kwargs_hooks=tuple(
            hook
            for hook in family.template_kwargs_hooks
            if hook.applies_to(model_type, template)
        ),
    )
