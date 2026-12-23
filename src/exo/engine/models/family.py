"""What the worker needs to know about a model family: how to shard it, how to encode its
prompts, how to parse its output, how to load its tokenizer, and optionally its own model
classes. Each family folder's ``family.py`` defines one ``ModelFamily``; ``registry.py``
collects them."""

from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, final

import mlx.core as mx
from mlx import nn
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.engine.media import MediaModel
from exo.engine.models.taps import Taps
from exo.engine.sharding.pipeline import (
    PipelineParallel,
    PipelineShardFixup,
)
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.runner_response import GenerationResponse, ToolCallResponse
from exo.types.text_generation import TextGenerationTaskParams

# What a hook is chosen by: the checkpoint's config.json model_type (top level) and its
# tokenizer's Jinja chat template, None for a checkpoint that renders without one.
HookPredicate = Callable[[str, str | None], bool]


def _any_prompt(_prompt: str) -> bool:
    return True


def _any_checkpoint(_model_path: Path) -> bool:
    return True


def template_contains(*markers: str) -> HookPredicate:
    """A hook's applies_to for the templates that contain every marker: a variable the
    template reads, or the message it raises on a value it refuses. Within a family that is
    what tells its templates apart (and a template that has neither is not the one the hook
    was written for, so it renders unchanged)."""

    def applies_to(_model_type: str, template: str | None) -> bool:
        return template is not None and all(marker in template for marker in markers)

    return applies_to


def of_model_types(*model_types: str) -> HookPredicate:
    """A hook's applies_to for checkpoints of these config.json model_types, whatever their
    template: for renderers that are not Jinja (Kimi K3's Python encoder)."""
    chosen = frozenset(model_types)

    def applies_to(model_type: str, _template: str | None) -> bool:
        return model_type in chosen

    return applies_to


@final
@dataclass(frozen=True)
class EosRule:
    """EOS token ids added to the tokenizer's own, for checkpoints whose tokenizer config
    doesn't list every token that ends a turn. Each is added only when the tokenizer has
    it as an added token (every control token is one), so that a tokenizer without it (a
    tiny test checkpoint's, whose ids are characters) keeps its own EOS tokens alone."""

    eos_token_ids: tuple[int, ...]
    # The family's config.json model_types it is for; empty for all of them.
    model_types: frozenset[str] = frozenset()


@final
@dataclass(frozen=True)
class AddedEosTokens:
    """EOS tokens added to the tokenizer's own: each one only when the tokenizer has it, as
    a special token, at that id, since a fine-tune of the family's architecture can give
    the id to another token or end its turns with a token of its own."""

    # (token id, token)
    tokens: tuple[tuple[int, str], ...]
    # The family's config.json model_types it is for; empty for all of them.
    model_types: frozenset[str] = frozenset()


@final
@dataclass(frozen=True)
class OutputParser:
    """Parses the model's output stream (reasoning, tool calls) in place of the generic
    tool-call parser."""

    parse: Callable[
        [Generator[GenerationResponse | None]],
        Generator[GenerationResponse | ToolCallResponse | None],
    ]
    # Whether the generic thinking-tag parser runs on the stream first (when the tokenizer
    # has thinking tags).
    after_thinking_parser: bool
    # The config.json model_types it applies to, empty for every checkpoint that loads as
    # its architecture's class: for an architecture whose class another family's subclasses
    # (GLM-5's DeepSeek V3.2), whose checkpoints write another format. Others get the
    # generic parsers.
    model_types: frozenset[str] = frozenset()
    # The rendered prompts it applies to; others get the generic parsers. For formats the
    # model writes only when its prompt sets them up, and that read as plain text otherwise
    # (e.g. Llama 3's tool calls, bare JSON, after `Environment: ipython`).
    applies_to_prompt: Callable[[str], bool] = _any_prompt
    # Whether exo coerces the parsed tool-call arguments to the request's tool schemas,
    # for formats that write every value as text.
    coerces_to_tool_schemas: bool = False
    # In place of `parse` when the request has tools, for formats whose calls read like
    # other text (Llama 3's bare JSON calls): it is also given the tools' names, so that
    # only a call to one of them is taken as a call.
    parse_with_tool_names: (
        Callable[
            [Generator[GenerationResponse | None], frozenset[str]],
            Generator[GenerationResponse | ToolCallResponse | None],
        ]
        | None
    ) = None


@final
@dataclass(frozen=True)
class Media:
    """How an architecture takes a request's media (images). Its tiny_config has what a
    checkpoint's config.json says of them (vision_config, image_token_id), and
    tests/test_batching.py then has rows with images."""

    # What the loaded (and sharded) model does with a request's media, from its checkpoint
    # folder, the folder its towers are in if that is another (--vision-weights), and the
    # group it is split across: None for a checkpoint that serves text alone (one that came
    # without its vision tower, say).
    load: Callable[
        [nn.Module, Path, Path | None, mx.distributed.Group | None],
        MediaModel | None,
    ]
    # Its tower, not loaded, from a checkpoint's config.json and preprocessor_config.json:
    # the tests give a tiny one random weights, as they do the model.
    tower: Callable[[dict[str, object], dict[str, object]], nn.Module]
    # The preprocessor_config.json beside its tiny_config.
    tiny_preprocessor: Mapping[str, object]


@final
@dataclass(frozen=True)
class Architecture:
    """One mlx-lm model class, i.e. one config.json model_type after mlx-lm's remapping.

    A loaded model gets the architecture of the first class in its MRO that one is
    registered for, so an mlx-lm class that subclasses a registered one (as GLM-5's does
    DeepSeek V3.2's) is handled like it unless it is registered itself.
    """

    model_type: str
    model_class: type[nn.Module]
    # The config.json of the smallest checkpoint that still has every kind of layer the
    # architecture's sharding handles, less its model_type and vocab_size (its text_config's,
    # when it has one): the tests give it random weights and require of two ranks what one
    # answers (tests/tiny.py). Sizes that are split between ranks (heads, intermediate
    # dimensions) are even. Its thresholds (sliding windows, sparse-attention budgets,
    # n-gram sizes: anything past which the model takes another path) sit below the prompt
    # lengths of tests/test_batching.py, THRESHOLDS_BELOW tokens, so that the tests reach
    # them; a comment beside the config says where each is. Sizes a Metal kernel divides
    # among its threads (head dims, state sizes) are at least 32 and multiples of it, as
    # the real checkpoint's are: below that mlx-lm's kernels are skipped for their ops or,
    # worse, run and compute nothing (its SSM kernel at a state of 8), and the tests on a
    # GPU then check a path no real checkpoint takes.
    tiny_config: Mapping[str, object]
    # The token from which a threshold of tiny_config is reached, for one that cannot sit
    # below THRESHOLDS_BELOW (a ratio the checkpoint's config allows no smaller value of);
    # its comment says why. tests/test_batching.py then adds one row that crosses it in
    # the batch, so that only this architecture's tests pay for the longer row.
    tiny_late_threshold: int | None = None
    # What a drafter may read of a loaded model of it, by name: for each, the getter of that
    # part of the model (exo.engine.models.taps). Empty for an architecture no drafter is
    # loaded for. Those whose layers pass several hyper-connection streams between them
    # offer nothing yet: a drafter for them reads something other than one hidden state a
    # token, which is a tap still to be named.
    taps: Taps = field(default_factory=dict[str, Callable[[nn.Module], Any]])
    # Called on the loaded model before a drafter drafts for it, for a model whose caches
    # cannot all go back by trimming: it makes them able to go back to any token of the
    # pass they last took (each then has a `last_pass` with a `keep_first`), so that a
    # drafter's refused tokens cost no second pass (exo.engine.generator.decode_batch).
    make_rewindable: Callable[[nn.Module], None] | None = None
    tensor_parallel: type[TensorParallelShardingStrategy] | None = None
    fix_pipeline_shard: PipelineShardFixup | None = None
    # Replaces the generic pipeline split (PipelineFirstLayer / PipelineLastLayer around the
    # node's layers) for models that pass more than one tensor between stages.
    pipeline_parallel: PipelineParallel | None = None
    # The inner model's layer counter to set to the shard's layer count in pipeline
    # parallelism, for models that loop over it rather than over their layers.
    pipeline_layer_count: Literal["num_layers", "num_hidden_layers"] | None = None
    output_parser: OutputParser | None = None
    # Called once the model is loaded (and sharded, on more than one node), with the
    # checkpoint folder: for models that need more than their weights to run, e.g. a table
    # built from the tokenizer, or weights read from the checkpoint files at run time.
    post_load: Callable[[nn.Module, Path], None] | None = None
    # How it takes a request's media (images); without it, it takes none.
    media: Media | None = None
    # PromptEncoder.exact_think_tags for a model rendered through its Jinja chat template:
    # its template's think tags are exactly the model's format (e.g. a bare `</think>`
    # that closes thinking when it is off), so exo leaves an unmatched `</think>` as it is.
    exact_think_tags: bool = False


@final
@dataclass(frozen=True)
class ModelClasses:
    """A model definition the family ships itself, in its folder's model.py, for a model
    that exo's mlx-lm doesn't have. Checkpoints whose config.json model_type matches load
    with these classes (through mlx-lm's load_model(get_model_classes=...))."""

    model_type: str
    model_class: type[nn.Module]
    model_args_class: type


@final
@dataclass(frozen=True)
class PromptEncoder:
    """Renders the prompt for models that ship no Jinja chat template."""

    # The config.json model_types it renders for.
    model_types: frozenset[str]
    encode: Callable[[list[dict[str, Any]], TextGenerationTaskParams], str]
    # True when its think tags are exactly the model's format (e.g. a bare `</think>` that
    # closes thinking in chat mode): exo then leaves an unmatched `</think>` as it is
    # instead of putting a `<think>` before it.
    exact_think_tags: bool = False


@final
@dataclass(frozen=True)
class TemplateMessagesHook:
    """Adjusts the messages before they go through the model's Jinja chat template."""

    applies_to: HookPredicate
    prepare: Callable[[list[dict[str, Any]]], None]
    # Written between the generation prompt and an assistant prefill (a request whose last
    # message is a partial assistant turn), for templates that open an assistant message's
    # content with a marker of their own.
    prefill_prefix: str = ""


@final
@dataclass(frozen=True)
class ReasoningEffortHook:
    """Maps exo's reasoning settings onto a chat template that understands only some
    ``reasoning_effort`` values (and renders every other one as its maximum)."""

    applies_to: HookPredicate
    # The reasoning_effort to give the template; None gives none (its default).
    template_effort: Callable[[TextGenerationTaskParams], str | None]
    # Appended after the generation prompt when the request turns thinking off and the
    # template has no switch for it (e.g. closing the reasoning block it opened).
    thinking_off_suffix: Callable[[TextGenerationTaskParams], str | None]


@final
@dataclass(frozen=True)
class TemplateKwargsHook:
    """Extra variables for a family's Jinja chat template, derived from the request (e.g.
    a template's own name for its thinking switch)."""

    applies_to: HookPredicate
    kwargs: Callable[[TextGenerationTaskParams], dict[str, str]]
    # For a renderer that is not a Jinja template (Kimi K3's Python encoder), which the
    # hook tests cannot render: the values it accepts for each variable `kwargs` gives, which
    # they check every request's against. Empty when the template is the check.
    renderer_accepts: Mapping[str, frozenset[str]] = field(default_factory=dict)


@final
@dataclass(frozen=True)
class TokenizerLoader:
    """Loads tokenizers that mlx-lm's loader can't. The EOS tokens of the family's rules
    are added to the tokenizer it returns."""

    load: Callable[[Path], TokenizerWrapper]
    # The family's config.json model_types it is for; empty for all of them.
    model_types: frozenset[str] = frozenset()
    # Whether it loads the checkpoint at this path, for quirks its files show.
    applies_to: Callable[[Path], bool] = _any_checkpoint


@final
@dataclass(frozen=True)
class ModelFamily:
    """A checkpoint is of the family whose model_types has its config.json's top-level
    model_type; everything below is chosen within that family, never by the model's id."""

    # The family's folder under exo/engine/models/.
    name: str
    # config.json `model_type` values of the family's checkpoints.
    model_types: frozenset[str]
    eos_rules: tuple[EosRule, ...] = ()
    added_eos_tokens: tuple[AddedEosTokens, ...] = ()
    # False when the family's models must run without MLX fast synch (GPU work that spins on
    # shared memory for CPU results, which exo turns on for RDMA instances): e.g. when their
    # tensor-parallel graphs can deadlock with it.
    fast_synch: bool = True
    architectures: tuple[Architecture, ...] = ()
    model_classes: tuple[ModelClasses, ...] = ()
    prompt_encoder: PromptEncoder | None = None
    # Every one that applies to the checkpoint is used, in this order.
    template_messages_hooks: tuple[TemplateMessagesHook, ...] = ()
    # The first that applies to the checkpoint is used: one for each of the family's
    # templates that needs one.
    reasoning_effort_hooks: tuple[ReasoningEffortHook, ...] = ()
    # Every one that applies to the checkpoint is used, in this order.
    template_kwargs_hooks: tuple[TemplateKwargsHook, ...] = ()
    tokenizer_loader: TokenizerLoader | None = None
