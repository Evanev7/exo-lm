"""What the worker needs to know about a model family: how to shard it, how to encode its
prompts, how to parse its output, how to load its tokenizer, and optionally its own model
classes. Each family folder's ``family.py`` defines one ``ModelFamily``; ``registry.py``
collects them."""

from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, final

from mlx import nn
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.engine.sharding.pipeline import (
    PipelineParallel,
    PipelineShardFixup,
)
from exo.engine.sharding.tensor import TensorParallelShardingStrategy
from exo.types.common import ModelId
from exo.types.runner_response import GenerationResponse, ToolCallResponse
from exo.types.text_generation import TextGenerationTaskParams


def _any_model_id(_normalized_model_id: str) -> bool:
    return True


def _any_prompt(_prompt: str) -> bool:
    return True


@final
@dataclass(frozen=True)
class EosRule:
    """Explicit EOS token ids for models whose (lowercased) id contains any of the
    substrings, for checkpoints whose tokenizer config doesn't list them all."""

    model_id_substrings: tuple[str, ...]
    eos_token_ids: tuple[int, ...]


@final
@dataclass(frozen=True)
class AddedEosTokens:
    """EOS tokens added to the tokenizer's own for models whose (lowercased) id contains
    any of the substrings: each one only when the tokenizer has it, as a special token, at
    that id, since a fine-tune that keeps the name can give the id to another token or end
    its turns with a token of its own."""

    model_id_substrings: tuple[str, ...]
    # (token id, token)
    tokens: tuple[tuple[int, str], ...]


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
    # The (normalized, lowercased) model ids it applies to; others get the generic parsers.
    applies_to_model_id: Callable[[str], bool] = _any_model_id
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
    # them; a comment beside the config says where each is.
    tiny_config: Mapping[str, object]
    # The token from which a threshold of tiny_config is reached, for one that cannot sit
    # below THRESHOLDS_BELOW (a ratio the checkpoint's config allows no smaller value of);
    # its comment says why. tests/test_batching.py then adds one row that crosses it in
    # the batch, so that only this architecture's tests pay for the longer row.
    tiny_late_threshold: int | None = None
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

    applies_to: Callable[[TextGenerationTaskParams], bool]
    encode: Callable[[list[dict[str, Any]], TextGenerationTaskParams], str]
    # The config.json model_types it renders for. When the loaded model's type is known,
    # an encoder that lists its model_types is picked by them alone, not by applies_to.
    model_types: frozenset[str] = frozenset()
    # True when its think tags are exactly the model's format (e.g. a bare `</think>` that
    # closes thinking in chat mode): exo then leaves an unmatched `</think>` as it is
    # instead of putting a `<think>` before it.
    exact_think_tags: bool = False


@final
@dataclass(frozen=True)
class TemplateMessagesHook:
    """Adjusts the messages before they go through the model's Jinja chat template."""

    applies_to: Callable[[TextGenerationTaskParams], bool]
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

    applies_to: Callable[[TextGenerationTaskParams], bool]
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

    applies_to: Callable[[TextGenerationTaskParams], bool]
    kwargs: Callable[[TextGenerationTaskParams], dict[str, str]]


@final
@dataclass(frozen=True)
class TokenizerLoader:
    """Loads tokenizers that mlx-lm's loader can't."""

    applies_to: Callable[[ModelId], bool]
    load: Callable[[Path, list[int] | None], TokenizerWrapper]


@final
@dataclass(frozen=True)
class ModelFamily:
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
    template_messages_hook: TemplateMessagesHook | None = None
    reasoning_effort_hook: ReasoningEffortHook | None = None
    template_kwargs_hook: TemplateKwargsHook | None = None
    tokenizer_loader: TokenizerLoader | None = None
