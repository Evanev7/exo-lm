import json
import re
import time
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import Any, Protocol, cast

# Monkey-patch for transformers 5.x compatibility
# Kimi's tokenization_kimi.py imports bytes_to_unicode from the old location
# which was moved in transformers 5.0.0rc2
try:
    import transformers.models.gpt2.tokenization_gpt2 as gpt2_tokenization
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    if not hasattr(gpt2_tokenization, "bytes_to_unicode"):
        gpt2_tokenization.bytes_to_unicode = bytes_to_unicode  # type: ignore[attr-defined]
except ImportError:
    pass  # transformers < 5.0 or bytes_to_unicode not available

import contextlib

import mlx.core as mx
from loguru import logger
from mlx import nn
from mlx.utils import tree_flatten, tree_map_with_path
from mlx_lm.generate import generation_stream
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import load_model

from exo.engine.auto_parallel import (
    pipeline_auto_parallel,
    tensor_auto_parallel,
)
from exo.engine.constants import TRUST_REMOTE_CODE
from exo.engine.models.registry import (
    ServedModel,
    added_eos_tokens,
    architecture_for_model,
    checkpoint_model_type,
    eos_rule_token_ids,
    family_for_model_type,
    get_model_classes,
    tokenizer_loader_for,
)
from exo.engine.sharding.pipeline import get_inner_model, get_layers
from exo.engine.types import Model
from exo.types.model import ModelSpec
from exo.types.runner_response import ModelLoadingResponse
from exo.types.text_generation import ChatTemplateValue, TextGenerationTaskParams


class MissingWeightsError(ValueError):
    """The checkpoint does not provide every parameter of the model class it loads as."""


@contextlib.contextmanager
def _record_loaded_weight_names(names: set[str]) -> Generator[None]:
    """Record the parameter names mlx-lm's load_model hands to Module.load_weights."""
    original = nn.Module.load_weights

    def recording(
        self: nn.Module,
        file_or_weights: str | list[tuple[str, mx.array]],
        strict: bool = True,
    ) -> nn.Module:
        if isinstance(file_or_weights, list):
            names.update(name for name, _ in file_or_weights)
        return original(self, file_or_weights, strict=strict)

    nn.Module.load_weights = recording  # type: ignore[method-assign]
    try:
        yield
    finally:
        nn.Module.load_weights = original  # type: ignore[method-assign]


def load_model_checked(model_path: Path, layers: range | None = None) -> nn.Module:
    """mlx-lm's load_model(lazy=True, strict=False), refusing checkpoints that leave
    model parameters unset.

    strict=False tolerates checkpoint tensors the model doesn't use (MTP layers, vision
    towers), but it also silently keeps any parameter the checkpoint lacks at its random
    initialisation. That is how GLM-5.2/5.3 ran with 57 randomly initialised DSA indexers
    on an mlx-lm without cross-layer indexer sharing.

    `layers` is the run of layers a pipeline rank keeps. The other layers' parameters may
    then be absent: the rank drops those layers without evaluating them, so a machine can
    hold only the weight files of its own layers (a checkpoint too big for one disk).

    The parameters come out in the type config.json says the model computes in
    (_cast_to_config_dtype).
    """
    loaded_names: set[str] = set()
    with _record_loaded_weight_names(loaded_names):
        model, config = load_model(
            model_path,
            lazy=True,
            strict=False,
            # A checkpoint's own module (config.json's model_file, which mlx-lm would import
            # and run) never builds the model: its family's classes do
            model_config={"model_file": None},
            get_model_classes=get_model_classes,
        )
    dropped = _parameters_outside(model, layers) if layers is not None else set()
    missing = sorted(
        name
        for name, parameter in tree_flatten(model.parameters())
        if name not in loaded_names and id(parameter) not in dropped
    )
    if missing:
        preview = ", ".join(missing[:8])
        raise MissingWeightsError(
            f"The checkpoint at {model_path} does not provide {len(missing)} of the "
            f"model's parameters (e.g. {preview}); they would run randomly initialised. "
            "The model's architecture is probably not supported."
        )
    _cast_to_config_dtype(model, config, dropped)
    return model


# The 16-bit types a config.json names (dtype, or torch_dtype before transformers 4.56)
_CONFIG_DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16}


def _config_dtype(config: Mapping[str, object]) -> mx.Dtype | None:
    """The 16-bit floating-point type the checkpoint's config says its model computes in:
    its own, or its text model's. None for any other type, and for a config that names none."""
    text_config = config.get("text_config")
    for source in (config, text_config if isinstance(text_config, Mapping) else {}):
        for key in ("dtype", "torch_dtype"):
            name = cast(Mapping[str, object], source).get(key)
            if isinstance(name, str) and name in _CONFIG_DTYPES:
                return _CONFIG_DTYPES[name]
    return None


def _cast_to_config_dtype(
    model: nn.Module, config: Mapping[str, object], dropped: set[int]
) -> None:
    """Cast the floating-point parameters a checkpoint stores wider than its config's 16-bit
    type to that type, but for those the model's cast_predicate keeps as they are: what
    mlx_lm.convert does to a checkpoint, for one that is loaded as its authors published it.

    One float32 parameter in the residual stream's path makes every activation after it
    float32, and a float32 activation through a 16-bit Linear costs a float32 copy of the
    Linear's whole weight at every call. Kimi K3.1 Pro's official checkpoint stores its KDA
    layers' convolution in float32: it generated 1 token/s so, and 3.7 cast.

    `dropped` are the parameters (by identity) of layers a pipeline rank doesn't keep.
    """
    dtype = _config_dtype(config)
    if dtype is None:
        return
    predicate = cast(
        Callable[[str], bool], getattr(model, "cast_predicate", lambda _path: True)
    )
    cast_names: list[str] = []

    def to_config_dtype(path: str, parameter: object) -> object:
        if (
            not isinstance(parameter, mx.array)
            or id(parameter) in dropped
            or not mx.issubdtype(parameter.dtype, mx.floating)
            or parameter.dtype.size <= dtype.size
            # An nvfp4 layer's global scale stays float32 for gather_qmm, as in mlx_lm.convert
            or path.endswith("global_scale")
            or not predicate(path)
        ):
            return parameter
        cast_names.append(path)
        return parameter.astype(dtype)

    model.update(tree_map_with_path(to_config_dtype, model.parameters()))
    if cast_names:
        kinds = sorted({name.rsplit(".", 2)[-2] for name in cast_names if "." in name})
        logger.info(
            f"Cast {len(cast_names)} parameters to the config's {dtype}: {', '.join(kinds)}"
        )


def _parameters_outside(model: nn.Module, layers: range) -> set[int]:
    """The parameters (by identity: the model still holds them) of the layers a pipeline
    rank keeping `layers` drops."""
    all_layers = get_layers(get_inner_model(model))
    return {
        id(parameter)
        for i, layer in enumerate(all_layers)
        if i not in layers
        for _, parameter in tree_flatten(layer.parameters())
    }


def load_mlx_items(
    spec: ModelSpec,
    group: mx.distributed.Group | None,
) -> Generator[ModelLoadingResponse, None, tuple[Model, TokenizerWrapper]]:
    """Load this rank's part of the model, and its tokenizer, reporting
    progress layer by layer."""
    model_path = spec.model_path
    set_wired_limit_for_model(spec.weights_bytes)

    start_time = time.perf_counter()
    if group is None:
        model = load_model_checked(model_path)
        # Eval layers one by one for progress reporting
        try:
            inner = get_inner_model(model)
            layers = get_layers(inner)
            total = len(layers)
            for i, layer in enumerate(layers):
                mx.eval(layer)
                yield ModelLoadingResponse(layers_loaded=i, total=total)
        except ValueError as e:
            logger.opt(exception=e).debug(
                "Model architecture doesn't support layer-by-layer progress tracking",
            )
        mx.eval(model)
        run_post_load(model, model_path)
        tokenizer = get_tokenizer(spec)
    else:
        model, tokenizer = yield from shard_and_load(spec, group=group)
    logger.info(f"Time taken to load model: {(time.perf_counter() - start_time):.2f}s")

    mx.clear_cache()

    return cast(Model, model), tokenizer


def run_post_load(model: nn.Module, model_path: Path) -> None:
    """Run the model family's post-load step, if it has one."""
    architecture = architecture_for_model(model)
    if architecture is not None and architecture.post_load is not None:
        architecture.post_load(model, model_path)


def shard_and_load(
    spec: ModelSpec,
    group: mx.distributed.Group,
) -> Generator[ModelLoadingResponse, None, tuple[nn.Module, TokenizerWrapper]]:
    model_path = spec.model_path

    # A pipeline rank needs the weights of its own layers only
    model = load_model_checked(
        model_path,
        layers=range(spec.start_layer, spec.end_layer)
        if spec.sharding == "pipeline"
        else None,
    )
    logger.debug(model)
    assert isinstance(model, nn.Module)

    tokenizer = get_tokenizer(spec)

    logger.info(f"Group size: {group.size()}, group rank: {group.rank()}")

    logger.info(f"loading model from {model_path} with {spec.sharding} parallelism")
    if spec.sharding == "tensor":
        model = yield from tensor_auto_parallel(model, group)
    else:
        model = yield from pipeline_auto_parallel(model, group, spec)
        mx.eval(model.parameters())

    mx.eval(model)
    run_post_load(model, model_path)

    logger.debug("SHARDED")
    logger.debug(model)

    # Synchronize processes before generation to avoid timeout
    mx_barrier(group)

    return model, tokenizer


def get_tokenizer(spec: ModelSpec) -> TokenizerWrapper:
    return load_checkpoint_tokenizer(
        spec.model_path, trust_remote_code=spec.trust_remote_code
    )


def load_checkpoint_tokenizer(
    model_path: Path, *, trust_remote_code: bool = TRUST_REMOTE_CODE
) -> TokenizerWrapper:
    """The checkpoint's tokenizer, with the EOS tokens its family adds: loaded by the
    family's tokenizer loader where it has one for the checkpoint (e.g. Kimi's remote-code
    TikToken tokenizer, which transformers 5.x can't load through AutoTokenizer), by
    mlx-lm's otherwise. The family is the one of the checkpoint's config.json model_type."""
    model_type = checkpoint_model_type(model_path)
    family = family_for_model_type(model_type)
    tokenizer_loader = tokenizer_loader_for(family, model_type, model_path)
    if tokenizer_loader is not None:
        tokenizer = tokenizer_loader.load(model_path)
    else:
        tokenizer = load_tokenizer(
            model_path,
            tokenizer_config_extra={"trust_remote_code": trust_remote_code},
        )
    add_eos_token_ids(tokenizer, eos_rule_token_ids(family, model_type))
    add_eos_tokens(tokenizer, added_eos_tokens(family, model_type))
    return tokenizer


class _AddedToken(Protocol):
    content: str
    special: bool


def _added_tokens(tokenizer: TokenizerWrapper) -> Mapping[int, _AddedToken]:
    return cast(Mapping[int, _AddedToken], tokenizer.added_tokens_decoder)


def add_eos_token_ids(tokenizer: TokenizerWrapper, token_ids: tuple[int, ...]) -> None:
    """Adds each id to the tokenizer's EOS tokens where the tokenizer has an added token at
    it. Every control token a family's rule names is one; a tokenizer without them (a tiny
    test checkpoint's, whose low ids are characters) keeps its own EOS tokens alone."""
    if not token_ids:
        return
    added_tokens = _added_tokens(tokenizer)
    for token_id in token_ids:
        if token_id in added_tokens:
            tokenizer.add_eos_token(str(token_id))


def add_eos_tokens(
    tokenizer: TokenizerWrapper, tokens: tuple[tuple[int, str], ...]
) -> None:
    """Adds each (token id, token) to the tokenizer's EOS tokens where the tokenizer has
    that special token at that id."""
    if not tokens:
        return
    added_tokens = _added_tokens(tokenizer)
    for token_id, content in tokens:
        token = added_tokens.get(token_id)
        if token is not None and token.special and token.content == content:
            tokenizer.add_eos_token(str(token_id))


def _normalize_tool_calls(msg_dict: dict[str, Any]) -> None:
    """Normalize tool_calls in a message dict.

    OpenAI format has tool_calls[].function.arguments as a JSON string,
    but some chat templates (e.g., GLM) expect it as a dict.
    """
    tool_calls = msg_dict.get("tool_calls")
    if not tool_calls or not isinstance(tool_calls, list):
        return

    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        func = tc.get("function")
        if not isinstance(func, dict):
            continue
        args = func.get("arguments")
        if isinstance(args, str):
            with contextlib.suppress(json.JSONDecodeError):
                func["arguments"] = json.loads(args)


def _collect_nested_property_names(schema: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    properties: dict[str, Any] = schema.get("properties", {})
    for prop_spec in properties.values():
        if not isinstance(prop_spec, dict):
            continue
        if prop_spec.get("type") == "array":
            items: dict[str, Any] | None = prop_spec.get("items")
            if isinstance(items, dict) and items.get("type") == "object":
                inner_props: dict[str, Any] = items.get("properties", {})
                for k in inner_props:
                    names.add(str(k))
                names.update(_collect_nested_property_names(items))
    return names


def _schemas_lost_in_prompt(prompt: str, tools: list[dict[str, Any]]) -> bool:
    """Return True if nested property names from any tool schema are absent."""
    for tool in tools:
        fn: dict[str, Any] = tool.get("function", {})
        params: dict[str, Any] = fn.get("parameters", {})
        nested = _collect_nested_property_names(params)
        if nested and not all(name in prompt for name in nested):
            return True
    return False


_LOSSY_TEMPLATE_PATTERN = re.compile(
    r"""inner_type\s*==\s*["']object \| object["']\s*or\s*inner_type\|length\s*>\s*\d+""",
)


def _patch_lossy_chat_template(template: str) -> str | None:
    """Patch chat templates that collapse nested object schemas to ``any[]``.

    Some templates (e.g., GPT-OSS) have a guard like::

        inner_type == "object | object" or inner_type|length > 50

    The length check silently drops complex array-of-object schemas.
    We remove the length guard, keeping only the object-union check.
    Returns the patched template, or *None* if no patch was needed.
    """
    patched, n = _LOSSY_TEMPLATE_PATTERN.subn(
        lambda m: m.group(0).split(" or ")[0],  # keep only the object-union check
        template,
    )
    return patched if n > 0 else None


def consolidate_system_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    System messages almost exclusively must go at the start of a message
    and there must only be a single one.

    Also, Codex sends "developer" messages which are just system prompts.
    """
    system_parts: list[str] = []
    non_system: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") in ("system", "developer"):
            content = cast(str, msg.get("content", ""))
            if content:
                system_parts.append(content)
        else:
            non_system.append(msg)
    formatted_messages = non_system
    if system_parts:
        formatted_messages.insert(
            0, {"role": "system", "content": "\n".join(system_parts)}
        )
    return formatted_messages


class _ChatTemplateRenderer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        add_generation_prompt: bool,
        tokenize: bool,
        return_dict: bool,
        **kwargs: bool | str,
    ) -> str: ...


def _render_leaving_thinking_unset(
    tokenizer: TokenizerWrapper,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    template_kwargs: dict[str, bool | str],
) -> str:
    """Render a request that does not say whether to think.

    mlx-lm's TokenizerWrapper then sets the template's own thinking switch to whether
    the tokenizer has thinking tokens. A template whose switch is `thinking` (DeepSeek
    V3.1) defaults to not thinking, so that turns thinking on. exo only ever defaulted
    `enable_thinking`, so call the Hugging Face tokenizer as the wrapper would, with
    that default alone, and let such a template keep its own default.
    """
    if cast(object, getattr(tokenizer, "_chat_template", None)) is not None:
        # The wrapper renders with a template function of its own
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            tools=tools,
            **template_kwargs,
        )
    renderer = cast(_ChatTemplateRenderer, cast(object, tokenizer._tokenizer))
    return renderer.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        **{"enable_thinking": tokenizer.has_thinking, **template_kwargs},
    )


def render_chat_template(
    tokenizer: TokenizerWrapper,
    messages: list[dict[str, Any]],
    task_params: TextGenerationTaskParams,
    served: ServedModel,
) -> str:
    """
    Convert TextGenerationTaskParams to a chat template prompt.

    Converts the internal format (input + instructions) to a messages list
    that can be processed by the tokenizer's chat template.

    When chat_template_messages is available (from Chat Completions API),
    uses those directly to preserve tool_calls, thinking, and other fields.
    """
    formatted_messages = consolidate_system_messages(messages)

    # For assistant prefilling, append content after templating to avoid a closing turn token.
    partial_assistant_content: str | None = None
    if formatted_messages and formatted_messages[-1].get("role") == "assistant":
        partial_assistant_content = cast(str, formatted_messages[-1].get("content", ""))
        formatted_messages = formatted_messages[:-1]

    if served.prompt_encoder is not None:
        prompt = served.prompt_encoder.encode(formatted_messages, task_params)
        if partial_assistant_content:
            prompt += partial_assistant_content
        return prompt

    for msg in formatted_messages:
        _normalize_tool_calls(msg)

    template_hooks = served.template_messages_hooks
    for hook in template_hooks:
        hook.prepare(formatted_messages)

    extra_kwargs: dict[str, Any] = {}
    if task_params.enable_thinking is not None:
        # Qwen3 and GLM use "enable_thinking"; DeepSeek uses "thinking".
        # Jinja ignores unknown variables, so passing both is safe.
        extra_kwargs["enable_thinking"] = task_params.enable_thinking
        extra_kwargs["thinking"] = task_params.enable_thinking
    effort_hook = served.reasoning_effort_hook
    if effort_hook is not None:
        template_effort = effort_hook.template_effort(task_params)
        if template_effort is not None:
            extra_kwargs["reasoning_effort"] = template_effort
    elif task_params.reasoning_effort is not None:
        extra_kwargs["reasoning_effort"] = task_params.reasoning_effort
    for kwargs_hook in served.template_kwargs_hooks:
        extra_kwargs.update(kwargs_hook.kwargs(task_params))

    patched_template: str | None = None
    if task_params.tools:
        original_template: str | None = getattr(tokenizer, "chat_template", None)
        if isinstance(original_template, str):
            patched_template = _patch_lossy_chat_template(original_template)
            if patched_template is not None:
                logger.info(
                    "Patched lossy chat template (removed inner_type length guard)"
                )

    template_kwargs: dict[str, bool | str] = {
        **({"chat_template": patched_template} if patched_template is not None else {}),
        **extra_kwargs,
    }
    if task_params.enable_thinking is None:
        prompt = _render_leaving_thinking_unset(
            tokenizer, formatted_messages, task_params.tools, template_kwargs
        )
    else:
        prompt = tokenizer.apply_chat_template(
            formatted_messages,
            tokenize=False,
            add_generation_prompt=True,
            tools=task_params.tools,
            **template_kwargs,
        )

    if task_params.tools and _schemas_lost_in_prompt(prompt, task_params.tools):
        logger.warning("Chat template lost nested tool schemas even after patching")

    if effort_hook is not None and task_params.enable_thinking is False:
        suffix = effort_hook.thinking_off_suffix(task_params)
        if suffix is not None:
            prompt += suffix

    if partial_assistant_content:
        prompt += "".join(hook.prefill_prefix for hook in template_hooks)
        prompt += partial_assistant_content

    return prompt


def apply_chat_template(
    tokenizer: TokenizerWrapper,
    task_params: TextGenerationTaskParams,
    served: ServedModel,
) -> str:
    messages: list[dict[str, ChatTemplateValue]] = []
    if task_params.chat_template_messages is not None:
        # Use pre-formatted messages that preserve tool_calls, thinking, etc.
        messages = task_params.chat_template_messages
    else:
        # Add system message (instructions) if present
        if task_params.instructions:
            messages.append({"role": "system", "content": task_params.instructions})

        # Convert input to messages
        for msg in task_params.input:
            if not msg.content:
                logger.warning("Received message with empty content, skipping")
                continue
            messages.append({"role": msg.role, "content": msg.content})

    prompt = render_chat_template(tokenizer, messages, task_params, served)
    logger.debug(prompt)

    return prompt


def system_prompt_token_count(
    task_params: TextGenerationTaskParams,
    tokenizer: TokenizerWrapper,
) -> int:
    """Approximate token count of the system prompt portion of the input."""
    parts: list[str] = []
    if task_params.chat_template_messages is not None:
        for msg in task_params.chat_template_messages:
            if msg.get("role") in ("system", "developer"):
                content = msg.get("content", "")
                if isinstance(content, str):
                    parts.append(content)
    else:
        if task_params.instructions:
            parts.append(task_params.instructions)
        for message in task_params.input:
            if message.role in ("system", "developer"):
                parts.append(message.content)
    if len(parts) == 0:
        return 0
    return len(tokenizer.encode(" ".join(parts), add_special_tokens=False))


def detect_thinking_prompt_suffix(prompt: str, tokenizer: TokenizerWrapper) -> bool:
    """
    Detect if prompt ends with a thinking opening tag that should be
    prepended to the output stream.
    """
    think_token = tokenizer.think_start

    return think_token is not None and prompt.rstrip().endswith(think_token)


def fix_unmatched_think_end_tokens(
    tokens: mx.array, tokenizer: TokenizerWrapper
) -> mx.array:
    if not tokenizer.has_thinking:
        return tokens
    assert tokenizer.think_start_tokens
    assert tokenizer.think_end_tokens
    think_start_tokens: list[int] = tokenizer.think_start_tokens
    think_end_tokens: list[int] = tokenizer.think_end_tokens
    token_list: list[int] = cast(list[int], tokens.tolist())
    result: list[int] = []

    depth = 0
    accumulated_think_start_length = 0
    accumulated_think_end_length = 0

    for token in token_list:
        if token == think_start_tokens[accumulated_think_start_length]:
            accumulated_think_start_length += 1
            if accumulated_think_start_length == len(think_start_tokens):
                depth += 1
                accumulated_think_start_length = 0

        elif token == think_end_tokens[accumulated_think_end_length]:
            accumulated_think_end_length += 1
            if accumulated_think_end_length == len(think_end_tokens):
                if depth == 0:
                    result.extend(think_start_tokens)
                else:
                    depth -= 1
                accumulated_think_end_length = 0

        else:
            accumulated_think_start_length = 0
            accumulated_think_end_length = 0

        result.append(token)
    return mx.array(result)


def set_wired_limit_for_model(model_bytes: int) -> None:
    """Let MLX wire as much memory as the device recommends, and warn if the model needs
    nearly all of it."""
    if not mx.metal.is_available():
        return

    max_recommended = int(mx.device_info()["max_recommended_working_set_size"])
    if model_bytes > 0.9 * max_recommended:
        logger.warning(
            f"Generating with a model that requires {model_bytes / 1024**2:.1f} MB "
            f"which is close to the maximum recommended size of {max_recommended / 1024**2:.1f} "
            "MB. This can be slow. See the documentation for possible work-arounds: "
            "https://github.com/ml-explore/mlx-lm/tree/main#large-models"
        )
    mx.set_wired_limit(max_recommended)
    logger.info(f"Wired limit set to {max_recommended / 1024**3:.1f} GiB")


def use_generation_stream_by_default() -> None:
    """Make mlx-lm's generation stream this thread's default GPU stream, so every GPU op the runner
    makes, mlx-lm's and exo's, runs on that one stream.

    With MLX_METAL_FAST_SYNCH, a GPU op that needs the result of one on another GPU stream spins on
    the GPU until it is there. In a tensor-parallel eval, whose GPU work also spins waiting on the
    communication stream, two GPU streams waiting on each other like this deadlock. exo's own ops
    (prefix cache copies, snapshots, trims) ran on the default stream while mlx-lm runs the model on
    its generation stream, so both streams met in the model's evals."""
    with mx.stream(generation_stream):
        stream = mx.default_stream(mx.default_device())
    mx.set_default_stream(stream)


def mx_barrier(group: mx.distributed.Group | None) -> None:
    if group is None:
        return
    mx.eval(
        mx.distributed.all_sum(
            mx.array(1.0), group=group, stream=mx.default_stream(mx.Device(mx.cpu))
        )
    )
