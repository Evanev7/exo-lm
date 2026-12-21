"""Every fixture's chat template, rendered with every reasoning setting a request can carry.

For each fixture with a Jinja template (tests/fixtures, written by scripts/fixtures.py), the
checkpoint's family and hooks are found as `exo-lm` finds them (from config.json and the
template, by `identify`), and each request is rendered through exo's own render path, whose
tokenizer carries the fixture's template. The templates are third-party: they are rendered
only as in production, by transformers' apply_chat_template, in its sandboxed Jinja
environment (jinja2's ImmutableSandboxedEnvironment).

Nothing may raise, and the prompt must show what the hooks chose: requests for which they
chose different values (an effort the template reads, a variable of its own) must render
differently, and each value must be one the template knows: in its place, a value no
template knows must either be refused (the template raises) or render otherwise, where a
template that silently renders the values it does not know as its default would render it
the same. A checkpoint that renders without a Jinja template (Kimi K3's Python encoder) has
no template to render: its hooks' values are checked against those they declare their
renderer accepts.
"""

import itertools
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from jinja2 import TemplateError
from mlx import nn
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_mlx_lm_tokenizer

from exo.engine.models.family import (
    ReasoningEffortHook,
    TemplateKwargsHook,
    TemplateMessagesHook,
)
from exo.engine.models.glm import reasoning as glm
from exo.engine.models.gpt_oss.family import FAMILY as GPT_OSS
from exo.engine.models.hy_v3 import reasoning as hy3
from exo.engine.models.hy_v4 import reasoning as hy4
from exo.engine.models.inkling import reasoning as inkling
from exo.engine.models.inkling.family import FAMILY as INKLING
from exo.engine.models.kimi import reasoning as kimi
from exo.engine.models.llama.family import FAMILY as LLAMA
from exo.engine.models.minimax import reasoning as minimax
from exo.engine.models.mistral_large4 import reasoning as mistral_large4
from exo.engine.models.mistral_large5 import reasoning as mistral_large5
from exo.engine.models.muse_spark import reasoning as muse
from exo.engine.models.qwen3 import reasoning as qwen
from exo.engine.models.registry import (
    ServedModel,
    checkpoint_model_type,
    family_for_checkpoint,
    identify,
)
from exo.engine.utils_mlx import apply_chat_template, load_checkpoint_tokenizer
from exo.types.common import ModelId
from exo.types.text_generation import (
    InputMessage,
    InputMessageContent,
    ReasoningEffort,
    TextGenerationTaskParams,
)
from tests.tiny import _write_tokenizer

FIXTURES = Path(__file__).parent / "fixtures"
EFFORTS: list[ReasoningEffort | None] = [
    None,
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
]
THINKING: list[bool | None] = [None, True, False]
# A value no template knows
UNKNOWN = "no-such-level"

Hooks = tuple[
    ReasoningEffortHook | None,
    tuple[TemplateKwargsHook, ...],
    tuple[TemplateMessagesHook, ...],
]
_NONE: Hooks = (None, (), ())
# The hooks each fixture gets (its reasoning-effort hook, kwargs hooks and messages
# hooks), by its directory under tests/fixtures: the spec. A fixture without a template
# is of a checkpoint layout (its repo's template, not fetched, gets the hooks of the
# template it is a copy of), or renders in Python (Kimi K3).
EXPECTED_HOOKS: dict[str, Hooks] = {
    "MiniMaxAI__MiniMax-M3": (None, (minimax.KWARGS_HOOK,), ()),
    "MiniMaxAI__MiniMax-M3.1-Flash": (minimax.HOOK, (), ()),
    "Qwen__Qwen3.5-35B-A3B": _NONE,
    "Qwen__Qwen3.6-35B-A3B": _NONE,
    "Qwen__Qwen3.8-Flash-Next": (qwen.QWEN3_8_HOOK, (), ()),
    "Qwen__Qwen4-35B-A3B": (qwen.QWEN4_HOOK, (), ()),
    "TensorFold__Qwen3.8-Flash-Next-MLX-4bit": _NONE,
    "XiaomiMiMo__MiMo-V2.6-Flash-RL": _NONE,
    "meta-models__Muse-Glimmer-1.5-30B": (muse.HOOK, (), ()),
    "meta-models__Muse-Glimmer-30B": (None, (muse.KWARGS_HOOK,), ()),
    "mistralai__Mistral-Large-4-1T-A52B": (mistral_large4.HOOK, (), ()),
    "mlx-community__Meta-Llama-3.1-8B-Instruct-4bit": (
        None,
        (),
        LLAMA.template_messages_hooks,
    ),
    "mlx-community__MiMo-V2.6-Flash-RL-mxfp4-q8": _NONE,
    "mlx-community__Mistral-Large-4-1T-A52B-Text-4bit": (mistral_large4.HOOK, (), ()),
    "mlx-community__Muse-Glimmer-1.5-30B-MLX-4bit": (muse.HOOK, (), ()),
    "mlx-community__Muse-Spark-Open-816B-A42B-4bit": (muse.HOOK, (), ()),
    "mlx-community__NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp": (
        mistral_large5.HOOK,
        (),
        (),
    ),
    "mlx-community__Qwen3.8-Flash-Next-OptiQ-2bit": _NONE,
    "mlx-community__Qwen4-35B-A3B-4bit": (qwen.QWEN4_HOOK, (), ()),
    "mlx-community__Qwen4-35B-A3B-8bit": _NONE,
    "mlx-community__Qwen4-35B-A3B-oQ4e-mtp": _NONE,
    "moonshotai__Kimi-K2.5": _NONE,
    "moonshotai__Kimi-K3": (None, (kimi.KWARGS_HOOK,), ()),
    "moonshotai__Kimi-K3.1-Pro": (None, (kimi.KWARGS_HOOK,), ()),
    "nace-ai__Hy4-flash-MLX-4bit": _NONE,
    "openai__gpt-oss-20b": (None, (), GPT_OSS.template_messages_hooks),
    "tencent__Hy3": (hy3.HOOK, (), ()),
    "tencent__Hy4-flash": (hy4.HOOK, (), ()),
    "thinkingmachines__Inkling": (inkling.HOOK, (), INKLING.template_messages_hooks),
    "zai-org__GLM-5.2": (glm.GLM_5_2_HOOK, (), ()),
    "zai-org__GLM-5.3": (glm.GLM_5_3_HOOK, (), ()),
    "zai-org__GLM-5.3-Flash": (glm.GLM_5_3_HOOK, (), ()),
}


def _fixtures(with_template: bool) -> list[str]:
    return sorted(
        path.name
        for path in FIXTURES.iterdir()
        if (path / "config.json").is_file()
        and (path / "chat_template.jinja").is_file() == with_template
    )


@dataclass(frozen=True)
class Checkpoint:
    # Its directory under tests/fixtures
    name: str
    tokenizer: TokenizerWrapper
    served: ServedModel


def _hooks(served: ServedModel) -> Hooks:
    return (
        served.reasoning_effort_hook,
        served.template_kwargs_hooks,
        served.template_messages_hooks,
    )


def test_every_fixture_has_expected_hooks() -> None:
    on_disk = {path.parent.name for path in FIXTURES.glob("*/config.json")}
    assert on_disk == set(EXPECTED_HOOKS)


def _identify(directory: Path, tokenizer: TokenizerWrapper) -> ServedModel:
    model_type = checkpoint_model_type(directory)
    return identify(
        family_for_checkpoint(directory),
        # No architecture: the hooks are chosen by model_type and template alone
        nn.Module(),
        tokenizer,
        model_type=model_type,
        model_id=ModelId(directory.name),
    )


@pytest.fixture(scope="module", params=_fixtures(with_template=True))
def checkpoint(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Checkpoint:
    """The fixture as a checkpoint without weights: its config.json, and a tokenizer of
    single characters whose chat template is the fixture's, loaded as exo loads one."""
    fixture = FIXTURES / str(request.param)
    directory = tmp_path_factory.mktemp("hooks") / fixture.name
    directory.mkdir()
    shutil.copy(fixture / "config.json", directory / "config.json")
    _write_tokenizer(directory)
    tokenizer_config_path = directory / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text())
    tokenizer_config["chat_template"] = (fixture / "chat_template.jinja").read_text()
    tokenizer_config_path.write_text(json.dumps(tokenizer_config))
    tokenizer = load_checkpoint_tokenizer(directory)
    return Checkpoint(fixture.name, tokenizer, _identify(directory, tokenizer))


@pytest.fixture(scope="module")
def no_template(tmp_path_factory: pytest.TempPathFactory) -> TokenizerWrapper:
    """A tokenizer without a chat template, as Kimi K3's is to Jinja."""
    directory = tmp_path_factory.mktemp("no_template")
    _write_tokenizer(directory)
    tokenizer_config_path = directory / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text())
    del tokenizer_config["chat_template"]
    tokenizer_config_path.write_text(json.dumps(tokenizer_config))
    tokenizer = load_mlx_lm_tokenizer(directory)
    assert tokenizer.chat_template is None
    return tokenizer


def _request(
    effort: ReasoningEffort | None, thinking: bool | None
) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId("fixture"),
        instructions=InputMessageContent("Answer briefly."),
        input=[InputMessage(role="user", content=InputMessageContent("Hi there"))],
        reasoning_effort=effort,
        enable_thinking=thinking,
    )


def _chosen(served: ServedModel, request: TextGenerationTaskParams) -> object:
    """What the hooks chose for the request: the effort the template is given, and the
    template variables of their own. None where they chose nothing (the template's
    default, which may be one of the values chosen for other requests)."""
    hook = served.reasoning_effort_hook
    effort = None if hook is None else hook.template_effort(request)
    kwargs: dict[str, str] = {}
    for kwargs_hook in served.template_kwargs_hooks:
        kwargs.update(kwargs_hook.kwargs(request))
    if effort is None and not kwargs:
        return None
    return (effort, tuple(sorted(kwargs.items())))


def _unknown_effort(
    template_effort: Callable[[TextGenerationTaskParams], str | None],
) -> Callable[[TextGenerationTaskParams], str | None]:
    def unknown(request: TextGenerationTaskParams) -> str | None:
        return None if template_effort(request) is None else UNKNOWN

    return unknown


def _unknown_kwargs(
    kwargs: Callable[[TextGenerationTaskParams], dict[str, str]],
) -> Callable[[TextGenerationTaskParams], dict[str, str]]:
    def unknown(request: TextGenerationTaskParams) -> dict[str, str]:
        return dict.fromkeys(kwargs(request), UNKNOWN)

    return unknown


def _choosing_unknown_values(served: ServedModel) -> ServedModel:
    """The served model with every value its hooks choose replaced by UNKNOWN."""
    hook: ReasoningEffortHook | None = served.reasoning_effort_hook
    kwargs_hooks: tuple[TemplateKwargsHook, ...] = served.template_kwargs_hooks
    return replace(
        served,
        reasoning_effort_hook=None
        if hook is None
        else replace(hook, template_effort=_unknown_effort(hook.template_effort)),
        template_kwargs_hooks=tuple(
            replace(kwargs_hook, kwargs=_unknown_kwargs(kwargs_hook.kwargs))
            for kwargs_hook in kwargs_hooks
        ),
    )


def test_a_fixture_gets_its_hooks(checkpoint: Checkpoint) -> None:
    assert _hooks(checkpoint.served) == EXPECTED_HOOKS[checkpoint.name]


def test_every_request_renders(checkpoint: Checkpoint) -> None:
    for effort, thinking in itertools.product(EFFORTS, THINKING):
        apply_chat_template(
            checkpoint.tokenizer, _request(effort, thinking), checkpoint.served
        )


@pytest.mark.parametrize("thinking", [None, True])
def test_the_prompt_shows_what_the_hooks_chose(
    checkpoint: Checkpoint, thinking: bool | None
) -> None:
    """With thinking on (or left to the template), requests the hooks chose different
    values for render different prompts, requests they chose the same for the same, and
    no value they chose renders as one the template does not know. (With thinking off a
    template may ignore the effort.)"""
    choosing_unknown = _choosing_unknown_values(checkpoint.served)
    prompts: dict[object, set[str]] = {}
    for effort in EFFORTS:
        request = _request(effort, thinking)
        chosen = _chosen(checkpoint.served, request)
        if chosen is None:
            continue
        prompt = apply_chat_template(checkpoint.tokenizer, request, checkpoint.served)
        prompts.setdefault(chosen, set()).add(prompt)
        try:
            unknown = apply_chat_template(
                checkpoint.tokenizer, request, choosing_unknown
            )
        except TemplateError:
            # The template refuses values it does not know, so it knows the chosen one
            continue
        assert prompt != unknown, f"{chosen} renders as a value the template ignores"
    for chosen, rendered in prompts.items():
        assert len(rendered) == 1, f"{chosen} rendered {len(rendered)} ways"
    distinct = {prompt for rendered in prompts.values() for prompt in rendered}
    assert len(distinct) == len(prompts), f"{sorted(map(str, prompts))} render alike"


@pytest.mark.parametrize("directory", _fixtures(with_template=False))
def test_a_renderer_without_a_template_gets_values_it_accepts(
    directory: str, no_template: TokenizerWrapper
) -> None:
    """Every value a hook gives a renderer that is not Jinja is one it declares that
    renderer accepts; a hook for such a checkpoint must declare them. (Most of these
    fixtures are of checkpoint layouts, without the template their repo has.)"""
    served = _identify(FIXTURES / directory, no_template)
    assert _hooks(served) == EXPECTED_HOOKS[directory]
    for hook in served.template_kwargs_hooks:
        assert hook.renderer_accepts, "a hook for a renderer without a template"
        for effort, thinking in itertools.product(EFFORTS, THINKING):
            for name, value in hook.kwargs(_request(effort, thinking)).items():
                assert value in hook.renderer_accepts[name], (effort, thinking)
