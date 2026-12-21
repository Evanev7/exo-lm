"""reasoning_effort for Kimi K3 and K3.1.

K3's tokenizer renders its prompts with the checkpoint's encoding_k3.py, not a Jinja
template, and takes the effort as ``thinking_effort``: ``low``, ``high`` or ``max``, which
it writes into an internal system message. It defaults to ``max`` and fails an assertion on
any other value (its message also names ``medium``, which the encoding rejects), so exo's
levels are mapped onto those three: ``none``, ``minimal`` and ``low`` give ``low``,
``medium`` and ``high`` give ``high``, and ``xhigh`` gives ``max``. Unset leaves the default.

With thinking off the encoding ignores the effort, so none is given. ``none`` normally comes
with thinking off; a request that sets it with enable_thinking=true still thinks, at ``low``.

Thinking itself is switched by the renderer's ``thinking`` argument, which exo already
passes (as for DeepSeek), so only the effort needs this hook. It is a template-kwargs hook
rather than a reasoning-effort hook: the encoding ignores ``reasoning_effort``, which exo
still passes as it is, and a fine-tune whose id names Kimi K3 but ships another family's
Jinja template ignores ``thinking_effort`` in turn, and keeps that family's effort hook.
"""

from exo.engine.models.family import TemplateKwargsHook
from exo.types.text_generation import ReasoningEffort, TextGenerationTaskParams

# Substrings of the (lowercased) ids of K3 and K3.1: moonshotai/Kimi-K3-Pro,
# moonshotai/Kimi-K3.1-Pro, mlx-community/Kimi-K3.1-Pro-4bit, ...
MODEL_ID_SUBSTRINGS = ("kimi-k3",)

_THINKING_EFFORT: dict[ReasoningEffort, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
}


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    model_id = task_params.model.lower()
    return any(substring in model_id for substring in MODEL_ID_SUBSTRINGS)


def template_kwargs(task_params: TextGenerationTaskParams) -> dict[str, str]:
    effort = task_params.reasoning_effort
    if effort is None or task_params.enable_thinking is False:
        return {}
    return {"thinking_effort": _THINKING_EFFORT[effort]}


KWARGS_HOOK = TemplateKwargsHook(applies_to=applies_to, kwargs=template_kwargs)
