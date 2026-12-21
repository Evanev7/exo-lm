"""reasoning_effort and thinking off for the MiniMax M3 and M3.1 chat templates.

- M3.1 renders ``reasoning_effort`` as ``<effort>…</effort>`` in its system prompt and
  documents ``low``, ``medium``, ``high``, ``xhigh`` and ``max``. exo's ``none`` and
  ``minimal`` aren't among them. M3's template has no effort and ignores the variable.
- Both think adaptively by default (the model decides), and a turn without reasoning
  starts with a bare ``</mm:think>``.
  - M3's template has a ``thinking_mode`` switch: ``disabled`` says so in the system
    prompt and ends the generation prompt with ``</mm:think>``. exo sets it when a
    request turns thinking off. (``enabled`` would open the reasoning block in the prompt
    instead; exo leaves thinking on at the adaptive default.)
  - M3.1's template has no switch: exo ends the generation prompt with ``</mm:think>``,
    the prefix its system prompt names for thinking disabled.

So the effort hook is for templates that read ``reasoning_effort`` (M3.1's), and the
kwargs hook for those that read ``thinking_mode`` (M3's).
"""

from exo.engine.models.family import (
    ReasoningEffortHook,
    TemplateKwargsHook,
    template_contains,
)
from exo.types.text_generation import TextGenerationTaskParams

THINKING_OFF_SUFFIX = "</mm:think>"


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    """Unset or none -> none given (the template default); minimal -> low; low, medium,
    high and xhigh as they are. A request that only turns thinking on gets medium."""
    match task_params.reasoning_effort:
        case None:
            return "medium" if task_params.enable_thinking is True else None
        case "none":
            return None
        case "minimal" | "low":
            return "low"
        case "medium" | "high" | "xhigh":
            return task_params.reasoning_effort


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # M3.1's template has no thinking switch
    return THINKING_OFF_SUFFIX


def template_kwargs(task_params: TextGenerationTaskParams) -> dict[str, str]:
    if task_params.enable_thinking is False:
        return {"thinking_mode": "disabled"}
    return {}


HOOK = ReasoningEffortHook(
    applies_to=template_contains("reasoning_effort"),
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
KWARGS_HOOK = TemplateKwargsHook(
    applies_to=template_contains("thinking_mode"), kwargs=template_kwargs
)
