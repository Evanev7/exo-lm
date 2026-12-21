"""reasoning_effort for the GLM-5.2 and GLM-5.3 chat templates.

Both templates understand only part of exo's effort vocabulary and render every other
value as "Reasoning Effort: Max":

- GLM-5.2: "high" -> High; anything else -> Max. ``enable_thinking=false`` renders
  ``<think></think>`` and no effort line.
- GLM-5.3 and GLM-5.3-Flash: "low" / "high" -> Low / High; anything else -> Max. There is
  no ``enable_thinking`` switch: the generation prompt always opens ``<think>``.

Each hook is for the template whose effort line it was written for, told apart by the test
that line makes of ``reasoning_effort``. GLM-4.x templates have no effort line, and get no
hook.

A request that only turns thinking on (``enable_thinking=True`` without a level) runs at
High, as "medium" does; without the mapping it would run at the templates' default, Max.
"""

from exo.engine.models.family import ReasoningEffortHook, template_contains
from exo.types.text_generation import TextGenerationTaskParams


def _effort(task_params: TextGenerationTaskParams, has_low: bool) -> str | None:
    """None or xhigh -> the template's default (Max); medium/high -> High; none,
    minimal, low -> Low where the template has it (GLM-5.2's has not: High). A request that
    only turns thinking on counts as medium (High)."""
    effort = task_params.reasoning_effort
    if effort is None and task_params.enable_thinking is True:
        effort = "medium"
    match effort:
        case None | "xhigh":
            return None
        case "medium" | "high":
            return "high"
        case "none" | "minimal" | "low":
            return "low" if has_low else "high"


def _glm_5_2_effort(task_params: TextGenerationTaskParams) -> str | None:
    return _effort(task_params, has_low=False)


def _glm_5_3_effort(task_params: TextGenerationTaskParams) -> str | None:
    return _effort(task_params, has_low=True)


def _no_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # GLM-5.2's template turns thinking off itself (enable_thinking=false)
    return None


def _close_thinking(_task_params: TextGenerationTaskParams) -> str | None:
    """GLM-5.3 has no non-thinking mode in its template: close the reasoning block the
    way GLM-5.2's template does for enable_thinking=false (``<think></think>``)."""
    return "</think>"


GLM_5_2_HOOK = ReasoningEffortHook(
    applies_to=template_contains("reasoning_effort == 'high'"),
    template_effort=_glm_5_2_effort,
    thinking_off_suffix=_no_suffix,
)
GLM_5_3_HOOK = ReasoningEffortHook(
    applies_to=template_contains("reasoning_effort in ['low', 'high']"),
    template_effort=_glm_5_3_effort,
    thinking_off_suffix=_close_thinking,
)
