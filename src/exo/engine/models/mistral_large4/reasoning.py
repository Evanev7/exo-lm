"""reasoning_effort for Mistral Large 4's chat template.

The template (mistralai/Mistral-Large-4-1T-A52B's, and the mlx-community conversions')
accepts only "low", "medium" and "high", defaults to "high" and raises on any other value,
so "none", "minimal" and "xhigh" made requests fail. It writes the effort into
``[MODEL_SETTINGS]{"reasoning_effort": ...}``, the values the model was trained on: the
checkpoint's tekken.json lists the same three (model_settings_builder.reasoning_effort).

Neither the template nor the model card has a way to turn reasoning off (no switch, and it
ignores enable_thinking; "none" is not among the trained values), so the model can't reason
less than "low": exo's "none" (also what a request that turns thinking off resolves to) and
"minimal" give "low", and such a request still reasons briefly. "xhigh" gives "high". Unset
leaves the template's default.
"""

from exo.engine.models.family import ReasoningEffortHook, template_contains
from exo.types.text_generation import (
    ReasoningEffort,
    TextGenerationTaskParams,
    resolve_reasoning_params,
)

_EFFORT: dict[ReasoningEffort, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
}


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    """exo's level mapped onto the template's; None (the template's default, "high")
    when unset. A request that only turns thinking off gets "low"."""
    effort, _thinking = resolve_reasoning_params(
        task_params.reasoning_effort, task_params.enable_thinking
    )
    return None if effort is None else _EFFORT[effort]


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # No way to turn reasoning off: the request gets "low" instead.
    return None


HOOK = ReasoningEffortHook(
    # The message the template raises on any other value
    applies_to=template_contains(
        'reasoning_effort must be one of "low", "medium", "high"'
    ),
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
