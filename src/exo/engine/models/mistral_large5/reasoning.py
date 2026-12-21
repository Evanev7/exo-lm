"""reasoning_effort for Mistral 5 (NemoChonk)'s chat template.

The template the mlx-community conversions ship (NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp)
writes the effort into ``[MODEL_SETTINGS]{"reasoning_effort": ...}`` as given, after
turning "none" and "minimal" into "low"; unset, it gives "high" ("low" with thinking off).
It raises on nothing, so an effort the model was not trained on would reach it as is.

The model was trained on "low", "high" and "max" (default "high"): the official
checkpoint's tekken.json lists exactly those (model_settings_builder.reasoning_effort,
which mistral_common checks requests against, out of its ReasoningEffort enum's none /
minimal / low / medium / high / xhigh / max), as does mistralai's model card. So exo's
levels are clamped onto them: "none", "minimal" and "low" give "low"; "medium" and "high"
give "high", the default; "xhigh" gives "max".

There is no way to turn reasoning off ("none" is not a trained value, and the template has
no switch), so a request that turns thinking off gets "low" and still reasons briefly.
Unset leaves the template's default.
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
    "medium": "high",
    "high": "high",
    "xhigh": "max",
}


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    """exo's level clamped onto the model's; None (the template's default, "high") when
    unset. A request that only turns thinking off gets "low"."""
    effort, _thinking = resolve_reasoning_params(
        task_params.reasoning_effort, task_params.enable_thinking
    )
    return None if effort is None else _EFFORT[effort]


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # No way to turn reasoning off: the request gets "low" instead.
    return None


HOOK = ReasoningEffortHook(
    # The template raises on nothing: it is told by the variable it reads
    applies_to=template_contains("reasoning_effort"),
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
