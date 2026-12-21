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

from exo.engine.models.family import ReasoningEffortHook
from exo.types.text_generation import (
    ReasoningEffort,
    TextGenerationTaskParams,
    resolve_reasoning_params,
)

# Substrings of the (lowercased) ids of the family's checkpoints, quantisations and
# fine-tunes: mistralai/NemoChonk-Nano-95B-A7B-Preview, NemoChonk-Flash-422B-A24B-Preview,
# mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp, .../Mistral-5-Nano-95B-MLX-64GB,
# ... Not a bare "mistral-5", which other models' ids contain (Mistral-5-from-Mixtral-...).
MODEL_ID_SUBSTRINGS = ("nemochonk", "mistral-5-nano", "mistral-5-flash")

_EFFORT: dict[ReasoningEffort, str] = {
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
    applies_to=applies_to,
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
