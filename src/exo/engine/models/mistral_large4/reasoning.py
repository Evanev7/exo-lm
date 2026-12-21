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

from exo.engine.models.family import ReasoningEffortHook
from exo.types.text_generation import (
    ReasoningEffort,
    TextGenerationTaskParams,
    resolve_reasoning_params,
)

# Substrings of the (lowercased) ids of the family's checkpoints, quantisations and
# fine-tunes: mistralai/Mistral-Large-4-1T-A52B, mlx-community/Mistral-Large-4-1T-A52B-Text-4bit,
# ... Mistral Large 2 and 3 (Mistral-Large-Instruct-2407, Mistral-Large-3-675B-...) are
# other families, with other templates.
MODEL_ID_SUBSTRINGS = ("mistral-large-4",)

_EFFORT: dict[ReasoningEffort, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
}


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    model_id = task_params.model.lower()
    return any(substring in model_id for substring in MODEL_ID_SUBSTRINGS)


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
    applies_to=applies_to,
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
