"""reasoning_effort for the Qwen3.8 and Qwen4 chat templates.

Qwen3.8 (Qwen3.8-27B and Qwen3.8-Flash-Next share its template byte for byte): with
thinking on, the template accepts only "xhigh" (its default, which also adds an
instruction to think carefully), "medium" and "low" (which adds an instruction to keep
thinking brief), and raises on any other value, so "minimal" and "high" made requests fail.
With thinking off it ignores the effort.

Qwen4 (Qwen4-35B-A3B's tokenizer-compat template, which the mlx-community conversions
ship): the template accepts only "xhigh", "high" (its default), "low" and "off", writes
"Reasoning effort is set to <effort>." into its system turn, and raises when the effort
contradicts enable_thinking (an effort other than "off" with thinking off, "off" with
thinking on). With thinking off exo gives it no effort, and the template sets "off" itself.
"medium" goes to "high", the template's default.

"none" normally comes with thinking off. A request that sets it with enable_thinking=true
still thinks (the template is told enable_thinking), at "low", the least effort of either.
"""

from exo.engine.models.family import ReasoningEffortHook
from exo.types.text_generation import ReasoningEffort, TextGenerationTaskParams

_QWEN3_8_EFFORT: dict[ReasoningEffort, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
}
_QWEN4_EFFORT: dict[ReasoningEffort, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
}


def _is_qwen3_8(model: str) -> bool:
    return "qwen3.8" in model or "qwen-3.8" in model


def _is_qwen4(model: str) -> bool:
    return "qwen4" in model


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    model = task_params.model.lower()
    return _is_qwen3_8(model) or _is_qwen4(model)


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    """exo's level mapped onto the template's; None (the template's default) when unset or
    when thinking is off."""
    effort = task_params.reasoning_effort
    if effort is None or task_params.enable_thinking is False:
        return None
    if _is_qwen3_8(task_params.model.lower()):
        return _QWEN3_8_EFFORT[effort]
    return _QWEN4_EFFORT[effort]


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # The template turns thinking off itself (enable_thinking=false)
    return None


HOOK = ReasoningEffortHook(
    applies_to=applies_to,
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
