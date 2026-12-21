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

Each hook is for the template whose values it maps onto, told apart by the message that
template raises on any other value. Qwen3.5's and Qwen3.6's templates read no effort, and
get no hook.
"""

from collections.abc import Callable, Mapping

from exo.engine.models.family import ReasoningEffortHook, template_contains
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


def _template_effort(
    efforts: Mapping[ReasoningEffort, str],
) -> Callable[[TextGenerationTaskParams], str | None]:
    def template_effort(task_params: TextGenerationTaskParams) -> str | None:
        """exo's level mapped onto the template's; None (the template's default) when
        unset or when thinking is off."""
        effort = task_params.reasoning_effort
        if effort is None or task_params.enable_thinking is False:
            return None
        return efforts[effort]

    return template_effort


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # The template turns thinking off itself (enable_thinking=false)
    return None


QWEN3_8_HOOK = ReasoningEffortHook(
    applies_to=template_contains(
        "Supported types are xhigh (default), medium, and low"
    ),
    template_effort=_template_effort(_QWEN3_8_EFFORT),
    thinking_off_suffix=thinking_off_suffix,
)
QWEN4_HOOK = ReasoningEffortHook(
    applies_to=template_contains("Supported efforts are xhigh, high, low and off"),
    template_effort=_template_effort(_QWEN4_EFFORT),
    thinking_off_suffix=thinking_off_suffix,
)
