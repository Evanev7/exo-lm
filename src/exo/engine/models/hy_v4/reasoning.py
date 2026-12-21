"""reasoning_effort for Hy4-flash's chat template.

The template understands exactly two values and raises on any other:

- ``high`` (its default): the generation prompt opens the reasoning block
  (``<think:opensource>``), and the system prompt gets
  ``<｜reasoning_mode:opensource｜>reasoning_effort:high``;
- ``no_think``: the generation prompt closes it (``<think:opensource></think:opensource>``).

Hy3's hook (hy_v3/reasoning.py) maps exo's lower levels to ``low``, which this template
refuses, and leaves an unset level to a default that does not think, where Hy4-flash's
does.
"""

from exo.engine.models.family import ReasoningEffortHook
from exo.engine.models.hy_v4.model_ids import is_hy4_flash_model_id
from exo.types.text_generation import (
    TextGenerationTaskParams,
    resolve_reasoning_params,
)


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    return is_hy4_flash_model_id(task_params.model)


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    """Unset -> the template's default (high); none -> no_think; every other level ->
    high. A request that sets only enable_thinking gets high (on) or no_think (off)."""
    effort, _thinking = resolve_reasoning_params(
        task_params.reasoning_effort, task_params.enable_thinking
    )
    match effort:
        case None:
            return None
        case "none":
            return "no_think"
        case "minimal" | "low" | "medium" | "high" | "xhigh":
            return "high"


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # no_think already closes the reasoning block in the generation prompt.
    return None


HOOK = ReasoningEffortHook(
    applies_to=applies_to,
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
