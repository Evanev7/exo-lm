"""reasoning_effort for the Muse Spark and Muse Glimmer chat templates.

The Muse Spark and Muse Glimmer 1.5 templates take ``reasoning_effort``: ``low``,
``medium``, ``high`` and ``xhigh`` (rendered as "Reasoning strength: 8/32/256/512." in the
system message), default to ``xhigh`` and raise on any other value. Muse Glimmer 1.0's
template takes the same four levels as ``reasoning_strength`` instead, renders the word
("Reasoning strength: high.") and defaults to ``high``; it ignores ``reasoning_effort``, as
the others ignore ``reasoning_strength``, so both are given.

Neither the templates nor the model cards have a way to turn reasoning off (no switch, and
no documented prompt without a reasoning message), so the model can't reason less than
``low``: exo's ``none`` (also what a request that turns thinking off resolves to) and
``minimal`` give ``low``, and such a request still gets a short reasoning message. Unset
leaves the template's default.

Glimmer 1.0 and 1.5 share a model_type: the hooks tell their templates apart, the effort
hook by the message the Spark and 1.5 templates raise on another value, the kwargs hook by
the variable 1.0's reads.
"""

from exo.engine.models.family import (
    ReasoningEffortHook,
    TemplateKwargsHook,
    template_contains,
)
from exo.types.text_generation import TextGenerationTaskParams


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    match task_params.reasoning_effort:
        case None:
            return None
        case "none" | "minimal" | "low":
            return "low"
        case "medium" | "high" | "xhigh":
            return task_params.reasoning_effort


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    return None


def template_kwargs(task_params: TextGenerationTaskParams) -> dict[str, str]:
    """Muse Glimmer 1.0's name for the effort."""
    effort = template_effort(task_params)
    return {} if effort is None else {"reasoning_strength": effort}


HOOK = ReasoningEffortHook(
    applies_to=template_contains("Expected one of: low, medium, high, xhigh."),
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
KWARGS_HOOK = TemplateKwargsHook(
    applies_to=template_contains("reasoning_strength"), kwargs=template_kwargs
)
