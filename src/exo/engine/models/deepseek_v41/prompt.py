import re
from typing import Any, cast

from exo.types.text_generation import TextGenerationTaskParams

# exo's reasoning efforts on the encoder's numeric 1-100 scale, where its names are "low" =
# 50, "high" = 75 and "max" = 100. DeepSeek names no medium: 62 is exo's choice, halfway
# between low and high. "minimal" is the encoder's "low", the least it names. A request
# with no effort gets None, which the encoder renders as its default, "high".
_EFFORT: dict[str, str | int] = {
    "minimal": "low",
    "low": "low",
    "medium": 62,
    "high": "high",
    "xhigh": "max",
}


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    """For a loaded model with no model_type: this family's model has one, so its encoder
    is picked by model_types and this is not asked."""
    return "deepseek-v4.1" in task_params.model.lower()


def reasoning_effort(task_params: TextGenerationTaskParams) -> str | int | None:
    effort = task_params.reasoning_effort
    if effort is None or effort == "none":
        return None
    return _EFFORT[effort]


def _strip_thinking_markers(content: str) -> str:
    """Remove `<think>...</think>` blocks and stray think tags from an earlier assistant
    turn's content (the encoder renders reasoning from `reasoning_content`)."""
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    return cleaned.replace("<think>", "").replace("</think>", "")


def encode_prompt(
    formatted_messages: list[dict[str, Any]], task_params: TextGenerationTaskParams
) -> str:
    """DeepSeek V4.1's prompt, from DeepSeek's encoder (the model card names it as the
    prompt format; the repository's Jinja template is a community port of it)."""
    from exo.engine.models.deepseek_v41.encoding import encode_messages

    messages = [dict(message) for message in formatted_messages]
    for message in messages:
        if message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = _strip_thinking_markers(content)
    if task_params.tools:
        # The encoder renders tools with a system message: the leading one (exo has already
        # merged every system and developer message into it), or a new empty one (as the
        # repository's chat template does).
        if messages and messages[0].get("role") == "system":
            messages[0]["tools"] = task_params.tools
        else:
            messages.insert(
                0, {"role": "system", "content": "", "tools": task_params.tools}
            )
    return cast(
        str,
        encode_messages(
            messages,
            thinking_mode="chat"
            if task_params.enable_thinking is False
            else "thinking",
            reasoning_effort=reasoning_effort(task_params),
        ),
    )
