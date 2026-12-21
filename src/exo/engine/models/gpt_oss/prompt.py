from typing import Any

from exo.engine.models.family import template_contains

# For the Harmony templates, which render an assistant message's reasoning from its
# `thinking`
applies_to = template_contains("message.thinking")


def prepare_template_messages(formatted_messages: list[dict[str, Any]]) -> None:
    # Put reasoning content in thinking block for GPT OSS
    for msg in formatted_messages:
        if msg.get("role") == "assistant" and "thinking" not in msg:
            rc = msg.get("reasoning_content")
            if isinstance(rc, str) and rc:
                msg["thinking"] = rc
