from typing import Any

import httpx

MAX_TOKENS = 16
# A completion's tokens: a few, after the prompt is scored
COMPLETION_MAX_TOKENS = 4
# The likeliest tokens a completion reports at each position, of the prompt and generated
COMPLETION_LOGPROBS = 5
MESSAGES = [{"role": "user", "content": "Name one colour."}]


def chat_request(model: str, **changes: object) -> dict[str, object]:
    """A greedy (temperature 0) and short chat completion: what one server answers it,
    another must."""
    return {
        "model": model,
        "messages": MESSAGES,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        **changes,
    }


def completion_request(
    model: str, prompt: str | list[int], **changes: object
) -> dict[str, object]:
    """A greedy (temperature 0) and short completion of the prompt as it is, which reports
    the log-probabilities at every position of the prompt and of each token it generates:
    what one server answers it, another must."""
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": COMPLETION_MAX_TOKENS,
        "temperature": 0,
        "logprobs": COMPLETION_LOGPROBS,
        "prompt_logprobs": COMPLETION_LOGPROBS,
        **changes,
    }


def ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == httpx.codes.OK, response.text
    body: dict[str, Any] = response.json()
    return body


def said(message: dict[str, Any]) -> tuple[str, str]:
    """What a chat message or delta holds: its thinking, and its answer."""
    return message.get("reasoning_content") or "", message.get("content") or ""
