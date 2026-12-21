from typing import Any

import httpx

MAX_TOKENS = 16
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


def ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == httpx.codes.OK, response.text
    body: dict[str, Any] = response.json()
    return body


def said(message: dict[str, Any]) -> tuple[str, str]:
    """What a chat message or delta holds: its thinking, and its answer."""
    return message.get("reasoning_content") or "", message.get("content") or ""
