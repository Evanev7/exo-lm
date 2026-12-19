"""What a request is told when it ends with an error, and the stable code that says why.

A failed request ends with one short sentence for the user; the details (MLX's own error,
say) stay in the log. API clients get a stable code with it, which they can act on without
parsing the sentence. The code is looked up from the sentence where the API answers.
"""

import re
from typing import Literal

# Why a request ended with an error. Stable: clients match them.
GenerationErrorCode = Literal[
    # Another rank of the model disconnected or stopped answering
    "device_left",
    # The model ran out of GPU memory
    "out_of_memory",
    # The GPU timed out
    "gpu_timeout",
    # The model stopped making progress
    "model_stalled",
    # The model failed in some other way
    "model_failed",
    # The request's stream ended without the reply finishing
    "interrupted",
    # The prompt and max_tokens don't fit in the model's context window (OpenAI's code)
    "context_length_exceeded",
    # The request can't be run as it is (its chat template can't render it, say)
    "invalid_request",
]

DEVICE_DISCONNECTED = (
    "A device serving this model disconnected before the reply finished."
)
OUT_OF_MEMORY = (
    "A device serving this model ran out of GPU memory before the reply finished."
)
GPU_TIMEOUT = (
    "The GPU of a device serving this model timed out before the reply finished."
)
MODEL_STALLED = "The model stopped responding before the reply finished."
MODEL_FAILED = "The model stopped unexpectedly before the reply finished."
# Followed by what the model's own error says
MODEL_FAILED_BECAUSE = "The model stopped before the reply finished: "
INTERRUPTED = "The model stopped serving this request before it finished"
# Followed by the numbers: OpenAI's words, which clients and tools recognise
CONTEXT_LENGTH_EXCEEDED = "This model's maximum context length is "
# Followed by what was wrong with the request
INVALID_REQUEST = "This request can't be run on this model: "

_CODES: dict[str, GenerationErrorCode] = {
    DEVICE_DISCONNECTED: "device_left",
    OUT_OF_MEMORY: "out_of_memory",
    GPU_TIMEOUT: "gpu_timeout",
    MODEL_STALLED: "model_stalled",
    MODEL_FAILED: "model_failed",
    INTERRUPTED: "interrupted",
}
_PREFIX_CODES: tuple[tuple[str, GenerationErrorCode], ...] = (
    (MODEL_FAILED_BECAUSE, "model_failed"),
    (CONTEXT_LENGTH_EXCEEDED, "context_length_exceeded"),
    (INVALID_REQUEST, "invalid_request"),
)


def generation_error_code(message: str) -> GenerationErrorCode | None:
    """The code of a request's error message, None for a message exo doesn't know"""
    if (code := _CODES.get(message)) is not None:
        return code
    return next(
        (code for prefix, code in _PREFIX_CODES if message.startswith(prefix)), None
    )


# A file path: its folders (which can name the user) are left out of what the user is told
_PATH = re.compile(r"(?<![\w:/.~])~?(?:/[^\s/'\"`:,;()]+)+/?")
# The longest error detail passed on to the user
_MAX_DETAIL = 160


def user_facing_detail(error: str) -> str:
    """An error's first line, fit to tell a user: at most 160 characters, and with only the
    file name of any path in it."""
    line = next((line.strip() for line in error.splitlines() if line.strip()), "")
    line = _PATH.sub(_file_name, line)
    if len(line) > _MAX_DETAIL:
        line = line[: _MAX_DETAIL - 1].rstrip() + "…"
    return line


def _file_name(path: re.Match[str]) -> str:
    parts = [part for part in path.group(0).split("/") if part]
    # A single part ("/v1", say) names no folder; a longer path is cut to its file name
    return path.group(0) if len(parts) <= 1 else parts[-1]
