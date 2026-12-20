"""Why a request ends with an error: one variant per reason, each holding what it takes to
say so.

A failed request ends with one short sentence for the user (`message`); the details (MLX's own
error, say) stay in the log. API clients get a stable code with it (`code`), which they can
act on without parsing the sentence.
"""

import re
from dataclasses import dataclass
from typing import Literal, assert_never


@dataclass(frozen=True)
class DeviceLeft:
    """Another rank of the model disconnected or stopped answering"""


@dataclass(frozen=True)
class OutOfMemory:
    """The model ran out of GPU memory"""


@dataclass(frozen=True)
class GpuTimeout:
    pass


@dataclass(frozen=True)
class ModelStalled:
    """The model stopped making progress"""


@dataclass(frozen=True)
class ModelFailed:
    """The model failed in some other way"""

    # What its own error says, fit to tell a user (user_facing_detail); "" if nothing is
    detail: str


@dataclass(frozen=True)
class Interrupted:
    """The request's stream ended without the reply finishing"""


@dataclass(frozen=True)
class ContextLengthExceeded:
    """The prompt and max_tokens don't fit in the model's context window"""

    context_length: int
    prompt_tokens: int
    # The request's max_tokens; 0 if it gave none
    completion_tokens: int


@dataclass(frozen=True)
class InvalidRequest:
    """The request can't be run as it is (its chat template can't render it, say)"""

    reason: str


# The request itself is at fault: the client has to change it
RefusedRequest = ContextLengthExceeded | InvalidRequest
RequestError = (
    DeviceLeft
    | OutOfMemory
    | GpuTimeout
    | ModelStalled
    | ModelFailed
    | Interrupted
    | RefusedRequest
)
# Stable: clients match them. context_length_exceeded is OpenAI's code.
GenerationErrorCode = Literal[
    "device_left",
    "out_of_memory",
    "gpu_timeout",
    "model_stalled",
    "model_failed",
    "interrupted",
    "context_length_exceeded",
    "invalid_request",
]


def code(error: RequestError) -> GenerationErrorCode:
    match error:
        case DeviceLeft():
            return "device_left"
        case OutOfMemory():
            return "out_of_memory"
        case GpuTimeout():
            return "gpu_timeout"
        case ModelStalled():
            return "model_stalled"
        case ModelFailed():
            return "model_failed"
        case Interrupted():
            return "interrupted"
        case ContextLengthExceeded():
            return "context_length_exceeded"
        case InvalidRequest():
            return "invalid_request"
        case _:
            assert_never(error)


def message(error: RequestError) -> str:
    match error:
        case DeviceLeft():
            return "A device serving this model disconnected before the reply finished."
        case OutOfMemory():
            return "A device serving this model ran out of GPU memory before the reply finished."
        case GpuTimeout():
            return "The GPU of a device serving this model timed out before the reply finished."
        case ModelStalled():
            return "The model stopped responding before the reply finished."
        case ModelFailed(detail=""):
            return "The model stopped unexpectedly before the reply finished."
        case ModelFailed(detail):
            return f"The model stopped before the reply finished: {detail.rstrip('.')}."
        case Interrupted():
            return "The model stopped serving this request before it finished"
        # OpenAI's words, which clients and tools recognise
        case ContextLengthExceeded(limit, prompt, 0):
            return (
                f"This model's maximum context length is {limit} tokens. "
                f"However, your messages resulted in {prompt} tokens. "
                "Please reduce the length of the messages."
            )
        case ContextLengthExceeded(limit, prompt, completion):
            return (
                f"This model's maximum context length is {limit} tokens. "
                f"However, you requested {prompt + completion} tokens "
                f"({prompt} in the messages, {completion} in the completion). "
                "Please reduce the length of the messages or completion."
            )
        case InvalidRequest(reason):
            return f"This request can't be run on this model: {reason.rstrip('.')}."
        case _:
            assert_never(error)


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
