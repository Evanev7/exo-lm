"""What a request is told when the model fails while serving it.

The error is often MLX's own words for a low-level fault. The log keeps those; the request gets
one short sentence the user can act on (exo.shared.request_errors, which also gives the stable
code API clients see).
"""

import re

from exo.shared.request_errors import (
    DEVICE_DISCONNECTED,
    GPU_TIMEOUT,
    MODEL_FAILED,
    MODEL_FAILED_BECAUSE,
    OUT_OF_MEMORY,
    user_facing_detail,
)

# What an error looks like when the connection to another rank was lost: MLX's distributed
# backends report it in these words
_PEER_LOST_MARKERS = (
    "[ring]",
    "[jaccl]",
    "connection to a peer was lost",
    "connection reset by peer",
    "econnreset",
)
_METAL_GPU_TIMEOUT = re.compile(r"\[METAL\].*GPU\s+Timeout", re.IGNORECASE)
_METAL_OUT_OF_MEMORY = re.compile(
    r"\[METAL\].*(?:Insufficient Memory|OutOfMemory)", re.IGNORECASE
)


def describe_failure(error: Exception) -> str:
    """Why the requests of a failed model ended, in one short sentence."""
    message = str(error)
    if _METAL_OUT_OF_MEMORY.search(message) is not None:
        return OUT_OF_MEMORY
    if _METAL_GPU_TIMEOUT.search(message) is not None:
        return GPU_TIMEOUT
    if any(marker in message.lower() for marker in _PEER_LOST_MARKERS):
        return DEVICE_DISCONNECTED
    detail = user_facing_detail(message)
    if not detail:
        return MODEL_FAILED
    return f"{MODEL_FAILED_BECAUSE}{detail.rstrip('.')}."
