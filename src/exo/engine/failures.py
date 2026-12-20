"""What a request is told when the model fails while serving it.

The error is often MLX's own words for a low-level fault. The log keeps those; the request gets
a reason the user can act on (exo.request_errors).
"""

import re

from exo.request_errors import (
    DeviceLeft,
    GpuTimeout,
    ModelFailed,
    OutOfMemory,
    RequestError,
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


def describe_failure(error: Exception) -> RequestError:
    """Why the requests of a failed model ended."""
    message = str(error)
    if _METAL_OUT_OF_MEMORY.search(message) is not None:
        return OutOfMemory()
    if _METAL_GPU_TIMEOUT.search(message) is not None:
        return GpuTimeout()
    if any(marker in message.lower() for marker in _PEER_LOST_MARKERS):
        return DeviceLeft()
    return ModelFailed(user_facing_detail(message))
