"""This rank's start, as it happens: the stage it is in, the seconds each took, the bytes of
weights loaded. Also every sign that the model's thread is alive, for the watchdog.

The engine reports here (`stage`, `load`, `tick`) from wherever it is, with no callback handed
down to it; exo.api.progress serves what was reported.
Nothing here imports MLX, and a report never blocks.
"""

import json
import threading
import time
from collections.abc import Callable
from typing import Any

# Stages a rank goes through, in order. "front" is the process starting; "ready" ends the start.
FRONT = "front"
READY = "ready"


def _event(kind: str, data: dict[str, Any]) -> bytes:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()


def _stage_seconds(marks: list[tuple[str, float]], until: float) -> dict[str, float]:
    """Each stage's seconds: a stage runs to the next mark, and ready ends the start."""
    ends = [at for _, at in marks[1:]] + [until]
    return {
        stage: round(end - at, 3)
        for (stage, at), end in zip(marks, ends, strict=True)
        if stage != READY
    }


class Progress:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rank = 0
        self._marks: list[tuple[str, float]] = [(FRONT, time.time())]
        self._bytes_read = 0
        self._bytes_total = 0
        # Each /events client's waiting events, by what each replaces; None: send the state
        self._queues: dict[threading.Event, dict[tuple[str, ...], bytes] | None] = {}
        # Called at every sign of life (the watchdog's)
        self.on_tick: Callable[[], None] = lambda: None

    # --- reported by the engine --------------------------------------------------------------

    def tick(self) -> None:
        """The model's thread is alive."""
        self.on_tick()

    def stage(self, name: str) -> None:
        """The start has reached the stage `name`."""
        self.tick()
        with self._lock:
            now = time.time()
            self._marks.append((name, now))
            data = {
                "rank": self.rank,
                "stage": name,
                "at": now,
                "seconds": _stage_seconds(self._marks, now),
            }
            self._publish(("stage", name), _event("stage", data))

    def load(self, bytes_read: int, bytes_total: int) -> None:
        """So many of this rank's bytes of weights are loaded."""
        self.tick()
        with self._lock:
            self._bytes_read, self._bytes_total = bytes_read, bytes_total
            data = {
                "rank": self.rank,
                "bytes_read": bytes_read,
                "bytes_total": bytes_total,
            }
            self._publish(("load",), _event("load", data))

    def _publish(self, key: tuple[str, ...], text: bytes) -> None:
        for wake, queue in self._queues.items():
            if queue is not None:
                # The latest of each stage and of the load is what a slow client gets
                queue.pop(key, None)
                queue[key] = text
            wake.set()

    # --- read by the listener ----------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """The ranks this process runs (its own), as the listener serves them."""
        with self._lock:
            return self._status()

    def _status(self) -> dict[str, Any]:
        now = time.time()
        began = self._marks[0][1]
        stage, at = self._marks[-1]
        return {
            "began": began,
            "now": now,
            "elapsed_s": round(now - began, 3),
            "ranks": {
                str(self.rank): {
                    "stage": stage,
                    "at": at,
                    "seconds": _stage_seconds(self._marks, now),
                    "bytes_read": self._bytes_read,
                    "bytes_total": self._bytes_total,
                    # Always empty: exo-lm reports no prefill here
                    "prompt_progress": {},
                }
            },
        }

    def subscribe(self) -> threading.Event:
        wake = threading.Event()
        with self._lock:
            self._queues[wake] = None
        wake.set()
        return wake

    def take(self, wake: threading.Event) -> bytes:
        """What a client has waiting; a new one gets the state as it stands."""
        with self._lock:
            queue = self._queues[wake]
            self._queues[wake] = {}
            if queue is None:
                return _event("state", self._status())
            return b"".join(queue.values())

    def unsubscribe(self, wake: threading.Event) -> None:
        with self._lock:
            del self._queues[wake]


# This process's progress: one rank, one start
progress = Progress()
