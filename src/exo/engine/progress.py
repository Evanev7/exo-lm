"""This rank's start, as it happens (the stage it is in, the seconds each took, the bytes of
weights loaded), and then each request's prefill. Also every sign that the model's thread is
alive, for the watchdog.

The engine reports here (`stage`, `load`, `prefill`, `tick`) from wherever it is, with no callback handed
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
# Finished requests a state holds, so a prefill that just ended can still be read
_KEPT = 16
# Events a subscriber's queue holds, the latest per stage, load and request
_QUEUED = 64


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
        # Each request's prefill, by request id: those in progress, and the last _KEPT finished
        self._prefills: dict[str, dict[str, Any]] = {}
        self._finished: list[str] = []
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

    def prefill(self, request: str, total: int, cache: int, processed: int) -> None:
        """The request's prefill: of its `total` prompt tokens, `cache` came from the prefix
        cache and `processed` (those included) are in the model."""
        self.tick()
        with self._lock:
            now = time.time()
            row = self._prefills.get(request)
            if row is None or row["finished"]:
                row = self._prefills[request] = {
                    "total": total,
                    "cache": cache,
                    "processed": cache,
                    "began": now,
                    "time_ms": 0,
                    "tokens_per_s": 0.0,
                    "finished": False,
                }
            row["processed"] = min(total, processed)
            row["time_ms"] = int((now - row["began"]) * 1000)
            row["tokens_per_s"] = round(
                (row["processed"] - cache) * 1000 / max(row["time_ms"], 1), 1
            )
            if row["processed"] >= total:
                self._close(request)
            self._publish_prefill(request)

    def finish(self, request: str) -> None:
        """The model is done with the request: a prefill it was still in is over (cancelled)."""
        with self._lock:
            row = self._prefills.get(request)
            if row is not None and not row["finished"]:
                self._close(request)
                self._publish_prefill(request)

    def _close(self, request: str) -> None:
        # _KEPT bounds only finished rows: one in progress stays until it finishes
        self._prefills[request]["finished"] = True
        self._finished.append(request)
        if len(self._finished) > _KEPT:
            del self._prefills[self._finished.pop(0)]

    def _publish_prefill(self, request: str) -> None:
        row = self._prefills.get(request)
        if row is not None:
            data = {"rank": self.rank, "request": request, **row}
            self._publish(("prefill", request), _event("prefill", data))

    def _publish(self, key: tuple[str, ...], text: bytes) -> None:
        for wake, queue in list(self._queues.items()):
            if queue is not None:
                # The latest of each stage, of the load and of each request is what a slow
                # client gets; one too far behind for events gets the state when it reads again
                queue.pop(key, None)
                queue[key] = text
                if len(queue) > _QUEUED:
                    self._queues[wake] = None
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
                    "prompt_progress": {
                        request: dict(row) for request, row in self._prefills.items()
                    },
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
