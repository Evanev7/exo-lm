"""Requests and cancellations on their way from the API to the model, on every rank.

The API (a thread of rank 0's process) leaves them here; the engine, on the thread that owns
the model, takes them with `sync` at the points of its work where every rank stops to do so.
What rank 0 took is what every rank gets, in the same order (exo.engine.group.broadcast).
"""

import queue
import threading
import time

import mlx.core as mx
from pydantic import Field

from exo.engine.group import broadcast
from exo.shared.types.common import CommandId
from exo.shared.types.tasks import TextGeneration
from exo.utils.pydantic_ext import FrozenModel


class Update(FrozenModel):
    tasks: list[TextGeneration] = Field(default_factory=list[TextGeneration])
    cancelled: list[CommandId] = Field(default_factory=list[CommandId])

    def __bool__(self) -> bool:
        return bool(self.tasks or self.cancelled)


class Mailbox:
    def __init__(self, group: mx.distributed.Group | None):
        self._group = group
        self._takes_requests = group is None or group.rank() == 0
        self._pending: queue.SimpleQueue[TextGeneration | CommandId] = (
            queue.SimpleQueue()
        )
        self._has_pending = threading.Event()

    def submit(self, task: TextGeneration) -> None:
        """Called from the API's thread"""
        self._pending.put(task)
        self._has_pending.set()

    def cancel(self, command_id: CommandId) -> None:
        """Called from the API's thread"""
        self._pending.put(command_id)
        self._has_pending.set()

    def wait(self, idle_sync_seconds: float) -> None:
        """Pause while there is nothing to run, before the next sync.

        Alone, that is until a request arrives. With other ranks, every rank pauses for the
        same short time and then syncs, so they arrive at the sync together: a rank that
        waits inside the collective for the others spins a CPU core (JACCL polls), so an idle
        model would otherwise keep a core busy on every rank but rank 0. Rank 0 stops pausing
        the moment a request arrives; the request then waits for the others to wake, which is
        the most this adds to its time to first token."""
        if self._group is None:
            self._has_pending.wait()
        elif self._takes_requests:
            self._has_pending.wait(idle_sync_seconds)
        else:
            time.sleep(idle_sync_seconds)

    def sync(self) -> Update:
        """What arrived since the last sync, the same on every rank. A collective: every rank
        must call it at the same point of its work."""
        update = Update()
        if self._takes_requests:
            self._has_pending.clear()
            tasks: list[TextGeneration] = []
            cancelled: list[CommandId] = []
            while True:
                try:
                    item = self._pending.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, TextGeneration):
                    tasks.append(item)
                else:
                    cancelled.append(item)
            update = Update(tasks=tasks, cancelled=cancelled)
        if self._group is None:
            return update
        message = broadcast(
            (update.model_dump_json().encode() if update else b"")
            if self._takes_requests
            else None,
            self._group,
        )
        if self._takes_requests or not message:
            return update
        return Update.model_validate_json(message)
