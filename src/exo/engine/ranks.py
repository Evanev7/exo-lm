"""The ranks of a model split across machines: how they connect, and how they hear of requests.

Every rank runs each request (the model's layers or tensors are spread over them), so every
rank must be told of it, and in the same order. Only rank 0 serves the API, so it is the only
one that learns of requests and cancellations. The API (a thread of rank 0's process) leaves
them in the Mailbox; the engine, on the thread that owns the model, takes them with `sync` at
the points of its work where every rank stops to do so. What rank 0 took is what every rank
gets: it is broadcast over the same MLX group the model's tensors travel on. There is no other
connection between the ranks, and a rank other than 0 listens to nothing.
"""

import json
import os
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
from loguru import logger
from pydantic import Field

from exo.types.base import FrozenModel
from exo.types.common import CommandId
from exo.types.group import GroupConfig, JacclGroup, RingGroup
from exo.types.tasks import TextGeneration


def connect(rank: int, config: GroupConfig) -> mx.distributed.Group:
    """Join the model's other ranks. Blocks until every rank has."""
    # TODO: pass in seed from params
    mx.random.seed(42)
    with tempfile.TemporaryDirectory() as tmpdir:
        coordination_file = Path(tmpdir) / f"group_{rank}.json"
        os.environ["MLX_RANK"] = str(rank)
        match config:
            case RingGroup(hosts=hosts, source_ip=source_ip):
                coordination_file.write_text(json.dumps(hosts))
                logger.info(
                    f"Rank {rank} joining the ring {hosts}"
                    + (f", from {source_ip}" if source_ip is not None else "")
                )
                os.environ["MLX_HOSTFILE"] = str(coordination_file)
                # One source address per address of the next rank, and a rank has one
                _set_or_clear("MLX_RING_SOURCE_IPS", source_ip)
                group = mx.distributed.init(backend="ring", strict=True)
            case JacclGroup(devices=devices, coordinator=coordinator, ring=ring):
                coordination_file.write_text(json.dumps(devices))
                logger.info(
                    f"Rank {rank} joining over RDMA {devices}, coordinator {coordinator}"
                    + (", as a ring" if ring else "")
                )
                os.environ["MLX_IBV_DEVICES"] = str(coordination_file)
                os.environ["MLX_JACCL_COORDINATOR"] = coordinator
                # MLX reads this one by its presence, whatever its value
                _set_or_clear("MLX_JACCL_RING", "1" if ring else None)
                group = mx.distributed.init(backend="jaccl", strict=True)
    logger.info(f"Rank {rank} of {group.size()} connected")
    return group


def _set_or_clear(variable: str, value: str | None) -> None:
    """The group is what its config says: a variable the config leaves out is not inherited
    from the environment the process was started in."""
    if value is None:
        os.environ.pop(variable, None)
    else:
        os.environ[variable] = value


def _gather(values: mx.array, group: mx.distributed.Group) -> mx.array:
    # On the default stream, the one the model's own collectives run on (see
    # use_generation_stream_by_default): MLX runs each stream on a thread of its own, and a
    # collective on another stream would share the group's connections with a model eval
    # still in flight
    gathered = mx.distributed.all_gather(values, group=group)
    mx.eval(gathered)
    return gathered


def broadcast(message: bytes | None, group: mx.distributed.Group) -> bytes:
    """Rank 0's message, on every rank. Rank 0 passes the message (empty for none), the others
    None; all of them must call it at the same point of their work, as with any collective, and
    each blocks until all have.

    Two all-gathers: of the message's length, then, if it has any, of its bytes (as 32-bit
    words, zeros from the other ranks). The idle case, no message, is one gather of an integer.
    """
    is_sender = group.rank() == 0
    assert (message is not None) == is_sender, "only rank 0 has a message to broadcast"
    payload = message or b""
    lengths = cast(list[int], _gather(mx.array([len(payload)]), group).tolist())
    length = lengths[0]
    if length == 0:
        return b""
    n_words = -(-length // 4)
    words = np.zeros(n_words, dtype=np.int32)
    if is_sender:
        words.view(np.uint8)[:length] = np.frombuffer(payload, dtype=np.uint8)
    gathered = _gather(mx.array(words), group)
    return np.array(gathered[:n_words], dtype=np.int32).tobytes()[:length]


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
