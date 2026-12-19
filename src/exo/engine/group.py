"""The ranks of a model split across machines: how they connect, and how they hear of requests.

Every rank runs each request (the model's layers or tensors are spread over them), so every
rank must be told of it, and in the same order. Only rank 0 serves the API, so it is the only
one that learns of requests and cancellations. It tells the others over the same MLX group the
model's tensors travel on (`broadcast`): there is no other connection between the ranks, and a
rank other than 0 listens to nothing.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
from loguru import logger

from exo.shared.types.group import GroupConfig, JacclGroup, RingGroup


def connect(rank: int, config: GroupConfig) -> mx.distributed.Group:
    """Join the model's other ranks. Blocks until every rank has."""
    # TODO: pass in seed from params
    mx.random.seed(42)
    with tempfile.TemporaryDirectory() as tmpdir:
        coordination_file = Path(tmpdir) / f"group_{rank}.json"
        os.environ["MLX_RANK"] = str(rank)
        match config:
            case RingGroup(hosts=hosts):
                coordination_file.write_text(json.dumps(hosts))
                logger.info(f"Rank {rank} joining the ring {hosts}")
                os.environ["MLX_HOSTFILE"] = str(coordination_file)
                group = mx.distributed.init(backend="ring", strict=True)
            case JacclGroup(devices=devices, coordinator=coordinator):
                coordination_file.write_text(json.dumps(devices))
                logger.info(
                    f"Rank {rank} joining over RDMA {devices}, coordinator {coordinator}"
                )
                os.environ["MLX_IBV_DEVICES"] = str(coordination_file)
                os.environ["MLX_JACCL_COORDINATOR"] = coordinator
                group = mx.distributed.init(backend="jaccl", strict=True)
    logger.info(f"Rank {rank} of {group.size()} connected")
    return group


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
