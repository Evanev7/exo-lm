"""This rank's part of the model: loading it, and running requests on it for as long as the
process lives.

All of it runs on one thread, the one that loaded the model (MLX's streams belong to a thread).
Requests reach it through the Mailbox; replies leave through the engine's `emit`.
"""

import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import NoReturn

import mlx.core as mx
from loguru import logger

from exo.engine.cache import KVPrefixCache
from exo.engine.context_length import read_model_context_length
from exo.engine.models.registry import architecture_for_model
from exo.engine.patches import apply_mlx_patches
from exo.engine.progress import progress
from exo.engine.ranks import Mailbox
from exo.engine.scheduler import (
    BatchGenerator,
    Emit,
    Engine,
    SequentialGenerator,
)
from exo.engine.tool_parsers import make_mlx_parser
from exo.engine.utils_mlx import load_mlx_items, use_generation_stream_by_default
from exo.types.model import ModelSpec


def prepare_mlx() -> None:
    """What must be done on the model's thread before anything else touches MLX"""
    apply_mlx_patches()
    use_generation_stream_by_default()


def load_engine(
    spec: ModelSpec,
    group: mx.distributed.Group | None,
    mailbox: Mailbox,
    emit: Emit,
    *,
    max_concurrent: int,
    batch: bool,
) -> Engine:
    """Load this rank's shard of the model and warm it up. With a group, every rank must be
    here at once: loading and warming up are collective. Reports its stages, and the weights
    as they load, to exo.engine.progress."""
    progress.stage("weights")
    progress.load(0, spec.weights_bytes)
    loading = load_mlx_items(spec, group)
    try:
        while True:
            loaded_layers = next(loading)
            # MLX reads the weights as each layer is evaluated: the bytes are the layers' share
            done = loaded_layers.layers_loaded + 1
            progress.load(
                spec.weights_bytes * done // max(loaded_layers.total, 1),
                spec.weights_bytes,
            )
    except StopIteration as loaded:
        model, tokenizer = loaded.value
    progress.load(spec.weights_bytes, spec.weights_bytes)

    context_length = read_model_context_length(spec.model_path, spec.context_length)
    logger.info(f"Model takes up to {context_length} tokens of context")

    tool_parser = None
    if tokenizer.tool_call_start and tokenizer.tool_call_end and tokenizer.tool_parser:  # type: ignore
        tool_parser = make_mlx_parser(
            tokenizer.tool_call_start,
            tokenizer.tool_call_end,
            tokenizer.tool_parser,  # type: ignore
        )
    logger.info(f"Tool calling: {tool_parser is not None}")

    architecture = architecture_for_model(model)
    batches = batch and (architecture is None or architecture.batched_generation)
    engine_type = BatchGenerator if batches else SequentialGenerator
    logger.info(f"Using {engine_type.__name__}")
    engine: Engine
    if batches:
        engine = BatchGenerator(
            model=model,
            tokenizer=tokenizer,
            group=group,
            tool_parser=tool_parser,
            kv_prefix_cache=KVPrefixCache(group),
            model_id=spec.model_id,
            mailbox=mailbox,
            emit=emit,
            context_length=context_length,
            max_concurrent=max_concurrent,
        )
    else:
        engine = SequentialGenerator(
            model=model,
            tokenizer=tokenizer,
            group=group,
            tool_parser=tool_parser,
            kv_prefix_cache=KVPrefixCache(group),
            model_id=spec.model_id,
            mailbox=mailbox,
            emit=emit,
            context_length=context_length,
        )
    progress.stage("warmup")
    engine.warmup()
    return engine


class Watchdog:
    """Notices that the model's thread has stopped making progress, and calls `on_stall`
    (from a thread of its own, once). It watches from the start of the process: joining the
    other ranks, loading and warming up get the same time between two signs of life as a
    running model does.

    Nothing else can: a rank whose peer is gone waits in a collective for good (over RDMA no
    error ever comes), and the thread stuck there can't notice anything. A running model makes
    progress at every step (a token) and every chunk of a prefill, and so does an idle one that
    has other ranks (it syncs with them); only a model alone and idle makes none (`resting`).
    Before it is ready, each layer loaded and each warm-up token is progress; joining the
    other ranks is one wait with none, so they have the timeout to arrive.
    """

    def __init__(self, timeout_seconds: float, on_stall: Callable[[], None]):
        self._timeout = timeout_seconds
        self._on_stall = on_stall
        self._last_progress = time.monotonic()
        self._resting = False
        threading.Thread(target=self._watch, name="watchdog", daemon=True).start()

    def progress(self) -> None:
        self._last_progress = time.monotonic()

    @contextmanager
    def resting(self) -> Generator[None]:
        """While the model's thread waits for something that may never come, and that's fine"""
        self._resting = True
        try:
            yield
        finally:
            self._last_progress = time.monotonic()
            self._resting = False

    def _watch(self) -> None:
        while self._resting or (
            time.monotonic() - self._last_progress <= self._timeout
        ):
            time.sleep(min(1.0, self._timeout / 4))
        self._on_stall()


def run_engine(
    engine: Engine, mailbox: Mailbox, watchdog: Watchdog, *, idle_sync_seconds: float
) -> NoReturn:
    """Run requests until the process ends. An error in the model ends the process: the model's
    state can't be trusted after one, and whatever started this process decides what's next.

    idle_sync_seconds is how long the ranks of an idle model pause between syncs (see
    Mailbox.wait)."""
    while True:
        if engine.idle:
            with watchdog.resting():
                mailbox.wait(idle_sync_seconds)
        engine.step()
        watchdog.progress()
