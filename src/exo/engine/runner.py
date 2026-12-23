"""This rank's part of the model: loading it, and running requests on it for as long as the
process lives.

All of it runs on one thread, the one that loaded the model (MLX's streams belong to a thread).
Requests reach it through the Mailbox; replies leave through the engine's `emit`.
"""

import dataclasses
import fcntl
import os
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn

import mlx.core as mx
from loguru import logger

from exo.engine.cache import KVPrefixCache
from exo.engine.context_length import read_model_context_length
from exo.engine.drafters.drafter import Drafter
from exo.engine.drafters.registry import load_drafter
from exo.engine.models.registry import (
    checkpoint_model_type,
    family_for_model_type,
    identify,
)
from exo.engine.models.taps import LayerOutputs
from exo.engine.progress import progress
from exo.engine.ranks import Mailbox
from exo.engine.scheduler import BatchGenerator, Emit
from exo.engine.tool_parsers import make_mlx_parser
from exo.engine.utils_mlx import load_mlx_items, use_generation_stream_by_default
from exo.types.model import ModelSpec

# _CS_DARWIN_USER_CACHE_DIR of <unistd.h>, which os.confstr has no name for: the directory
# Metal keeps a user's shader caches under, com.apple.metal for a process that is in no bundle
_DARWIN_USER_CACHE_DIR = 65538
_METAL_OPEN_LOCK_NAME = "net.exolabs.exo-lm.metal-open.lock"
# Opening the caches takes a process about 50ms. One that has not let go of the lock by now
# is stuck, and waiting longer for it would be every exo-lm on the machine stuck behind it.
METAL_OPEN_LOCK_TIMEOUT = 10.0


def metal_open_lock_path() -> Path | None:
    """The file a process locks while it opens Metal's shader caches: one for all of a user's
    processes, beside the caches. None where there are no such caches."""
    if sys.platform != "darwin":
        return None
    try:
        directory = os.confstr(_DARWIN_USER_CACHE_DIR)
    except (OSError, ValueError):
        return None
    return Path(directory) / _METAL_OPEN_LOCK_NAME if directory else None


def _open_metal_caches() -> None:
    # A kernel that MLX compiles from source (the gather) and one it ships compiled: the
    # first opens the cache of libraries, either the cache of functions
    mx.eval(mx.arange(4)[mx.array([1, 2])] * 2.0)


def open_metal_caches_one_process_at_a_time() -> None:
    """Open Metal's shader caches now, while no other exo-lm of this user is opening them.

    Two processes that open the same cache at the same moment can deadlock, and two ranks on
    one machine, which the ring keeps in step, do. Metal's cache (libCoreFSCache) opens the
    cache's index, takes a lock on it without waiting, then waits for a lock on the cache's
    data that the owner holds for as long as it lives; an owner also replaces the index with
    a new file as it opens. A process that opened the index just before another replaced it
    locks a file that is no longer the index, takes itself for the owner, and waits on the
    data until the real owner exits. Seen on macOS 26.2.

    Once open, a process's caches stay open, so this is needed once. A process that is not
    exo-lm takes no lock of ours: one of those can still catch us in the race, and whoever
    is caught holds our lock. So the lock is waited on for METAL_OPEN_LOCK_TIMEOUT and then
    gone without, which is what there was before it."""
    path = metal_open_lock_path()
    if path is None:
        return
    try:
        lock = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as error:
        logger.warning(
            f"Opening Metal's shader caches without the lock {path}: {error}"
        )
        _open_metal_caches()
        return
    try:
        deadline = time.monotonic() + METAL_OPEN_LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    logger.warning(
                        f"Another process has held {path} for "
                        f"{METAL_OPEN_LOCK_TIMEOUT:.0f}s; opening Metal's shader caches "
                        "without it"
                    )
                    break
                time.sleep(0.01)
        _open_metal_caches()
    finally:
        # Closing it lets go of the lock, as the process dying would
        os.close(lock)


def prepare_mlx() -> None:
    """What must be done on the model's thread before anything else touches MLX"""
    use_generation_stream_by_default()
    open_metal_caches_one_process_at_a_time()


def load_engine(
    spec: ModelSpec,
    group: mx.distributed.Group | None,
    mailbox: Mailbox,
    emit: Emit,
    *,
    max_concurrent: int,
) -> BatchGenerator:
    """Load this rank's shard of the model and warm it up. With a group, every rank must be
    here at once: loading and warming up are collective. Reports its stages, and the weights
    as they load, to exo.engine.progress."""
    # What the checkpoint is, from its config.json, before anything of it loads
    model_type = checkpoint_model_type(spec.model_path)
    family = family_for_model_type(model_type)
    logger.info(
        f"{spec.model_id}: model_type {model_type}, "
        + (f"family {family.name}" if family is not None else "no family")
    )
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
    if tokenizer.tool_call_start and tokenizer.tool_call_end and tokenizer.tool_parser:
        tool_parser = make_mlx_parser(
            tokenizer.tool_call_start,
            tokenizer.tool_call_end,
            tokenizer.tool_parser,
        )
    logger.info(f"Tool calling: {tool_parser is not None}")

    served = identify(
        family, model, tokenizer, model_type=model_type, model_id=spec.model_id
    )
    drafter: Drafter | None = None
    hidden_states: LayerOutputs | None = None
    draft_tokens = 0
    if spec.drafter_path is not None:
        drafter, hidden_states = load_drafter(
            spec.drafter_path,
            model,
            served.architecture,
            group=group,
            layer_count=spec.n_layers,
            first_layer=spec.start_layer,
        )
        draft_tokens = (
            drafter.draft_tokens if spec.draft_tokens is None else spec.draft_tokens
        )
        logger.info(
            f"Drafter {spec.drafter_path.name}: up to {draft_tokens} tokens a step"
        )
    architecture = served.architecture
    media = None
    if architecture is not None and architecture.load_media is not None:
        media = architecture.load_media(model, spec.model_path, spec.vision_path, group)
        served = dataclasses.replace(served, media=media)
        logger.info(f"Images: {media is not None}")
    if spec.vision_path is not None and media is None:
        # Asked for by name: serving text alone would be a surprise at the first image
        raise ValueError(
            f"--vision-weights {spec.vision_path} gave the model no vision tower: "
            + (
                "its architecture takes no images."
                if architecture is None or architecture.load_media is None
                else "the directory lacks the tower's weights, its config.json's "
                "vision_config and image_token_id, or its preprocessor_config.json."
            )
        )
    engine = BatchGenerator(
        model=model,
        drafter=drafter,
        hidden_states=hidden_states,
        draft_tokens=draft_tokens,
        tokenizer=tokenizer,
        group=group,
        tool_parser=tool_parser,
        kv_prefix_cache=KVPrefixCache(group),
        served=served,
        mailbox=mailbox,
        emit=emit,
        context_length=context_length,
        max_concurrent=max_concurrent,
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
    engine: BatchGenerator,
    mailbox: Mailbox,
    watchdog: Watchdog,
    *,
    idle_sync_seconds: float,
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
