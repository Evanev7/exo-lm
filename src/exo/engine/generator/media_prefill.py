"""The prefill of a prompt with media (exo.engine.media): the model is called on each chunk
of the prompt with what the prompt's family gives for it."""

import time
from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx
from loguru import logger
from mlx_lm.generate import generation_stream

from exo.engine.caches.prefix import (
    CacheSnapshot,
    has_non_kv_caches,
    snapshot_ssm_states,
)
from exo.engine.media import MediaPrompt
from exo.engine.sharding.pipeline import set_pipeline_prefill
from exo.engine.types import KVCacheType, Model
from exo.engine.utils_mlx import mx_barrier

# As prefill's own chunks
_PREFILL_STEP = 4096


def media_prefill(
    model: Model,
    prompt: MediaPrompt,
    start: int,
    end: int,
    cache: KVCacheType,
    group: mx.distributed.Group | None,
    on_prefill_progress: Callable[[int, int], None] | None,
    distributed_prompt_progress_callback: Callable[[], None] | None,
) -> tuple[float, list[CacheSnapshot]]:
    """Take the cache, which holds the prompt up to `start`, up to `end`.

    Returns the tokens a second it ran at, and for a cache that cannot be trimmed a
    snapshot of it after each chunk, as exo.engine.generator.generate.prefill's.

    It is that prefill for a prompt whose model takes more than tokens, and simpler: the
    model is called on each chunk and nothing is generated, so nothing is trimmed after.
    Every rank makes the same calls, and calls distributed_prompt_progress_callback (the
    ranks' sync) once before the first and once after each."""
    total = end - start
    if total <= 0:
        return 0.0, []
    tokens = prompt.tokens
    snapshots: list[CacheSnapshot] = []
    keeps_snapshots = has_non_kv_caches(cache)
    started = time.perf_counter()

    def progress(processed: int) -> None:
        if distributed_prompt_progress_callback is not None:
            distributed_prompt_progress_callback()
        if on_prefill_progress is not None:
            on_prefill_progress(processed, total)

    set_pipeline_prefill(model, is_prefill=True)
    # The decode batch's next step may still be running: let it finish before this
    # prefill's collectives
    mx.synchronize(generation_stream)
    mx_barrier(group)
    logger.info(f"Starting prefill of a prompt with media: {total} tokens")
    try:
        progress(0)
        at = start
        while at < end:
            upto = min(at + _PREFILL_STEP, end)
            # The family's inputs are made on the default stream, as its tower runs
            # there; the model's call on the generation stream, as every other is
            inputs = prompt.model_inputs(at, upto)
            mx.eval([value for value in inputs.values() if isinstance(value, mx.array)])
            with mx.stream(generation_stream):
                # A model whose family gives it inputs takes them: what they are is
                # between the two
                cast(Any, model)(mx.array([tokens[at:upto]]), cache=cache, **inputs)
                # Every mlx-lm cache has a state, a tree of arrays; the checker knows
                # neither
                mx.eval([c.state for c in cache])  # type: ignore[union-attr, misc]
            mx.clear_cache()
            at = upto
            if keeps_snapshots:
                snapshots.append(snapshot_ssm_states(cache))
            progress(at - start)
    finally:
        set_pipeline_prefill(model, is_prefill=False)

    elapsed = time.perf_counter() - started
    return (total / elapsed if elapsed > 0 else 0.0), snapshots
