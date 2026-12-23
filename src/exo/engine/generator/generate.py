import functools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import mlx.core as mx
from loguru import logger
from mlx_lm.generate import (
    generation_stream,
    maybe_quantize_kv_cache,
    stream_generate,
)
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.api.types import (
    TopLogprobItem,
)
from exo.engine.caches.prefix import (
    CacheSnapshot,
    copy_snapshot_entry,
    has_non_kv_caches,
    is_non_trimmable_cache_entry,
    snapshot_ssm_states,
)
from exo.engine.constants import (
    KV_BITS,
    KV_GROUP_SIZE,
)
from exo.engine.sharding.pipeline import (
    PipelineFirstLayer,
    PipelineLastLayer,
    clear_prefill_sends,
    flush_prefill_sends,
    set_pipeline_prefill,
    set_pipeline_queue_sends,
)
from exo.engine.types import KVCacheType, Model, SnapshotCache
from exo.engine.utils_mlx import (
    mx_barrier,
)
from exo.types.prompt_logprobs import PromptPositionLogprobs, TokenLogprob


class PrefillCancelled(BaseException):
    """Raised when prefill is cancelled via the progress callback."""


def _has_pipeline_communication_layer(model: Model) -> bool:
    for layer in model.layers:
        if isinstance(layer, (PipelineFirstLayer, PipelineLastLayer)):
            return True
    return False


def pipeline_parallel_prefill(
    model: Model,
    prompt: mx.array,
    prompt_cache: KVCacheType,
    prefill_step_size: int,
    kv_group_size: int | None,
    kv_bits: int | None,
    prompt_progress_callback: Callable[[int, int], None],
    distributed_prompt_progress_callback: Callable[[], None] | None,
    group: mx.distributed.Group,
) -> None:
    """Prefill the KV cache for pipeline parallel with overlapping stages.

    Each rank processes the full prompt through its cache, offset by leading and
    trailing dummy iterations, which run nothing but the distributed progress callback
    (so that every rank calls it the same number of times).

    Total iterations per rank = N_real_chunks + world_size - 1:
      - rank r leading dummies
      - N_real_chunks real
      - (world_size-1-r) trailing dummies

    e.g.
    Timeline (2 ranks, 3 chunks of 10240 tokens @ step=4096):
        iter 0: R0 real[0:4096]     R1 dummy
        iter 1: R0 real[4096:8192]  R1 real[0:4096]
        iter 2: R0 real[8192:10240] R1 real[4096:8192]
        iter 3: R0 dummy            R1 real[8192:10240]

    This function is designed to match mlx_lm's stream_generate exactly in terms of
    side effects (given the same prefill step size)
    """
    prefill_step_size = prefill_step_size // min(4, group.size())

    quantize_cache_fn: Callable[..., None] = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=0,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
    )

    _prompt_cache: KVCacheType = prompt_cache
    rank = group.rank()
    world_size = group.size()

    # Build list of real prompt chunk sizes
    total = len(prompt)
    real_chunk_sizes: list[int] = []
    remaining = total - 1
    while remaining:
        n = min(prefill_step_size, remaining)
        real_chunk_sizes.append(n)
        remaining -= n
    n_real = len(real_chunk_sizes)

    # Each rank does: [rank leading dummies] [N real chunks] [world_size-1-rank trailing dummies]
    n_leading = rank
    n_trailing = world_size - 1 - rank
    n_total = n_leading + n_real + n_trailing

    t_start = time.perf_counter()
    processed = 0
    logger.info(
        f"[R{rank}] Pipeline prefill: {n_real} real + {n_leading} leading + {n_trailing} trailing = {n_total} iterations"
    )
    clear_prefill_sends()

    # Initial callback matching generate_step
    prompt_progress_callback(0, total)

    try:
        with mx.stream(generation_stream):
            for _ in range(n_leading):
                if distributed_prompt_progress_callback is not None:
                    distributed_prompt_progress_callback()

            for i in range(n_real):
                chunk_size = real_chunk_sizes[i]
                model(
                    prompt[processed : processed + chunk_size][None],
                    cache=_prompt_cache,
                )
                quantize_cache_fn(_prompt_cache)
                processed += chunk_size

                if distributed_prompt_progress_callback is not None:
                    distributed_prompt_progress_callback()

                flush_prefill_sends()

                prompt_progress_callback(processed, total)

            for _ in range(n_trailing):
                if distributed_prompt_progress_callback is not None:
                    distributed_prompt_progress_callback()

    finally:
        clear_prefill_sends()

    # Post-loop: process remaining 1 token + add +1 entry to match stream_generate.
    for _ in range(2):
        with mx.stream(generation_stream):
            model(prompt[-1:][None], cache=_prompt_cache)
            quantize_cache_fn(_prompt_cache)
        flush_prefill_sends()

    assert _prompt_cache is not None
    with mx.stream(generation_stream):
        # Every mlx-lm cache has a state, a tree of arrays; the checker knows neither
        mx.eval([c.state for c in _prompt_cache])  # type: ignore[union-attr, misc]

    # Final callback matching generate_step
    prompt_progress_callback(total, total)

    logger.info(
        f"[R{rank}] Prefill: {n_real} real + {n_leading}+{n_trailing} dummy iterations, "
        f"Processed {processed} tokens in {(time.perf_counter() - t_start) * 1000:.1f}ms"
    )


def prefill(
    model: Model,
    tokenizer: TokenizerWrapper,
    sampler: Callable[[mx.array], mx.array],
    prompt_tokens: mx.array,
    cache: KVCacheType,
    group: mx.distributed.Group | None,
    on_prefill_progress: Callable[[int, int], None] | None,
    distributed_prompt_progress_callback: Callable[[], None] | None,
) -> tuple[float, int, list[CacheSnapshot]]:
    """Prefill the KV cache with prompt tokens.

    This runs the model over the prompt tokens to populate the cache,
    then trims off the extra generated token.

    Returns:
        (tokens_per_sec, num_tokens, snapshots)
    """
    num_tokens = len(prompt_tokens)
    if num_tokens == 0:
        return 0.0, 0, []

    logger.debug(f"Prefilling {num_tokens} tokens...")
    start_time = time.perf_counter()
    has_ssm = has_non_kv_caches(cache)
    snapshots: list[CacheSnapshot] = []

    # TODO(evan): kill the callbacks/runner refactor
    def progress_callback(processed: int, total: int) -> None:
        elapsed = time.perf_counter() - start_time
        tok_per_sec = processed / elapsed if elapsed > 0 else 0
        logger.debug(
            f"Prefill progress: {processed}/{total} tokens ({tok_per_sec:.1f} tok/s)"
        )
        if has_ssm:
            snapshots.append(snapshot_ssm_states(cache))

        if on_prefill_progress is not None:
            on_prefill_progress(processed, total)

    def combined_progress_callback(processed: int, total: int) -> None:
        if distributed_prompt_progress_callback is not None:
            distributed_prompt_progress_callback()
        progress_callback(processed, total)

    set_pipeline_prefill(model, is_prefill=True)

    # The decode batch's next step may still be running: let it finish before this prefill's
    # collectives
    mx.synchronize(generation_stream)
    mx_barrier(group)
    logger.info("Starting prefill")

    is_pipeline = _has_pipeline_communication_layer(model)

    prefill_step_size = 4096

    try:
        if is_pipeline and num_tokens >= prefill_step_size:
            set_pipeline_queue_sends(model, queue_sends=True)
            assert group is not None, "Pipeline prefill requires a distributed group"
            pipeline_parallel_prefill(
                model=model,
                prompt=prompt_tokens,
                prompt_cache=cache,
                prefill_step_size=prefill_step_size,
                kv_group_size=KV_GROUP_SIZE,
                kv_bits=KV_BITS,
                prompt_progress_callback=progress_callback,
                distributed_prompt_progress_callback=distributed_prompt_progress_callback,
                group=group,
            )
        else:
            # Use max_tokens=1 because max_tokens=0 does not work.
            # We just throw away the generated token - we only care about filling the cache
            for _ in stream_generate(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt_tokens,
                max_tokens=1,
                sampler=sampler,
                prompt_cache=cache,
                prefill_step_size=prefill_step_size,
                kv_group_size=KV_GROUP_SIZE,
                kv_bits=KV_BITS,
                prompt_progress_callback=combined_progress_callback,
            ):
                break  # Stop after first iteration - cache is now filled
    except PrefillCancelled:
        set_pipeline_queue_sends(model, queue_sends=False)
        set_pipeline_prefill(model, is_prefill=False)
        raise

    set_pipeline_queue_sends(model, queue_sends=False)
    set_pipeline_prefill(model, is_prefill=False)

    # stream_generate added 1 extra generated token to the cache, so we should trim it.
    # Because of needing to roll back arrays cache, we will generate on 2 tokens so trim 1 more.
    pre_gen = snapshots[-2] if has_ssm else None
    for i, c in enumerate(cache):
        non_trimmable = is_non_trimmable_cache_entry(c)
        if has_ssm and non_trimmable:
            assert pre_gen is not None
            restored = copy_snapshot_entry(pre_gen.states[i])
            if restored is not None:
                cache[i] = restored
        else:
            assert not non_trimmable and not isinstance(c, SnapshotCache)
            c.trim(2)

    elapsed = time.perf_counter() - start_time
    tokens_per_sec = num_tokens / elapsed if elapsed > 0 else 0.0
    logger.debug(
        f"Prefill complete: {num_tokens} tokens in {elapsed:.2f}s "
        f"({tokens_per_sec:.1f} tok/s)"
    )
    # Exclude the last snapshot
    return tokens_per_sec, num_tokens, snapshots[:-1] if snapshots else []


# The most logits a chunk of a scored prefill makes at once (positions times vocabulary): the
# log-softmax, the comparisons and the top-k each hold an array of that size in float32, so a
# chunk takes about a gigabyte at most, whatever the vocabulary
_SCORED_PREFILL_LOGITS = 1 << 26
# The most tokens a chunk of a scored prefill takes, as many as prefill's own chunks
_SCORED_PREFILL_STEP = 4096


def scored_prefill_step(vocabulary_size: int) -> int:
    """How many tokens each chunk of a scored prefill takes: about 335 for a vocabulary of
    200,000. A chunk's logits are as many as its tokens times the vocabulary, and only one
    chunk's are held at a time: all of a long prompt's, at 8,192 tokens and a vocabulary of
    200,000 in float32, would be 6.5 GB."""
    return max(16, min(_SCORED_PREFILL_STEP, _SCORED_PREFILL_LOGITS // vocabulary_size))


@dataclass(frozen=True)
class PromptScores:
    """What a scored prefill kept of the logits at each position of a prompt but its last,
    which predicts the token after it: the likeliest tokens and that token's own score.

    Row i is the prediction of token i + 1. `ids` is int32 [rows, top_k + 1]: the top-k token
    ids, the likeliest first, then the next token's rank; `logprobs` is float32 [rows,
    top_k + 1]: their log-probabilities, then the next token's."""

    ids: mx.array
    logprobs: mx.array

    @property
    def top_k(self) -> int:
        return self.ids.shape[1] - 1


def score_logits(logits: mx.array, targets: mx.array, top_k: int) -> PromptScores:
    """The scores of a chunk's logits ([positions, vocabulary]) given the token that follows
    each position (`targets`), computed as vLLM computes prompt_logprobs: the log-softmax of
    the raw logits in float32, and a token's rank as the number of logits at least as large
    as its own (so 1 for the likeliest, and a token tied with others ranks after them).
    Not evaluated."""
    logits = logits.astype(mx.float32)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    columns = targets.astype(mx.int32)[:, None]
    ranks = mx.sum(
        logits >= mx.take_along_axis(logits, columns, axis=-1), axis=-1, keepdims=True
    ).astype(mx.int32)
    target_logprobs = mx.take_along_axis(logprobs, columns, axis=-1)
    k = min(top_k, logits.shape[-1])
    if k == 0:
        return PromptScores(ranks, target_logprobs)
    top_ids = mx.argpartition(-logprobs, k - 1, axis=-1)[:, :k]
    top_logprobs = mx.take_along_axis(logprobs, top_ids, axis=-1)
    order = mx.argsort(-top_logprobs, axis=-1)
    top_ids = mx.take_along_axis(top_ids, order, axis=-1).astype(mx.int32)
    top_logprobs = mx.take_along_axis(top_logprobs, order, axis=-1)
    return PromptScores(
        mx.concatenate([top_ids, ranks], axis=-1),
        mx.concatenate([top_logprobs, target_logprobs], axis=-1),
    )


def _last_pipeline_stage(model: Model) -> PipelineLastLayer | None:
    """The layer that ends this rank's stage, where the model is split by the generic
    pipeline split. Only the last stage's logits are the model's: during prefill, no stage
    hands its output back to the others (PipelineLastLayer.is_prefill)."""
    for layer in model.layers:
        if isinstance(layer, PipelineLastLayer):
            return layer
    return None


def _from_last_stage(
    scores: PromptScores, group: mx.distributed.Group, last_rank: int
) -> PromptScores:
    """The last stage's scores, on every rank. As a generated token's log-probabilities are
    every rank's once PipelineLastLayer has gathered the last stage's output, the scores
    are gathered from all ranks and the last stage's kept: a prompt's scores are a few
    numbers a position, where its output is a hidden state a position."""
    rows = scores.ids.shape[0]
    gathered = [
        mx.distributed.all_gather(part, group=group)
        for part in (scores.ids, scores.logprobs)
    ]
    # Waited for here, as PipelineLastLayer waits for its gather, not in a GPU command
    # buffer, which the GPU watchdog fails if the other ranks are slow to arrive
    mx.eval(*gathered)
    ids, logprobs = (
        part[last_rank * rows : (last_rank + 1) * rows] for part in gathered
    )
    return PromptScores(ids, logprobs)


def scored_prefill(
    model: Model,
    prompt_tokens: mx.array,
    cache: KVCacheType,
    group: mx.distributed.Group | None,
    top_k: int,
    step: int,
    on_prefill_progress: Callable[[int, int], None] | None,
    distributed_prompt_progress_callback: Callable[[], None] | None,
) -> tuple[float, PromptScores]:
    """Put every token of the prompt but its last in the cache, scoring the logits of each
    chunk of `step` tokens before the next is run: (tokens per second, the scores).

    Unlike prefill, which leaves the cache two tokens short of the prompt, this leaves it one
    short: the last token's logits are the first generated token's. Every rank runs the same
    chunks, so the ranks' collectives (inside the model, and the progress callbacks) match.
    Where the model is split by the generic pipeline split, the last stage scores and the
    other ranks get its scores at the end; elsewhere every rank has the model's logits."""
    inputs, targets = prompt_tokens[:-1], prompt_tokens[1:]
    total = len(inputs)
    if total == 0:
        empty = mx.zeros((0, top_k + 1))
        return 0.0, PromptScores(empty.astype(mx.int32), empty)

    start_time = time.perf_counter()
    last_stage = _last_pipeline_stage(model)
    scores_here = last_stage is None or last_stage.r == last_stage.s - 1

    def report(processed: int) -> None:
        if distributed_prompt_progress_callback is not None:
            distributed_prompt_progress_callback()
        if on_prefill_progress is not None:
            on_prefill_progress(processed, total)

    quantize_cache: Callable[..., None] = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=0,
        kv_group_size=KV_GROUP_SIZE,
        kv_bits=KV_BITS,
    )

    set_pipeline_prefill(model, is_prefill=True)
    # As in prefill: the decode batch's step may still be running
    mx.synchronize(generation_stream)
    mx_barrier(group)
    logger.info(f"Starting a scored prefill of {total} tokens, {step} a chunk")

    ids: list[mx.array] = []
    logprobs: list[mx.array] = []
    try:
        report(0)
        for start in range(0, total, step):
            end = min(start + step, total)
            with mx.stream(generation_stream):
                logits = model(inputs[start:end][None], cache=cache)[0]
                quantize_cache(cache)
                if scores_here:
                    chunk = score_logits(logits, targets[start:end], top_k)
                else:
                    zeros = mx.zeros((end - start, top_k + 1))
                    chunk = PromptScores(zeros.astype(mx.int32), zeros)
                # The chunk's logits are let go once its scores are evaluated. Every mlx-lm
                # cache has a state, a tree of arrays; the checker knows neither.
                mx.eval(chunk.ids, chunk.logprobs, [c.state for c in cache])  # type: ignore[union-attr, misc]
            ids.append(chunk.ids)
            logprobs.append(chunk.logprobs)
            report(end)
    finally:
        set_pipeline_prefill(model, is_prefill=False)

    scores = PromptScores(mx.concatenate(ids), mx.concatenate(logprobs))
    if last_stage is not None:
        assert group is not None, "a pipeline split has a group"
        scores = _from_last_stage(scores, group, last_stage.s - 1)

    elapsed = time.perf_counter() - start_time
    tokens_per_sec = total / elapsed if elapsed > 0 else 0.0
    logger.debug(
        f"Scored prefill complete: {total} tokens in {elapsed:.2f}s "
        f"({tokens_per_sec:.1f} tok/s)"
    )
    return tokens_per_sec, scores


def prompt_logprobs_rows(
    scores: PromptScores, prompt_tokens: list[int], tokenizer: TokenizerWrapper
) -> list[PromptPositionLogprobs]:
    """The scores as the API reports them: a row for each position of the prompt after the
    first, its tokens decoded. A token is decoded once, however often it appears."""
    decoded: dict[int, str] = {}

    def text(token_id: int) -> str:
        if token_id not in decoded:
            decoded[token_id] = tokenizer.decode([token_id])
        return decoded[token_id]

    k = scores.top_k
    rows: list[PromptPositionLogprobs] = []
    for token_id, ids, logprobs in zip(
        prompt_tokens[1:],
        cast(list[list[int]], scores.ids.tolist()),
        cast(list[list[float]], scores.logprobs.tolist()),
        strict=True,
    ):
        rows.append(
            PromptPositionLogprobs(
                token=TokenLogprob(token_id, logprobs[k], ids[k], text(token_id)),
                top=[
                    TokenLogprob(top_id, top_logprob, place, text(top_id))
                    for place, (top_id, top_logprob) in enumerate(
                        zip(ids[:k], logprobs[:k], strict=True), start=1
                    )
                ],
            )
        )
    return rows


def split_at_stop(
    pending: str, stop_sequences: Sequence[str], final: bool
) -> tuple[str, str, bool]:
    """Split the text not yet sent at the request's stop sequences: (the text to send now,
    the text held back, whether a stop sequence was reached).

    `pending` is the text held back last time followed by the new text; what was sent before
    it holds no stop sequence, nor the start of one. Text from the earliest stop sequence on is
    dropped. Without one, the longest end of `pending` that begins a stop sequence is held back
    until more text settles it, unless generation ends here (`final`)."""
    starts = [i for s in stop_sequences if s and (i := pending.find(s)) >= 0]
    if starts:
        return pending[: min(starts)], "", True
    held = 0
    if not final:
        for s in stop_sequences:
            for n in range(min(len(s) - 1, len(pending)), held, -1):
                if pending.endswith(s[:n]):
                    held = n
                    break
    cut = len(pending) - held
    return pending[:cut], pending[cut:], False


def ban_token_ids(token_ids: list[int]) -> Callable[[mx.array, mx.array], mx.array]:
    token_ids = [int(t) for t in token_ids]

    def proc(_history: mx.array, logits: mx.array) -> mx.array:
        for tid in token_ids:
            logits[..., tid] = -1e9
        return logits

    return proc


def eos_ids_from_tokenizer(tokenizer: TokenizerWrapper) -> list[int]:
    eos: list[int] | None = getattr(tokenizer, "eos_token_ids", None)
    if eos is None:
        return []
    return eos


def extract_top_logprobs(
    logprobs: mx.array,
    tokenizer: TokenizerWrapper,
    top_logprobs: int,
    selected_token: int,
    precomputed_indices: list[int] | None = None,
    precomputed_values: list[float] | None = None,
    precomputed_selected: float | None = None,
) -> tuple[float, list[TopLogprobItem]]:
    if (
        precomputed_indices is not None
        and precomputed_values is not None
        and precomputed_selected is not None
    ):
        top_indices_list: list[int] = precomputed_indices[:top_logprobs]
        top_values_list: list[float] = precomputed_values[:top_logprobs]
        selected_logprob = precomputed_selected
    else:
        selected_logprob_arr = logprobs[selected_token]
        top_logprobs = min(top_logprobs, logprobs.shape[0] - 1)
        top_indices = mx.argpartition(-logprobs, top_logprobs)[:top_logprobs]
        top_values = logprobs[top_indices]
        sort_order = mx.argsort(-top_values)
        top_indices = top_indices[sort_order]
        top_values = top_values[sort_order]
        mx.eval(selected_logprob_arr, top_indices, top_values)
        selected_logprob = float(selected_logprob_arr.item())
        top_indices_list = cast(list[int], top_indices.tolist())
        top_values_list = cast(list[float], top_values.tolist())

    # Convert to list of TopLogprobItem
    top_logprob_items: list[TopLogprobItem] = []
    for token_id, token_logprob in zip(top_indices_list, top_values_list, strict=True):
        if math.isnan(token_logprob):
            continue

        # Decode token ID to string
        token_str = tokenizer.decode([token_id])
        top_logprob_items.append(
            TopLogprobItem(
                token=token_str,
                logprob=token_logprob,
                bytes=list(token_str.encode("utf-8")),
                token_id=token_id,
            )
        )

    return selected_logprob, top_logprob_items
