import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, cast

import mlx.core as mx
from loguru import logger
from mlx_lm.generate import generation_stream
from mlx_lm.models.cache import RotatingKVCache
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.tokenizer_utils import StreamingDetokenizer, TokenizerWrapper

from exo.api.types import (
    CompletionTokensDetails,
    FinishReason,
    GenerationStats,
    PromptTokensDetails,
    TopLogprobItem,
    Usage,
)
from exo.engine.cache import (
    CacheSnapshot,
    KVPrefixCache,
    encode_prompt,
    make_kv_cache,
)
from exo.engine.constants import DEFAULT_TOP_LOGPROBS, MAX_TOKENS
from exo.engine.context_length import check_context_length
from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.generator.generate import (
    ban_token_ids,
    eos_ids_from_tokenizer,
    extract_top_logprobs,
    prefill,
    split_at_stop,
)
from exo.engine.models.registry import ServedModel
from exo.engine.progress import progress
from exo.engine.types import KVCacheType, Model
from exo.engine.utils_mlx import (
    apply_chat_template,
    fix_unmatched_think_end_tokens,
    mx_barrier,
    system_prompt_token_count,
)
from exo.types.runner_response import GenerationResponse
from exo.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)

_MIN_PREFIX_HIT_RATIO_TO_UPDATE = 0.5
# The tokens the penalties look back over, where the request doesn't say
_PENALTY_CONTEXT_SIZE = 20


def clamp_rotating_caches(cache: KVCacheType) -> None:
    """Cut each rotating cache a prefill left longer than its window back to the window, so
    that mlx-lm's merge of it into a batch behaves: a rotating cache keeps every key of a
    call of several tokens on top of its window."""
    for c in cache:
        if (
            isinstance(c, RotatingKVCache)
            and c.keys is not None
            and c.values is not None
            and c.keys.shape[2] > c.max_size
        ):
            trim_size = c.keys.shape[2] - c.max_size
            c.keys = c._trim(trim_size, c.keys)
            c.values = c._trim(trim_size, c.values)
            c._idx = c.max_size


def _stop_sequences(task_params: TextGenerationTaskParams) -> list[str]:
    if task_params.stop is None:
        return []
    if isinstance(task_params.stop, str):
        return [task_params.stop]
    return task_params.stop


@dataclass
class _EngineTask:
    task_params: TextGenerationTaskParams
    all_prompt_tokens: mx.array
    prefix_hit_length: int
    detokenizer: StreamingDetokenizer
    on_generation_token: Callable[[], None] | None = None
    # Text that may be the start of a stop sequence, not sent until that is settled
    held_text: str = ""
    completion_tokens: int = 0
    prefill_tps: float = 0.0
    prefix_cache_hit: Literal["none", "partial", "exact"] = "none"
    first_gen_token_time: float | None = None
    last_gen_token_time: float | None = None


@dataclass(eq=False)
class ExoBatchGenerator:
    model: Model
    tokenizer: TokenizerWrapper
    served: ServedModel
    group: mx.distributed.Group | None
    kv_prefix_cache: KVPrefixCache | None
    # The longest context the model takes; 0 if unknown
    context_length: int = 0

    _batch: DecodeBatch = field(init=False)
    _active_tasks: dict[int, _EngineTask] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._batch = DecodeBatch(
            self.model, frozenset(eos_ids_from_tokenizer(self.tokenizer))
        )

    @property
    def has_work(self) -> bool:
        return bool(self._active_tasks) or len(self._batch) > 0

    def submit(
        self,
        task_params: TextGenerationTaskParams,
        prompt: str,
        # Called with (processed, total, cached): of the `total` tokens to prefill,
        # `processed` are done; `cached` more came from the prefix cache
        on_prefill_progress: Callable[[int, int, int], None] | None = None,
        distributed_prompt_progress_callback: Callable[[], None] | None = None,
        on_generation_token: Callable[[], None] | None = None,
    ) -> int:
        all_prompt_tokens = encode_prompt(self.tokenizer, prompt)
        if not self.served.keeps_think_tags:
            all_prompt_tokens = fix_unmatched_think_end_tokens(
                all_prompt_tokens, self.tokenizer
            )

        # Before any work on a request the model can't take (and any collective)
        check_context_length(
            len(all_prompt_tokens), task_params.max_output_tokens, self.context_length
        )

        is_bench = task_params.bench

        prefix_hit_length = 0
        matched_index: int | None = None
        is_exact_hit = False
        prompt_tokens = all_prompt_tokens

        if self.kv_prefix_cache is not None and (
            not is_bench or task_params.use_prefix_cache
        ):
            cache, remaining_tokens, matched_index, is_exact_hit = (
                self.kv_prefix_cache.get_kv_cache(self.model, all_prompt_tokens)
            )
            prefix_hit_length = len(all_prompt_tokens) - len(remaining_tokens)
            if prefix_hit_length > 0:
                logger.info(
                    f"KV cache hit: {prefix_hit_length}/{len(all_prompt_tokens)} tokens "
                    f"cached ({100 * prefix_hit_length / len(all_prompt_tokens):.1f}%)"
                )
                prompt_tokens = remaining_tokens
        else:
            cache = make_kv_cache(self.model)

        seed = task_params.seed if task_params.seed is not None else 42
        mx.random.seed(seed)

        sampler = make_sampler(
            temp=task_params.temperature
            if task_params.temperature is not None
            else 0.7,
            top_p=task_params.top_p if task_params.top_p is not None else 1.0,
            min_p=task_params.min_p if task_params.min_p is not None else 0.05,
            top_k=task_params.top_k if task_params.top_k is not None else 0,
        )

        # The request's progress counts the tokens the prefix cache already held
        def report_prefill(processed: int, total: int) -> None:
            if on_prefill_progress is not None:
                on_prefill_progress(processed, total, prefix_hit_length)

        _prefill_tps, _prefill_tokens, cache_snapshots = prefill(
            self.model,
            self.tokenizer,
            sampler,
            prompt_tokens[:-1],
            cache,
            self.group,
            report_prefill,
            distributed_prompt_progress_callback,
        )

        prefix_cache_hit: Literal["none", "partial", "exact"] = "none"
        if matched_index is not None and prefix_hit_length > 0:
            assert self.kv_prefix_cache is not None
            if is_exact_hit:
                prefix_cache_hit = "exact"
                _prefill_tps = self.kv_prefix_cache.prefill_tps[matched_index]
            else:
                prefix_cache_hit = "partial"

        clamp_rotating_caches(cache)

        if not is_bench or task_params.use_prefix_cache:
            min_prefix_hit_length = max(
                1000, system_prompt_token_count(task_params, self.tokenizer)
            )
            self._save_prefix_cache(
                all_prompt_tokens,
                list(cache),
                cache_snapshots,
                prefix_hit_length,
                matched_index,
                min_prefix_hit_length,
                prefill_tps=_prefill_tps,
            )

        last_tokens = prompt_tokens[-2:]

        repetition_context_size = (
            task_params.repetition_context_size
            if task_params.repetition_context_size is not None
            else _PENALTY_CONTEXT_SIZE
        )
        logits_processors: list[Callable[[mx.array, mx.array], mx.array]] = (
            make_logits_processors(
                repetition_penalty=task_params.repetition_penalty,
                repetition_context_size=repetition_context_size,
                presence_penalty=task_params.presence_penalty,
                presence_context_size=_PENALTY_CONTEXT_SIZE,
                frequency_penalty=task_params.frequency_penalty,
                frequency_context_size=_PENALTY_CONTEXT_SIZE,
            )
        )
        # The most of the row's last tokens the penalties read (mlx-lm's read
        # tokens[-context_size:], all of them for a context size below 1)
        penalty_history = (
            max(repetition_context_size, _PENALTY_CONTEXT_SIZE)
            if repetition_context_size > 0
            else None
        )
        if is_bench:
            # Only sample length eos tokens
            eos_ids = eos_ids_from_tokenizer(self.tokenizer)
            logits_processors = [ban_token_ids(eos_ids), *logits_processors]

        max_tokens = task_params.max_output_tokens or MAX_TOKENS

        uid = self._batch.add(
            cast(list[int], last_tokens.tolist()),
            list(cache),
            sampler,
            logits_processors,
            max_tokens,
            penalty_history,
        )

        self._active_tasks[uid] = _EngineTask(
            task_params=task_params,
            all_prompt_tokens=all_prompt_tokens,
            prefix_hit_length=prefix_hit_length,
            detokenizer=self.tokenizer.detokenizer,
            on_generation_token=on_generation_token,
            prefill_tps=_prefill_tps,
            prefix_cache_hit=prefix_cache_hit,
        )

        return uid

    def step(self) -> list[tuple[int, GenerationResponse]]:
        if not self.has_work:
            return []

        responses = self._batch.step(
            want_top_k=any(t.task_params.logprobs for t in self._active_tasks.values())
        )

        results: list[tuple[int, GenerationResponse]] = []

        for response in responses:
            state = self._active_tasks[response.uid]
            now = time.perf_counter()
            if state.first_gen_token_time is None:
                state.first_gen_token_time = now
            state.last_gen_token_time = now
            if state.on_generation_token is not None:
                state.on_generation_token()
            if response.finish_reason != "stop":
                state.detokenizer.add_token(response.token)
            if response.finish_reason is not None:
                state.detokenizer.finalize()
            text = state.detokenizer.last_segment
            state.completion_tokens += 1
            if state.task_params.bench:
                delta = now - state.first_gen_token_time
                logger.debug(
                    f"[bench] uid={response.uid} tok#{state.completion_tokens} {text!r} t={delta:.4f}s"
                )

            finish_reason: FinishReason | None = cast(
                FinishReason | None, response.finish_reason
            )
            task_params = state.task_params
            text, state.held_text, stop_matched = split_at_stop(
                state.held_text + text,
                _stop_sequences(task_params),
                final=finish_reason is not None,
            )
            if stop_matched:
                if finish_reason is None:
                    # Its row would go on decoding: it ends at the batch's next step
                    self._batch.cancel(response.uid)
                finish_reason = "stop"

            is_done = finish_reason is not None

            logprob: float | None = None
            top_logprobs: list[TopLogprobItem] | None = None
            if task_params.logprobs:
                precomputed_indices, precomputed_values, precomputed_selected = (
                    response.top_k or (None, None, None)
                )
                with mx.stream(generation_stream):
                    logprob, top_logprobs = extract_top_logprobs(
                        logprobs=response.logprobs,
                        tokenizer=self.tokenizer,
                        top_logprobs=task_params.top_logprobs
                        if task_params.top_logprobs is not None
                        else DEFAULT_TOP_LOGPROBS,
                        selected_token=response.token,
                        precomputed_indices=precomputed_indices,
                        precomputed_values=precomputed_values,
                        precomputed_selected=precomputed_selected,
                    )

            stats: GenerationStats | None = None
            usage: Usage | None = None
            if is_done:
                if state.completion_tokens > 1:
                    gen_span = state.last_gen_token_time - state.first_gen_token_time
                    generation_tps = (
                        (state.completion_tokens - 1) / gen_span
                        if gen_span > 0
                        else 0.0
                    )
                else:
                    generation_tps = 0.0

                stats = GenerationStats(
                    prompt_tps=state.prefill_tps,
                    generation_tps=generation_tps,
                    prompt_tokens=len(state.all_prompt_tokens),
                    generation_tokens=state.completion_tokens,
                    peak_memory_usage=mx.get_peak_memory(),
                    prefix_cache_hit=state.prefix_cache_hit,
                )
                total_prompt_tokens = len(state.all_prompt_tokens)
                usage = Usage(
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=state.completion_tokens,
                    total_tokens=total_prompt_tokens + state.completion_tokens,
                    prompt_tokens_details=PromptTokensDetails(
                        cached_tokens=state.prefix_hit_length
                    ),
                    completion_tokens_details=CompletionTokensDetails(
                        reasoning_tokens=0
                    ),
                )

            results.append(
                (
                    response.uid,
                    GenerationResponse(
                        text=text,
                        token=response.token,
                        logprob=logprob,
                        top_logprobs=top_logprobs,
                        finish_reason=finish_reason,
                        stats=stats,
                        usage=usage,
                    ),
                )
            )

            if is_done:
                del self._active_tasks[response.uid]

        return results

    def cancel(self, uids: list[int]) -> None:
        for uid in uids:
            self._batch.cancel(uid)
            self._active_tasks.pop(uid, None)

    def close(self) -> None:
        mx.clear_cache()

    def _save_prefix_cache(
        self,
        all_prompt_tokens: mx.array,
        cache: KVCacheType,
        cache_snapshots: list[CacheSnapshot] | None,
        prefix_hit_length: int,
        matched_index: int | None,
        min_prefix_hit_length: int = 1000,
        prefill_tps: float = 0.0,
    ) -> None:
        if self.kv_prefix_cache is None:
            return

        try:
            hit_ratio = (
                prefix_hit_length / len(all_prompt_tokens)
                if len(all_prompt_tokens) > 0
                else 0.0
            )
            if matched_index is not None and (
                prefix_hit_length >= min_prefix_hit_length
                and hit_ratio >= _MIN_PREFIX_HIT_RATIO_TO_UPDATE
            ):
                self.kv_prefix_cache.update_kv_cache(
                    matched_index,
                    all_prompt_tokens,
                    cache,
                    cache_snapshots,
                    restore_pos=prefix_hit_length,
                    prefill_tps=prefill_tps,
                )
            else:
                self.kv_prefix_cache.add_kv_cache(
                    all_prompt_tokens,
                    cache,
                    cache_snapshots,
                    prefill_tps=prefill_tps,
                )
        # The request has its answer; whatever goes wrong keeping the cache must not take it back
        except Exception:  # noqa: BLE001
            logger.warning("Failed to save prefix cache", exc_info=True)


def warmup_inference(
    model: Model,
    tokenizer: TokenizerWrapper,
    group: mx.distributed.Group | None,
    served: ServedModel,
) -> int:
    """Generate a few tokens, so that the first request doesn't pay for what the first
    forward pass does. Returns how many tokens to generate between checks for cancellation:
    about a second's worth."""
    logger.info(f"warming up inference for instance: {served.model_id}")

    content = InputMessageContent(
        "Prompt to warm up the inference engine. Repeat this."
    )

    warmup_task_params = TextGenerationTaskParams(
        model=served.model_id,
        input=[InputMessage(role="user", content=content)],
        max_output_tokens=50,
        temperature=0.0,
    )

    warmup_prompt = apply_chat_template(
        tokenizer=tokenizer,
        task_params=warmup_task_params,
        served=served,
    )

    # Its own generator, without a prefix cache: the warm-up prompt is not worth keeping
    generator = ExoBatchGenerator(
        model=model,
        tokenizer=tokenizer,
        served=served,
        group=group,
        kv_prefix_cache=None,
    )

    tokens_generated = 0

    mx_barrier(group)

    logger.info("Generating warmup tokens")

    t = time.monotonic()

    generator.submit(task_params=warmup_task_params, prompt=warmup_prompt)
    while generator.has_work:
        for _uid, _response in generator.step():
            tokens_generated += 1
            progress.tick()

    # The tokens warm-up made in a second (its prefill counted in the time), at most 100
    check_for_cancel_every = min(
        math.ceil(tokens_generated / max(time.monotonic() - t, 0.001)), 100
    )

    mx_barrier(group)

    logger.info(f"warmed up by generating {tokens_generated} tokens")
    if group is not None:
        gathered = mx.distributed.all_gather(
            mx.array([check_for_cancel_every]), group=group
        )
        # On the CPU before the GPU max (see PipelineLastLayer)
        mx.eval(gathered)
        check_for_cancel_every = int(mx.max(gathered).item())

    logger.info(
        f"runner checking for cancellation every {check_for_cancel_every} tokens"
    )

    return check_for_cancel_every
