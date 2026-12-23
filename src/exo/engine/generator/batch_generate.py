import functools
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
from mlx_lm.tokenizer_utils import (
    BPEStreamingDetokenizer,
    SPMStreamingDetokenizer,
    StreamingDetokenizer,
    TokenizerWrapper,
)

from exo.api.types import (
    CompletionTokensDetails,
    FinishReason,
    GenerationStats,
    PromptTokensDetails,
    TopLogprobItem,
    Usage,
)
from exo.engine.caches.prefix import (
    CacheSnapshot,
    KVPrefixCache,
    encode_prompt,
    make_kv_cache,
)
from exo.engine.constants import DEFAULT_TOP_LOGPROBS, MAX_TOKENS
from exo.engine.context_length import RequestRefusedError, check_context_length
from exo.engine.drafters.drafter import Drafter, DraftPrompt
from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.generator.generate import (
    ban_token_ids,
    eos_ids_from_tokenizer,
    extract_top_logprobs,
    prefill,
    prompt_logprobs_rows,
    scored_prefill,
    scored_prefill_step,
    split_at_stop,
)
from exo.engine.generator.media_prefill import media_prefill
from exo.engine.images import decode_image
from exo.engine.media import MediaPrompt, MediaRefusedError, RequestMedia
from exo.engine.models.registry import ServedModel
from exo.engine.models.taps import LayerOutputs
from exo.engine.progress import progress
from exo.engine.types import KVCacheType, Model
from exo.engine.utils_mlx import (
    apply_chat_template,
    fix_unmatched_think_end_tokens,
    mx_barrier,
    system_prompt_token_count,
)
from exo.request_errors import InvalidRequest
from exo.types.prompt_logprobs import PromptPositionLogprobs
from exo.types.runner_response import NO_TOKEN, GenerationResponse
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


def _draft_prompt(
    tokens: mx.array, start: int, hidden: mx.array | None, skipped: int
) -> DraftPrompt:
    """What a drafter starts from of a request that joins the batch: `tokens`, which its prefill
    left in its cache from the `start`-th on, with what the layers the drafter reads left for
    them in the prefill's passes (LayerOutputs.recorded: `hidden` is without the first
    `skipped` tokens, and may run past the last). Not what the prefix cache held: the model
    made no pass over it."""
    skipped = min(skipped, len(tokens))
    count = len(tokens) - skipped
    return DraftPrompt(
        start=start + skipped,
        tokens=cast(list[int], tokens[skipped:].tolist()),
        hidden=None if hidden is None or count == 0 else hidden[0, :count],
    )


def _generates_nothing(task_params: TextGenerationTaskParams) -> bool:
    """A completion of max_tokens 0: its prompt is scored, if it asks for that, and nothing
    is generated. A chat's 0 is not: Ollama's clients, for one, send it for no limit."""
    return task_params.prompt is not None and task_params.max_output_tokens == 0


def _seeded_sampler(
    task_params: TextGenerationTaskParams,
) -> Callable[[mx.array], mx.array]:
    """The request's sampler, with MLX's random state seeded as the request says"""
    seed = task_params.seed if task_params.seed is not None else 42
    mx.random.seed(seed)

    return make_sampler(
        temp=task_params.temperature if task_params.temperature is not None else 0.7,
        top_p=task_params.top_p if task_params.top_p is not None else 1.0,
        min_p=task_params.min_p if task_params.min_p is not None else 0.05,
        top_k=task_params.top_k if task_params.top_k is not None else 0,
    )


def _stop_sequences(task_params: TextGenerationTaskParams) -> list[str]:
    if task_params.stop is None:
        return []
    if isinstance(task_params.stop, str):
        return [task_params.stop]
    return task_params.stop


class _ContinuingBPEStreamingDetokenizer(BPEStreamingDetokenizer):
    """mlx-lm's BPE detokenizer, keeping the space its first text starts with"""

    def _maybe_trim_space(self, current_text: str) -> str:
        return current_text


def reply_detokenizer(
    tokenizer: TokenizerWrapper, task_params: TextGenerationTaskParams
) -> StreamingDetokenizer:
    """A reply's detokenizer. mlx-lm's drop the space a reply's first token starts with, as a
    chat reply wants; a completion's text continues its prompt, and keeps it, as vLLM's
    does (" woman", not "woman", after "she is always the"). A tokenizer with neither of
    mlx-lm's SPM and BPE detokenizers decodes as it decodes."""
    detokenizer: StreamingDetokenizer = tokenizer.detokenizer
    if task_params.prompt is None:
        return detokenizer
    if type(detokenizer) is SPMStreamingDetokenizer:
        detokenizer.trim_space = False
    elif type(detokenizer) is BPEStreamingDetokenizer:
        continuing = _ContinuingBPEStreamingDetokenizer.__new__(
            _ContinuingBPEStreamingDetokenizer
        )
        continuing.__dict__.update(detokenizer.__dict__)
        return continuing
    return detokenizer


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
    # Its prompt's log-probabilities, if it asked for them, until its first response
    prompt_logprobs: list[PromptPositionLogprobs] | None = None


@dataclass(eq=False)
class ExoBatchGenerator:
    model: Model
    tokenizer: TokenizerWrapper
    served: ServedModel
    group: mx.distributed.Group | None
    kv_prefix_cache: KVPrefixCache | None
    # The longest context the model takes; 0 if unknown
    context_length: int = 0
    # How many tokens each chunk of a scored prefill takes; None for as many as fit
    # (scored_prefill_step)
    scored_prefill_chunk: int | None = None
    # What drafts the requests' next tokens, the hidden states it reads of the model's
    # passes, and the most tokens it is asked for at a step (0 for no drafting): a request
    # alone in the batch then takes several tokens a step
    drafter: Drafter | None = None
    hidden_states: LayerOutputs | None = None
    draft_tokens: int = 0

    _batch: DecodeBatch = field(init=False)
    _active_tasks: dict[int, _EngineTask] = field(default_factory=dict, init=False)
    # Replies of requests that ended as they started (a completion that generates
    # nothing), which the next step reports
    _finished: list[tuple[int, GenerationResponse]] = field(
        default_factory=list, init=False
    )

    def __post_init__(self) -> None:
        self._batch = DecodeBatch(
            self.model,
            frozenset(eos_ids_from_tokenizer(self.tokenizer)),
            drafter=None if self.drafter is None else self.drafter.batch(),
            draft_tokens=self.draft_tokens,
            hidden_states=self.hidden_states,
        )

    @property
    def has_work(self) -> bool:
        return bool(self._active_tasks) or len(self._batch) > 0 or bool(self._finished)

    def submit(
        self,
        task_params: TextGenerationTaskParams,
        # The chat template's text, or a completion's prompt as it was given
        prompt: str | list[int],
        # Called with (processed, total, cached): of the `total` tokens to prefill,
        # `processed` are done; `cached` more came from the prefix cache
        on_prefill_progress: Callable[[int, int, int], None] | None = None,
        distributed_prompt_progress_callback: Callable[[], None] | None = None,
        on_generation_token: Callable[[], None] | None = None,
    ) -> int:
        if task_params.prompt is not None:
            all_prompt_tokens = self._completion_prompt_tokens(prompt)
        else:
            assert isinstance(prompt, str), "a chat's prompt is its template's text"
            all_prompt_tokens = encode_prompt(self.tokenizer, prompt)
            if not self.served.keeps_think_tags:
                all_prompt_tokens = fix_unmatched_think_end_tokens(
                    all_prompt_tokens, self.tokenizer
                )

        # A prompt with images is its family's: each placeholder becomes the image's tokens
        media_prompt = self._media_prompt(task_params, all_prompt_tokens)
        if media_prompt is not None:
            all_prompt_tokens = mx.array(list(media_prompt.tokens))

        # Before any work on a request the model can't take (and any collective)
        check_context_length(
            len(all_prompt_tokens), task_params.max_output_tokens, self.context_length
        )

        if task_params.prompt_logprobs is not None or _generates_nothing(task_params):
            if media_prompt is not None:
                raise RequestRefusedError(
                    InvalidRequest("a prompt with images cannot be scored")
                )
            return self._submit_scored(
                task_params,
                all_prompt_tokens,
                on_prefill_progress,
                distributed_prompt_progress_callback,
                on_generation_token,
            )

        is_bench = task_params.bench

        prefix_hit_length = 0
        matched_index: int | None = None
        is_exact_hit = False
        prompt_tokens = all_prompt_tokens
        # What the prefix cache knows the prompt by: its tokens, but where an image is
        cache_key = (
            all_prompt_tokens
            if media_prompt is None
            else mx.array(media_prompt.cache_key)
        )

        if self.kv_prefix_cache is not None and (
            not is_bench or task_params.use_prefix_cache
        ):
            cache, remaining_tokens, matched_index, is_exact_hit = (
                self.kv_prefix_cache.get_kv_cache(self.model, cache_key)
            )
            prefix_hit_length = len(all_prompt_tokens) - len(remaining_tokens)
            if prefix_hit_length > 0:
                logger.info(
                    f"KV cache hit: {prefix_hit_length}/{len(all_prompt_tokens)} tokens "
                    f"cached ({100 * prefix_hit_length / len(all_prompt_tokens):.1f}%)"
                )
                prompt_tokens = all_prompt_tokens[prefix_hit_length:]
        else:
            cache = make_kv_cache(self.model)

        sampler = _seeded_sampler(task_params)

        # The request's progress counts the tokens the prefix cache already held
        def report_prefill(processed: int, total: int) -> None:
            if on_prefill_progress is not None:
                on_prefill_progress(processed, total, prefix_hit_length)

        if self.drafter is not None and self.hidden_states is not None:
            # The prefill's passes run two tokens past what the cache keeps (but for a
            # prompt with media's, which stop there)
            history = self.drafter.history
            self.hidden_states.record(None if history is None else history + 2)
        position_gap = 0
        try:
            if media_prompt is None:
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
            else:
                # Up to its last two tokens, which the decode batch feeds as prefill
                # leaves it to
                _prefill_tps, cache_snapshots = media_prefill(
                    self.model,
                    media_prompt,
                    prefix_hit_length,
                    max(prefix_hit_length, len(all_prompt_tokens) - 2),
                    cache,
                    self.group,
                    report_prefill,
                    distributed_prompt_progress_callback,
                )
                position_gap = media_prompt.position_gap
        finally:
            recorded = (
                (None, 0)
                if self.drafter is None or self.hidden_states is None
                else self.hidden_states.recorded()
            )
        # All but the last two of the tokens prefilled: the passes ran past those, to the
        # one before the last and a token of the model's own, which the cache does not keep
        draft_prompt = _draft_prompt(prompt_tokens[:-2], prefix_hit_length, *recorded)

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
                cache_key,
                list(cache),
                cache_snapshots,
                prefix_hit_length,
                matched_index,
                min_prefix_hit_length,
                prefill_tps=_prefill_tps,
            )

        uid = self._join_batch(
            task_params,
            sampler,
            prompt_tokens[-2:],
            cache,
            draft_prompt,
            position_gap,
        )

        self._active_tasks[uid] = _EngineTask(
            task_params=task_params,
            all_prompt_tokens=all_prompt_tokens,
            prefix_hit_length=prefix_hit_length,
            detokenizer=reply_detokenizer(self.tokenizer, task_params),
            on_generation_token=on_generation_token,
            prefill_tps=_prefill_tps,
            prefix_cache_hit=prefix_cache_hit,
        )

        return uid

    def _submit_scored(
        self,
        task_params: TextGenerationTaskParams,
        all_prompt_tokens: mx.array,
        on_prefill_progress: Callable[[int, int, int], None] | None,
        distributed_prompt_progress_callback: Callable[[], None] | None,
        on_generation_token: Callable[[], None] | None,
    ) -> int:
        """Start a request that asked for its prompt's log-probabilities, or a completion
        that generates nothing (which needs no prefill unless it asked for them).

        The prefix cache is neither read nor added to. Positions it held would have no logits
        to score, and a cache that this prefill leaves one token short of the prompt is not
        what it keeps. A request that asks for its prompt's log-probabilities is a check of
        the model, so it runs the whole prompt every time."""
        sampler = _seeded_sampler(task_params)
        cache = make_kv_cache(self.model)
        prefill_tps = 0.0
        recorded: tuple[mx.array | None, int] = (None, 0)
        prompt_logprobs: list[PromptPositionLogprobs] | None = None
        if task_params.prompt_logprobs is not None:

            def report_prefill(processed: int, total: int) -> None:
                if on_prefill_progress is not None:
                    on_prefill_progress(processed, total, 0)

            if self.drafter is not None and self.hidden_states is not None:
                self.hidden_states.record(self.drafter.history)
            prefill_tps, scores = scored_prefill(
                self.model,
                all_prompt_tokens,
                cache,
                self.group,
                task_params.prompt_logprobs,
                self.scored_prefill_chunk or scored_prefill_step(self._vocabulary_size),
                report_prefill,
                distributed_prompt_progress_callback,
            )
            if self.drafter is not None and self.hidden_states is not None:
                recorded = self.hidden_states.recorded()
            # Only rank 0 answers the API: the other ranks' replies go nowhere
            if self.group is None or self.group.rank() == 0:
                prompt_logprobs = prompt_logprobs_rows(
                    scores,
                    cast(list[int], all_prompt_tokens.tolist()),
                    self.tokenizer,
                )

        if _generates_nothing(task_params):
            uid = self._batch.new_uid()
            prompt_token_count = len(all_prompt_tokens)
            self._finished.append(
                (
                    uid,
                    GenerationResponse(
                        text="",
                        token=NO_TOKEN,
                        finish_reason="length",
                        stats=GenerationStats(
                            prompt_tps=prefill_tps,
                            generation_tps=0.0,
                            prompt_tokens=prompt_token_count,
                            generation_tokens=0,
                            peak_memory_usage=mx.get_peak_memory(),
                        ),
                        usage=Usage(
                            prompt_tokens=prompt_token_count,
                            completion_tokens=0,
                            total_tokens=prompt_token_count,
                            prompt_tokens_details=PromptTokensDetails(),
                            completion_tokens_details=CompletionTokensDetails(),
                        ),
                        prompt_logprobs=prompt_logprobs,
                    ),
                )
            )
            return uid

        clamp_rotating_caches(cache)
        # The cache holds all of the prompt but its last token, which the batch feeds it
        uid = self._join_batch(
            task_params,
            sampler,
            all_prompt_tokens[-1:],
            cache,
            _draft_prompt(all_prompt_tokens[:-1], 0, *recorded),
        )
        self._active_tasks[uid] = _EngineTask(
            task_params=task_params,
            all_prompt_tokens=all_prompt_tokens,
            prefix_hit_length=0,
            detokenizer=reply_detokenizer(self.tokenizer, task_params),
            on_generation_token=on_generation_token,
            prefill_tps=prefill_tps,
            prompt_logprobs=prompt_logprobs,
        )
        return uid

    def _completion_prompt_tokens(self, prompt: str | list[int]) -> mx.array:
        """A completion's prompt as the model reads it. Text is tokenized as vLLM tokenizes a
        completion's: with the tokenizer's own special tokens (a BOS, for a tokenizer that
        adds one), and nothing more. Token ids are taken as they are, once they are known to
        be the tokenizer's."""
        if isinstance(prompt, str):
            tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
        else:
            tokens = prompt
        if not tokens:
            raise RequestRefusedError(InvalidRequest("the prompt has no tokens"))
        unknown = [token for token in tokens if not 0 <= token < self._vocabulary_size]
        if unknown:
            raise RequestRefusedError(
                InvalidRequest(
                    f"token {unknown[0]} of the prompt is not one of the tokenizer's "
                    f"{self._vocabulary_size}"
                )
            )
        return mx.array(tokens)

    @functools.cached_property
    def _vocabulary_size(self) -> int:
        """One more than the tokenizer's largest token id"""
        return max(self.tokenizer.get_vocab().values()) + 1

    def _media_prompt(
        self, task_params: TextGenerationTaskParams, tokens: mx.array
    ) -> MediaPrompt | None:
        """The request's prompt with its images, from its template's tokens; None for a
        request without any. Refuses images the model or the engine does not take."""
        if not task_params.images:
            return None
        media = self.served.media
        if media is None:
            raise RequestRefusedError(InvalidRequest("the model does not take images"))
        try:
            images = [decode_image(url) for url in task_params.images]
            prompt = media.prompt(
                cast(list[int], tokens.tolist()), RequestMedia(images=images)
            )
        except MediaRefusedError as error:
            raise RequestRefusedError(InvalidRequest(str(error))) from None
        if not prompt.ends_in_text(2):
            raise RequestRefusedError(
                InvalidRequest("the prompt ends in an image, with no text after it")
            )
        return prompt

    def _join_batch(
        self,
        task_params: TextGenerationTaskParams,
        sampler: Callable[[mx.array], mx.array],
        last_tokens: mx.array,
        cache: KVCacheType,
        draft_prompt: DraftPrompt | None = None,
        position_gap: int = 0,
    ) -> int:
        """The request joins the decode batch: its cache holds its prompt but for
        `last_tokens`, and `draft_prompt` is what a drafter starts from. Returns its uid."""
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
        if task_params.bench:
            # Only sample length eos tokens
            eos_ids = eos_ids_from_tokenizer(self.tokenizer)
            logits_processors = [ban_token_ids(eos_ids), *logits_processors]

        max_tokens = task_params.max_output_tokens or MAX_TOKENS

        return self._batch.add(
            cast(list[int], last_tokens.tolist()),
            list(cache),
            sampler,
            logits_processors,
            max_tokens,
            penalty_history,
            draft_prompt,
            position_gap,
        )

    def step(self) -> list[tuple[int, GenerationResponse]]:
        if not self.has_work:
            return []

        responses = self._batch.step(
            want_top_k=any(t.task_params.logprobs for t in self._active_tasks.values())
        )

        results, self._finished = self._finished, []

        for response in responses:
            # A step can bring several tokens of one request (checked drafts): those after
            # the one a stop sequence ended it at are not its tokens
            if response.uid not in self._active_tasks:
                continue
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
                        prompt_logprobs=state.prompt_logprobs,
                    ),
                )
            )
            state.prompt_logprobs = None

            if is_done:
                del self._active_tasks[response.uid]
                drafts = self._batch.take_draft_counts(response.uid)
                if drafts is not None and drafts.steps:
                    logger.info(
                        f"Drafting: the model kept {drafts.accepted} of {drafts.drafted} "
                        f"drafted tokens over {drafts.steps} steps "
                        f"({1 + drafts.accepted / drafts.steps:.2f} tokens a step)"
                    )

        return results

    def cancel(self, uids: list[int]) -> None:
        for uid in uids:
            self._batch.cancel(uid)
            self._batch.take_draft_counts(uid)
            self._active_tasks.pop(uid, None)
        self._finished = [(uid, r) for uid, r in self._finished if uid not in uids]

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
