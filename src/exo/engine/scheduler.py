"""The engine that runs requests on a loaded model: BatchGenerator, whose requests share
batched decode steps.

Each rank of the model has one, and they move in step: every rank takes the same requests and
cancellations at the same points of its work (`sync`), so every rank starts, runs and ends the
same requests in the same order, which the collectives inside the model need.
"""

from collections import deque
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field

import mlx.core as mx
from jinja2 import TemplateError
from loguru import logger
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.engine.caches.prefix import KVPrefixCache
from exo.engine.context_length import RequestRefusedError
from exo.engine.drafters.drafter import Drafter
from exo.engine.generator.batch_generate import ExoBatchGenerator, warmup_inference
from exo.engine.generator.generate import PrefillCancelled
from exo.engine.model_output_parsers import apply_all_parsers, map_responses_to_chunks
from exo.engine.models.registry import ServedModel
from exo.engine.models.taps import LayerOutputs
from exo.engine.ranks import Mailbox
from exo.engine.tool_parsers import ToolParser
from exo.engine.types import Model
from exo.engine.utils_mlx import apply_chat_template
from exo.request_errors import InvalidRequest, user_facing_detail
from exo.types.chunks import (
    Chunk,
    ErrorChunk,
    GenerationChunk,
    PrefillProgressChunk,
)
from exo.types.common import CommandId, ModelId
from exo.types.runner_response import GenerationResponse
from exo.types.tasks import TextGeneration
from exo.types.text_generation import TextGenerationTaskParams

# Takes what the model says of a request: a chunk of its reply (or of its prefill's progress),
# then None once the model is done with it (after its last chunk, or with none if it was
# cancelled). Called on every rank, as it happens.
Emit = Callable[[CommandId, Chunk | None], None]


class GeneratorQueue[T]:
    def __init__(self) -> None:
        self._q = deque[T]()

    def push(self, t: T) -> None:
        self._q.append(t)

    def gen(self) -> Generator[T | None]:
        while True:
            if len(self._q) == 0:
                yield None
            else:
                yield self._q.popleft()


def _render_prompt(
    tokenizer: TokenizerWrapper, params: TextGenerationTaskParams, served: ServedModel
) -> str | list[int]:
    """The request's prompt, from the model's chat template; a completion's, as it was given.
    A template that can't render the request (roles out of order, say) refuses it: the
    request is at fault, not the model."""
    if params.prompt is not None:
        return params.prompt
    if params.images and served.media is None:
        # Before the template is asked to render parts it was not written for
        raise RequestRefusedError(InvalidRequest("the model does not take images"))
    try:
        return apply_chat_template(tokenizer, params, served)
    except TemplateError as error:
        raise RequestRefusedError(
            InvalidRequest(
                f"the model's chat template failed: {user_facing_detail(str(error))}"
            )
        ) from error


@dataclass(eq=False, kw_only=True)
class BatchGenerator:
    model: Model
    tokenizer: TokenizerWrapper
    group: mx.distributed.Group | None
    kv_prefix_cache: KVPrefixCache | None
    tool_parser: ToolParser | None
    served: ServedModel
    mailbox: Mailbox
    emit: Emit
    # The longest context the model takes; 0 if unknown (see context_length)
    context_length: int = 0
    check_for_cancel_every: int = 50
    # The most requests generating at once; the rest wait their turn
    max_concurrent: int = 8
    # What drafts the requests' next tokens, and the most it is asked for at a step
    drafter: Drafter | None = None
    hidden_states: LayerOutputs | None = None
    draft_tokens: int = 0

    # Requests every rank has, in the order every rank starts them
    _queue: deque[TextGeneration] = field(default_factory=deque, init=False)
    _cancelled: set[CommandId] = field(default_factory=set, init=False)
    _gen: ExoBatchGenerator = field(init=False)
    _active_tasks: dict[
        int,
        tuple[
            TextGeneration,
            GeneratorQueue[GenerationResponse],
            Iterator[GenerationChunk | None],
        ],
    ] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._gen = ExoBatchGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            served=self.served,
            group=self.group,
            kv_prefix_cache=self.kv_prefix_cache,
            context_length=self.context_length,
            drafter=self.drafter,
            hidden_states=self.hidden_states,
            draft_tokens=self.draft_tokens,
        )

    @property
    def model_id(self) -> ModelId:
        return self.served.model_id

    def warmup(self) -> None:
        self.check_for_cancel_every = warmup_inference(
            model=self.model,
            tokenizer=self.tokenizer,
            group=self.group,
            served=self.served,
        )

    def sync(self) -> None:
        """Take the requests and cancellations that arrived, the same on every rank."""
        update = self.mailbox.sync()
        self._queue.extend(update.tasks)
        self._cancelled.update(update.cancelled)

    def _parsed(
        self,
        task: TextGeneration,
        prompt: str | list[int],
        queue: GeneratorQueue[GenerationResponse],
    ) -> Iterator[GenerationChunk | None]:
        """The request's chunks, from the model's responses pushed to `queue`. A
        completion's text is the model's, as it is: it was prompted with no template, so
        there is no telling what its thinking or tool calls would look like."""
        if (
            task.task_params.bench
            or task.task_params.prompt is not None
            or not isinstance(prompt, str)
        ):
            return (map_responses_to_chunks(r, self.model_id) for r in queue.gen())
        return apply_all_parsers(
            queue.gen(),
            prompt,
            self.tool_parser,
            self.tokenizer,
            self.served,
            task.task_params.tools,
        )

    def _refuse(self, task: TextGeneration, refusal: RequestRefusedError) -> None:
        """A request the model can't run as it is: raised as the prompt is rendered or
        tokenized, the same way on every rank"""
        logger.info(f"Refusing request {task.command_id}: {refusal}")
        self.emit(task.command_id, ErrorChunk(model=self.model_id, error=refusal.error))
        self.emit(task.command_id, None)

    def _on_prefill_progress(
        self, task: TextGeneration
    ) -> Callable[[int, int, int], None]:
        def on_prefill_progress(processed: int, total: int, cached: int) -> None:
            self.emit(
                task.command_id,
                PrefillProgressChunk(
                    model=self.model_id,
                    processed_tokens=processed,
                    total_tokens=total,
                    cached_tokens=cached,
                ),
            )

        return on_prefill_progress

    def _drop_cancelled_from_queue(self) -> None:
        """A cancelled request that hasn't started never starts"""
        dropped = [task for task in self._queue if task.command_id in self._cancelled]
        if dropped:
            self._queue = deque(
                task for task in self._queue if task.command_id not in self._cancelled
            )
        for task in dropped:
            self.emit(task.command_id, None)

    @property
    def idle(self) -> bool:
        """Whether there is nothing to do until a request arrives"""
        return not self._queue and not self._active_tasks and not self._gen.has_work

    def step(self) -> None:
        """Do one step of work (starting the requests there is room for, then a token for each
        running one), emitting what comes of it. Syncs at least once when idle."""
        if not self._queue:
            self.sync()
        self._apply_cancellations()

        # Submit any queued tasks to the engine
        while self._queue and len(self._active_tasks) < self.max_concurrent:
            task = self._queue.popleft()
            try:
                prompt = _render_prompt(self.tokenizer, task.task_params, self.served)
                uid = self._start_task(task, prompt)
            except PrefillCancelled:
                self.emit(task.command_id, None)
                self._cancelled.discard(task.command_id)
                continue
            except RequestRefusedError as refusal:
                self._refuse(task, refusal)
                continue
            queue = GeneratorQueue[GenerationResponse]()
            self._active_tasks[uid] = (task, queue, self._parsed(task, prompt, queue))

        if self._gen.has_work:
            for uid, response in self._gen.step():
                task, queue, output_generator = self._active_tasks[uid]
                queue.push(response)
                # If a generator fails to parse for some reason and returns early, we should not crash
                while (parsed := next(output_generator, None)) is not None:
                    self.emit(task.command_id, parsed)

                if response.finish_reason is not None:
                    self.emit(task.command_id, None)
                    del self._active_tasks[uid]

        self._apply_cancellations()

    def _apply_cancellations(self) -> None:
        """End the cancelled requests: those generating, and those still waiting. The
        cancellations came by sync, so every rank ends the same ones here."""
        if not self._cancelled:
            return
        self._drop_cancelled_from_queue()
        uids = [
            uid
            for uid, (task, _, _) in self._active_tasks.items()
            if task.command_id in self._cancelled
        ]
        for uid in uids:
            task, _, _ = self._active_tasks.pop(uid)
            self.emit(task.command_id, None)
        if uids:
            self._gen.cancel(uids)
        # What is left names requests that are already over
        self._cancelled.clear()

    def _start_task(self, task: TextGeneration, prompt: str | list[int]) -> int:
        def sync_and_check_cancelled() -> None:
            self.sync()
            if task.command_id in self._cancelled:
                raise PrefillCancelled

        tokens_since_sync = self.check_for_cancel_every

        def on_generation_token() -> None:
            nonlocal tokens_since_sync
            tokens_since_sync += 1
            if tokens_since_sync >= self.check_for_cancel_every:
                tokens_since_sync = 0
                # A cancellation it brings is applied at the end of the step
                self.sync()

        return self._gen.submit(
            task_params=task.task_params,
            prompt=prompt,
            on_prefill_progress=self._on_prefill_progress(task),
            distributed_prompt_progress_callback=sync_and_check_cancelled,
            on_generation_token=on_generation_token,
        )

    def close(self) -> None:
        self._gen.close()
        # What holds the model's memory once the engine is done
        del self.model, self.tokenizer, self.group
