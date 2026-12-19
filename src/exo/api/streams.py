"""The API's requests in flight: each one's chunks, from the model's thread to the event loop.

The model runs on its own thread (exo.engine.runner). A request is left in its Mailbox, and
its chunks come back through `deliver`, which hands each to the event loop.
"""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

from exo.engine.mailbox import Mailbox
from exo.shared.request_errors import INTERRUPTED
from exo.shared.types.chunks import (
    Chunk,
    ErrorChunk,
    PrefillProgressChunk,
)
from exo.shared.types.common import CommandId, ModelId
from exo.shared.types.tasks import TextGeneration
from exo.shared.types.text_generation import TextGenerationTaskParams


@dataclass(eq=False)
class TokenStream:
    command_id: CommandId
    model: ModelId
    # The request's chunks, then None once the model is done with it
    queue: asyncio.Queue[Chunk | None] = field(default_factory=asyncio.Queue)
    cancelled: bool = False
    # A chunk that ends the reply was delivered: nothing is left to cancel
    finished: bool = False


class Streams:
    def __init__(self, mailbox: Mailbox):
        self._mailbox = mailbox
        self._streams: dict[CommandId, TokenStream] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._failure: str | None = None

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Name the event loop the requests are served on, before any is"""
        self._loop = loop

    # --- on the event loop -------------------------------------------------------------------

    @property
    def failure(self) -> str | None:
        """Why the model can take no more requests, once it has failed"""
        return self._failure

    def start(self, task_params: TextGenerationTaskParams) -> TokenStream:
        stream = TokenStream(command_id=CommandId(), model=task_params.model)
        self._streams[stream.command_id] = stream
        self._mailbox.submit(
            TextGeneration(command_id=stream.command_id, task_params=task_params)
        )
        return stream

    def cancel(self, command_id: CommandId) -> bool:
        """Cancel a request. False if it isn't running."""
        stream = self._streams.get(command_id)
        if stream is None or stream.finished:
            return False
        if not stream.cancelled:
            stream.cancelled = True
            self._mailbox.cancel(command_id)
        return True

    async def chunks(self, stream: TokenStream) -> AsyncGenerator[Chunk]:
        """A request's chunks until its reply ends. Closing it early (the client left)
        cancels the request."""
        try:
            while True:
                chunk = await stream.queue.get()
                if chunk is None:
                    # The model is done with the request, without a chunk that ends the reply
                    if not stream.cancelled:
                        yield ErrorChunk(model=stream.model, error_message=INTERRUPTED)
                    return
                yield chunk
                if (
                    not isinstance(chunk, PrefillProgressChunk)
                    and chunk.finish_reason is not None
                ):
                    return
        finally:
            self.cancel(stream.command_id)

    def _deliver(self, command_id: CommandId, chunk: Chunk | None) -> None:
        stream = self._streams.get(command_id)
        if stream is None:
            return
        if chunk is None:
            del self._streams[command_id]
        elif (
            not isinstance(chunk, PrefillProgressChunk)
            and chunk.finish_reason is not None
        ):
            stream.finished = True
        stream.queue.put_nowait(chunk)

    def _fail(self, message: str) -> None:
        self._failure = message
        for stream in self._streams.values():
            if not stream.finished:
                stream.finished = True
                stream.queue.put_nowait(
                    ErrorChunk(model=stream.model, error_message=message)
                )
        self._streams.clear()

    # --- on the model's thread ---------------------------------------------------------------

    def deliver(self, command_id: CommandId, chunk: Chunk | None) -> None:
        """A chunk of a request's reply; None once the model is done with the request."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._deliver, command_id, chunk)

    def fail(self, message: str) -> None:
        """The model failed: end every request in flight with this error, and refuse new ones."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._fail, message)
