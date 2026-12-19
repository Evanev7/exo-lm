import asyncio
from collections.abc import AsyncGenerator


async def with_sse_keepalive(
    generator: AsyncGenerator[str],
    keepalive_message: str = ": keep-alive\n\n",
    interval: float = 10.0,
) -> AsyncGenerator[str]:
    """`generator`'s items, with an SSE comment whenever it has been quiet for `interval`
    seconds (a long prefill, say), so that nothing between the client and here drops the
    connection. Closing it (the client left) closes `generator`."""
    yield keepalive_message
    pending: asyncio.Task[str] | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(anext(generator))
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                yield keepalive_message
                continue
            finished, pending = pending, None
            try:
                item = finished.result()
            except StopAsyncIteration:
                return
            yield item
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.wait({pending})
        await generator.aclose()
