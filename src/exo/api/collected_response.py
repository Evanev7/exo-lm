from collections.abc import AsyncIterable
from http import HTTPStatus

from starlette.responses import StreamingResponse
from starlette.types import Send

from exo.api.types import ErrorInfo, ErrorResponse
from exo.request_errors import RefusedRequest, RequestError, code, message


def request_error(error: RequestError) -> ErrorInfo | None:
    """The error to answer with, the way OpenAI reports it, if a generation failed because of
    the request itself (one the client has to fix); None for any other failure."""
    if isinstance(error, RefusedRequest):
        return ErrorInfo(
            message=message(error),
            type="invalid_request_error",
            param="messages",
            code=code(error),
        )
    return None


class GenerationFailedError(Exception):
    """A generation that ended with an error"""

    def __init__(self, error: RequestError):
        super().__init__(message(error))
        self.error = error


class CollectedResponse(StreamingResponse):
    """A non-streaming response that sends nothing until its body is complete.

    The body comes from a collector that gathers a whole generation, raising
    GenerationFailedError if it fails. A StreamingResponse would already have sent "200 OK" by then, so the client got an
    empty 200; this sends a 500 with the error instead. Like a StreamingResponse, it stops
    collecting, which cancels the generation, if the client disconnects first.
    """

    async def stream_response(self, send: Send) -> None:
        try:
            body = "".join([chunk async for chunk in self._collect()])
        except GenerationFailedError as failure:
            info = request_error(failure.error)
            status = (
                HTTPStatus.BAD_REQUEST
                if info is not None
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            self.status_code = status
            body = ErrorResponse(
                error=info
                or ErrorInfo(
                    message=str(failure), type=status.phrase, code=code(failure.error)
                )
            ).model_dump_json()
        await self._send(send, body)

    async def _send(self, send: Send, body: str) -> None:
        content = body.encode(self.charset)
        await send(
            {
                "type": "http.response.start",
                "status": self.status_code,
                "headers": [
                    *self.raw_headers,
                    (b"content-length", str(len(content)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": content})

    async def _collect(self) -> AsyncIterable[str]:
        async for chunk in self.body_iterator:
            yield chunk if isinstance(chunk, str) else bytes(chunk).decode(self.charset)
