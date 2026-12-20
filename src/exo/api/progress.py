"""The start-up progress listener: where this rank is in its start, before the API exists.

The API's socket appears only once the model is ready. This one is up from the start of the
process, on `<uds>.metrics` or the port after the API's, with no authentication.
GET /events is Server-Sent Events (the state, then
each `stage`, `load` and request's `prefill` as it happens), GET /metrics Prometheus text,
any other path the state as JSON. A rank reports only itself.
"""

import http.server
import json
import socket
import socketserver
import threading
from pathlib import Path
from typing import Any

from loguru import logger

from exo.engine.progress import Progress

_KEEPALIVE_SECONDS = 5  # of quiet before a stream's comment line, which is also how a disconnect is found
_STALLED_SECONDS = (
    300  # one write to a stopped client may wait this long before the stream is dropped
)


def _prometheus(status: dict[str, Any]) -> str:
    lines: list[str] = []
    for rank, one in status["ranks"].items():
        lines += [
            f'exo_lm_start_stage_seconds{{rank="{rank}",stage="{stage}"}} {seconds}'
            for stage, seconds in one["seconds"].items()
        ]
        lines += [
            f'exo_lm_load_{name}{{rank="{rank}"}} {one[name]}'
            for name in ("bytes_read", "bytes_total")
        ]
        lines += [
            f'exo_lm_prompt_progress_{name}{{rank="{rank}",request="{request}"}} {row[name]}'
            for request, row in one["prompt_progress"].items()
            for name in ("total", "cache", "processed", "time_ms", "tokens_per_s")
        ]
    return "\n".join(lines) + "\n"


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    progress: Progress

    def server_bind(self) -> None:
        # HTTPServer's own reads a host and port, and can stall on a name lookup
        socketserver.TCPServer.server_bind(self)


class _UnixServer(_Server):
    address_family = socket.AF_UNIX


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        assert isinstance(self.server, _Server)
        progress = self.server.progress
        if self.path.startswith("/events"):
            self._stream(progress)
            return
        text = self.path.startswith("/metrics")
        status = progress.status()
        body = _prometheus(status) if text else json.dumps(status) + "\n"
        self.send_response(200)
        self.send_header(
            "Content-Type", "text/plain; version=0.0.4" if text else "application/json"
        )
        self.end_headers()
        self.wfile.write(body.encode())

    def _stream(self, progress: Progress) -> None:
        """This client's own thread: only it waits on this client, and a write that fails or
        stalls ends it."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        # For a browser's EventSource; nothing here is authenticated
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.connection.settimeout(_STALLED_SECONDS)
        wake = progress.subscribe()
        try:
            while True:
                wake.wait(_KEEPALIVE_SECONDS)
                wake.clear()
                self.wfile.write(progress.take(wake) or b": keepalive\n\n")
                self.wfile.flush()
        except OSError:
            pass  # the client left, or has been stopped for too long
        finally:
            progress.unsubscribe(wake)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


def serve_progress(
    progress: Progress, *, uds: Path | None, host: str, port: int
) -> None:
    """Start the listener's threads: beside the API's unix socket, or on the port after its
    own. Progress is a convenience: failing to listen is a warning, and the serve goes on."""
    path = f"{uds}.metrics" if uds is not None else None
    try:
        if path is not None:
            # Nothing unlinks a socket when its process ends
            Path(path).unlink(missing_ok=True)
        server = (
            # typeshed gives every TCPServer a (host, port) address; a unix one takes a path
            _UnixServer(path, _Handler)  # type: ignore[arg-type]
            if path is not None
            else _Server((host, port + 1), _Handler)
        )
    except OSError as error:
        logger.warning(f"No start-up progress listener: {error}")
        return
    server.progress = progress
    threading.Thread(target=server.serve_forever, name="progress", daemon=True).start()
    logger.info(f"Start-up progress at {path or f'{host}:{port + 1}'}")
