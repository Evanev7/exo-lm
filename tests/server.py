"""exo-lm as its users meet it: the real command, in a process of its own, over its socket.

A test that says what the API does goes through this: nothing of the server is constructed
by hand or stood in for. It needs a model that is already on the machine (the server does not
download), so these tests are marked `server` and are not part of `just check`.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx

# A model small enough to load in seconds and still answer: 336 MB
DEFAULT_MODEL = "mlx-community/Qwen3-0.6B-4bit"


def model_under_test() -> str:
    """The model the server tests load: EXO_LM_TEST_MODEL (an id in the Hugging Face cache, or
    a directory), or the default."""
    return os.environ.get("EXO_LM_TEST_MODEL", DEFAULT_MODEL)


class ServerStartError(Exception):
    pass


class ExoServer:
    """`exo-lm MODEL --uds ... FLAGS`, ready for requests inside the `with`, gone after it.

    `client` speaks to it; `log()` is what it has printed. The environment is this process's
    with `env` over it."""

    def __init__(
        self,
        model: str,
        *flags: str,
        env: dict[str, str] | None = None,
        startup_timeout: float = 300,
    ) -> None:
        self.model = model
        self._flags = flags
        self._env = {**os.environ, **(env or {})}
        self._startup_timeout = startup_timeout
        # Not pytest's tmp_path: a unix socket's path has ~100 bytes, and macOS's is long
        self._directory = Path(tempfile.mkdtemp(prefix="exo-lm-", dir="/tmp"))
        self.socket = self._directory / "api.sock"
        self._log_path = self._directory / "server.log"
        self._process: subprocess.Popen[bytes] | None = None
        self.client = httpx.Client(
            transport=httpx.HTTPTransport(uds=str(self.socket)),
            base_url="http://exo-lm",
            # A slow machine's first tokens, not a hung server: the test's own asserts say which
            timeout=120,
        )

    def log(self) -> str:
        return self._log_path.read_text(errors="replace")

    def __enter__(self) -> Self:
        with self._log_path.open("wb") as log:
            self._process = subprocess.Popen(  # noqa: S603
                [sys.executable, "-m", "exo.cli", self.model, "--uds", str(self.socket), *self._flags],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=self._env,
            )  # fmt: skip
        try:
            self._wait_until_ready()
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop()

    def _wait_until_ready(self) -> None:
        """Until /health answers 200: the API listens only once the model is loaded."""
        assert self._process is not None
        deadline = time.monotonic() + self._startup_timeout
        while True:
            status = self._process.poll()
            if status is not None:
                raise ServerStartError(
                    f"exo-lm exited with status {status} before it was ready:\n{self.log()}"
                )
            try:
                if self.client.get("/health", timeout=5).status_code == httpx.codes.OK:
                    return
            except httpx.TransportError:
                pass  # no socket yet, or nothing accepting on it
            if time.monotonic() > deadline:
                raise ServerStartError(
                    f"exo-lm was not ready after {self._startup_timeout:.0f}s:\n{self.log()}"
                )
            time.sleep(0.2)

    def _stop(self) -> None:
        self.client.close()
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        shutil.rmtree(self._directory, ignore_errors=True)
