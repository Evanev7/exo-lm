"""exo-lm as its users meet it: the real command, in a process of its own, over its socket.

A test that says what the API does goes through this: nothing of the server is constructed
by hand or stood in for. It needs a model that is already on the machine (the server does not
download), so these tests are marked `server` and are not part of `just check`.
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

import httpx

# A model small enough to load in seconds and still answer: 336 MB
DEFAULT_MODEL = "mlx-community/Qwen3-0.6B-4bit"


def models_under_test() -> list[str]:
    """The models the server tests load, each in turn: EXO_LM_TEST_MODELS (ids in the Hugging
    Face cache or directories, separated by commas), or the default alone."""
    named = os.environ.get("EXO_LM_TEST_MODELS", DEFAULT_MODEL)
    return [model.strip() for model in named.split(",") if model.strip()]


class ServerStartError(Exception):
    pass


def _free_port() -> int:
    """A TCP port nothing is listening on now. Nothing holds it until the rank binds it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


class ExoServer:
    """`exo-lm MODEL --uds ... FLAGS`, ready for requests inside the `with`, gone after it.

    `client` speaks to it; `log()` is what it has printed. The environment is this process's
    with `env` over it.

    With `ranks` of two or more it is that many processes on this machine, the model split
    across them as `sharding` says and joined over MLX's TCP ring on localhost: the same
    command on each with its own --rank, as on several machines. Rank 0 serves the API."""

    def __init__(
        self,
        model: str,
        *flags: str,
        env: dict[str, str] | None = None,
        ranks: int = 1,
        sharding: Literal["tensor", "pipeline"] = "tensor",
        startup_timeout: float = 300,
    ) -> None:
        self.model = model
        self._env = {**os.environ, **(env or {})}
        self._startup_timeout = startup_timeout
        # Not pytest's tmp_path: a unix socket's path has ~100 bytes, and macOS's is long
        self._directory = Path(tempfile.mkdtemp(prefix="exo-lm-", dir="/tmp"))
        self.socket = self._directory / "api.sock"
        group: list[str] = []
        if ranks > 1:
            hosts = ",".join(f"127.0.0.1:{_free_port()}" for _ in range(ranks))
            group = ["--sharding", sharding, "--ring-hosts", hosts]
        # Each rank's own flags, after the ones they share
        self._commands = [
            [model, *flags, *group, "--rank", str(rank)] for rank in range(ranks)
        ]
        self._commands[0] += ["--uds", str(self.socket)]
        self._processes: list[subprocess.Popen[bytes]] = []
        self.client = httpx.Client(
            transport=httpx.HTTPTransport(uds=str(self.socket)),
            base_url="http://exo-lm",
            # A slow machine's first tokens, not a hung server: the test's own asserts say which
            timeout=120,
        )

    def _log_path(self, rank: int) -> Path:
        return self._directory / f"rank{rank}.log"

    def log(self) -> str:
        """What every rank has printed, rank 0 first."""
        return "\n".join(
            f"--- rank {rank} ---\n{self._log_path(rank).read_text(errors='replace')}"
            for rank in range(len(self._processes))
        )

    def __enter__(self) -> Self:
        try:
            for rank, command in enumerate(self._commands):
                with self._log_path(rank).open("wb") as log:
                    self._processes.append(
                        subprocess.Popen(  # noqa: S603
                            [sys.executable, "-m", "exo.cli", *command],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=self._env,
                        )
                    )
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
        """Until /health answers 200: the API listens only once the model is loaded, on
        every rank."""
        deadline = time.monotonic() + self._startup_timeout
        while True:
            for rank, process in enumerate(self._processes):
                status = process.poll()
                if status is not None:
                    raise ServerStartError(
                        f"rank {rank} of exo-lm exited with status {status} before it "
                        f"was ready:\n{self.log()}"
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
        for process in self._processes:
            if process.poll() is None:
                process.terminate()
        for process in self._processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        shutil.rmtree(self._directory, ignore_errors=True)
