"""Serving a model: the model on the main thread, the API on a second one, until the process
ends (exo.engine.runner, exo.api.app).
"""

import asyncio
import faulthandler
import os
import resource
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, NoReturn, cast

from loguru import logger

from exo.log import InterceptLogger
from exo.types.group import GroupConfig, JacclGroup
from exo.types.model import ModelSpec

if TYPE_CHECKING:
    import mlx.core as mx
    from fastapi import FastAPI

    from exo.api.streams import Streams
    from exo.cli import Args

# How long requests in flight get to be told of the model's failure before the process exits
_FAILURE_FLUSH_SECONDS = 1.0


def serve_api(app: "FastAPI", args: "Args", streams: "Streams") -> None:
    """Serve the API from a thread of its own, for as long as the process lives. Returns
    once it is listening."""
    from hypercorn.asyncio import serve  # pyright: ignore[reportUnknownVariableType]
    from hypercorn.config import Config

    config = Config()
    bind = (
        f"unix:{args.uds}"
        if args.uds is not None
        else f"{args.host}:{args.port or 8000}"
    )
    config.bind = [bind]
    config.accesslog = None
    config.errorlog = "-"
    config.logger_class = InterceptLogger
    listening = threading.Event()

    async def run() -> None:
        streams.bind(asyncio.get_running_loop())

        async def never() -> None:
            listening.set()
            await asyncio.Event().wait()

        # With a shutdown trigger hypercorn installs no signal handlers (it can't, off the
        # main thread): a signal ends the process
        # hypercorn types an ASGI app more narrowly than FastAPI declares itself
        await serve(app, config, shutdown_trigger=never)  # type: ignore[arg-type]

    def thread() -> None:
        try:
            asyncio.run(run())
        except BaseException as error:  # noqa: BLE001
            logger.opt(exception=error).error(f"The API server at {bind} stopped")
        _exit(1)

    threading.Thread(target=thread, name="api", daemon=True).start()
    listening.wait()
    logger.info(f"Serving at {bind}")


def _exit(status: int) -> NoReturn:
    """End the process now. Not sys.exit: a thread of MLX's or the API's that doesn't end
    would keep the process, and the model's memory, alive."""
    sys.stderr.flush()
    os._exit(status)


def run(
    args: "Args",
    spec: ModelSpec,
    group_config: GroupConfig | None,
    model_config: dict[str, object],
) -> NoReturn:
    """Load the model `spec` describes and serve it until the process ends."""
    world_size = spec.world_size
    # The model as the command line named it, which is what whoever started this will ask for,
    # and its id where that differs (a directory's)
    served_names = args.served_model_name or list(
        dict.fromkeys([args.model, str(spec.model_id)])
    )

    # Ctrl-C ends the process even while the model's thread is inside MLX
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(max(soft, 2048), hard), hard))

    # MLX reads this when a stream first waits on the GPU, which is after the model is loaded
    from exo.engine.models.registry import fast_synch_allowed

    fast_synch = (
        args.fast_synch
        if args.fast_synch is not None
        else isinstance(group_config, JacclGroup)
        and fast_synch_allowed(cast(str | None, model_config.get("model_type")))
    )
    os.environ["MLX_METAL_FAST_SYNCH"] = "1" if fast_synch else "0"

    from exo.api.app import create_app
    from exo.api.progress import serve_progress
    from exo.api.streams import Streams
    from exo.engine.failures import describe_failure
    from exo.engine.progress import READY, progress
    from exo.engine.ranks import Mailbox, connect
    from exo.engine.runner import Watchdog, load_engine, prepare_mlx, run_engine
    from exo.request_errors import DeviceLeft, ModelStalled, RequestError
    from exo.types.chunks import Chunk, PrefillProgressChunk
    from exo.types.common import CommandId

    logger.info(
        f"{spec.model_id} from {spec.model_path}: rank {args.rank} of {world_size}, "
        f"layers {spec.start_layer}:{spec.end_layer} of {spec.n_layers}"
        + (f", {args.sharding} sharding" if world_size > 1 else "")
        + f", fast synch {'on' if fast_synch else 'off'}"
    )
    group: mx.distributed.Group | None = None
    streams: Streams | None = None

    def emit(command_id: CommandId, chunk: Chunk | None) -> None:
        # Anything the model says of a request means it is alive, on every rank; only rank 0
        # has someone to tell
        if isinstance(chunk, PrefillProgressChunk):
            progress.prefill(
                command_id,
                total=chunk.cached_tokens + chunk.total_tokens,
                cache=chunk.cached_tokens,
                processed=chunk.cached_tokens + chunk.processed_tokens,
            )
        elif chunk is None:
            progress.finish(command_id)
        else:
            progress.tick()
        if streams is not None:
            streams.deliver(command_id, chunk)

    def fail(error: RequestError) -> NoReturn:
        """Tell the requests in flight why they are ending, and end the process"""
        if streams is not None:
            streams.fail(error)
            time.sleep(_FAILURE_FLUSH_SECONDS)
        _exit(1)

    def on_stall() -> None:
        logger.error(
            f"The model made no progress for {args.stall_timeout:.0f}s"
            + (" (is another rank missing?)" if world_size > 1 else "")
        )
        # Where the model's thread is stuck
        faulthandler.dump_traceback(all_threads=True)
        fail(DeviceLeft() if world_size > 1 else ModelStalled())

    # From here on, --stall-timeout without a sign of life ends the process: while joining the
    # other ranks, loading and warming up as much as while serving
    watchdog = Watchdog(args.stall_timeout, on_stall)
    progress.rank = args.rank
    progress.on_tick = watchdog.progress
    # Rank 0 has the API's address; another rank reports its start only if it is given one
    if args.rank == 0 or args.uds is not None or args.port is not None:
        serve_progress(progress, uds=args.uds, host=args.host, port=args.port or 8000)

    prepare_mlx()
    if group_config is not None:
        progress.stage("connect")
        logger.info(
            f"Joining the other ranks; giving up after {args.stall_timeout:.0f}s"
        )
        # MLX holds the GIL while it waits for the other ranks, so no Python thread (the
        # watchdog's) can run to give up on them: faulthandler's timer needs no GIL
        faulthandler.dump_traceback_later(args.stall_timeout, exit=True)
        try:
            with watchdog.resting():
                group = connect(args.rank, group_config)
        except RuntimeError as error:
            logger.error(f"Couldn't join the other ranks: {error}")
            _exit(1)
        finally:
            faulthandler.cancel_dump_traceback_later()
    mailbox = Mailbox(group)
    # Only rank 0 has requests to answer; the other ranks' chunks go nowhere
    streams = Streams(mailbox) if args.rank == 0 else None

    try:
        engine = load_engine(
            spec,
            group,
            mailbox,
            emit=emit,
            max_concurrent=args.max_concurrent,
            batch=args.batch,
        )
        logger.info("Model ready")
        if streams is not None:
            app = create_app(
                streams,
                spec,
                served_names,
                context_length=engine.context_length,
                # Not a flag: a command line is there for every user of the machine to read
                api_key=os.environ.get("EXO_LM_API_KEY") or None,
            )
            serve_api(app, args, streams)
        progress.stage(READY)
        run_engine(
            engine, mailbox, watchdog, idle_sync_seconds=args.idle_sync_ms / 1000
        )
    except Exception as error:  # noqa: BLE001
        logger.opt(exception=error).error("The model failed")
        fail(describe_failure(error))
