"""`exo-lm MODEL`: load one model and serve its tokens over HTTP, like `vllm serve`.

One machine:

    exo-lm mlx-community/Qwen3-0.6B-4bit --uds /tmp/qwen.sock

Several machines, each running the same command with its own --rank. Rank 0 serves the API;
the others only join the group. Tensor parallel over RDMA (JACCL, between Macs on Thunderbolt):

    exo-lm MODEL --rank 0 --uds /tmp/model.sock \\
        --jaccl-devices '[[null,"rdma_en3"],["rdma_en3",null]]' --jaccl-coordinator 0.0.0.0:52600
    exo-lm MODEL --rank 1 \\
        --jaccl-devices '[[null,"rdma_en3"],["rdma_en3",null]]' --jaccl-coordinator 10.0.0.1:52600

Pipeline parallel over TCP (MLX's ring), each rank naming every rank's address as it sees it:

    exo-lm MODEL --rank 0 --sharding pipeline --ring-hosts 0.0.0.0:52700,10.0.0.2:52700
    exo-lm MODEL --rank 1 --sharding pipeline --ring-hosts 10.0.0.1:52700,0.0.0.0:52700

MODEL is a directory, or a Hugging Face id already in the Hugging Face cache. Nothing is
downloaded, and nothing restarts: when the model fails the process exits with status 1.
"""

import argparse
import asyncio
import faulthandler
import json
import os
import resource
import signal
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast

from loguru import logger

from exo.shared.logging import InterceptLogger, logger_setup
from exo.shared.types.group import GroupConfig, JacclGroup, RingGroup
from exo.shared.types.model import (
    ModelCard,
    ModelConfigError,
    SamplingDefaults,
    detect_vision,
    layer_count,
    read_config,
    resolve_model,
    weights_size,
)
from exo.shared.types.shards import (
    PipelineShardMetadata,
    ShardMetadata,
    TensorShardMetadata,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

    from exo.api.streams import Streams

# How long requests in flight get to be told of the model's failure before the process exits
_FAILURE_FLUSH_SECONDS = 1.0


class Args(argparse.Namespace):
    model: str
    revision: str | None
    served_model_name: list[str] | None
    host: str
    port: int
    uds: Path | None
    rank: int
    sharding: Literal["tensor", "pipeline"]
    layers: str | None
    ring_hosts: str | None
    jaccl_devices: str | None
    jaccl_coordinator: str | None
    fast_synch: bool | None
    n_layers: int | None
    context_length: int
    trust_remote_code: bool
    vision_weights: str | None
    vision_processor: str | None
    vision_model_type: str | None
    image_token_id: int | None
    temperature: float | None
    top_p: float | None
    top_k: int | None
    min_p: float | None
    repetition_penalty: float | None
    presence_penalty: float | None
    frequency_penalty: float | None
    max_concurrent: int
    batch: bool
    idle_sync_ms: float
    stall_timeout: float
    verbose: int
    quiet: bool


def parse_args(argv: list[str]) -> Args:
    parser = argparse.ArgumentParser(
        prog="exo-lm",
        description="Load one model and serve its tokens over HTTP: the OpenAI Chat Completions and Responses, Claude Messages and Ollama APIs.",
    )
    parser.add_argument(
        "model",
        help="the model: a directory, or a Hugging Face id that is already in the Hugging Face cache",
    )
    parser.add_argument(
        "--revision", help="revision of the model in the Hugging Face cache"
    )
    parser.add_argument(
        "--served-model-name",
        nargs="+",
        metavar="NAME",
        help="the name(s) requests give for the model (default: its id)",
    )

    listen = parser.add_argument_group("where the API listens (rank 0)")
    listen.add_argument("--host", default="127.0.0.1")
    listen.add_argument("--port", type=int, default=8000)
    listen.add_argument(
        "--uds",
        type=Path,
        metavar="PATH",
        help="listen on a unix domain socket at PATH instead of TCP",
    )

    parallel = parser.add_argument_group(
        "several machines",
        "Run the same command on each machine, with its own --rank and with one of --jaccl-devices or --ring-hosts. Only rank 0 serves the API.",
    )
    parallel.add_argument("--rank", type=int, default=0)
    parallel.add_argument(
        "--sharding",
        choices=["tensor", "pipeline"],
        default="tensor",
        help="tensor: every rank runs a share of every layer; pipeline: each rank runs a run of whole layers (default: tensor)",
    )
    parallel.add_argument(
        "--layers",
        metavar="START:END",
        help="pipeline sharding: the layers this rank runs, END exclusive (default: an equal share, in rank order)",
    )
    parallel.add_argument(
        "--jaccl-devices",
        metavar="JSON",
        help='RDMA over Thunderbolt: a matrix whose element [i][j] is the interface on rank i that reaches rank j, null on the diagonal, e.g. \'[[null,"rdma_en3"],["rdma_en3",null]]\'. The same on every rank.',
    )
    parallel.add_argument(
        "--jaccl-coordinator",
        metavar="IP:PORT",
        help="where the ranks meet to set RDMA up: rank 0 listens on it, the others connect to it",
    )
    parallel.add_argument(
        "--ring-hosts",
        metavar="IP:PORT,...",
        help="TCP: every rank's address in rank order, as this rank reaches it (its own entry is what it listens on)",
    )
    parallel.add_argument(
        "--fast-synch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="MLX_METAL_FAST_SYNCH (default: on with --jaccl-devices, unless the model's family turns it off)",
    )

    model = parser.add_argument_group(
        "the model", "What its directory doesn't say, or says wrongly"
    )
    model.add_argument("--n-layers", type=int, help="default: from config.json")
    model.add_argument(
        "--context-length",
        type=int,
        default=0,
        help="the longest context to accept, if longer than config.json says",
    )
    model.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the tokenizer run code from the model's directory (default: yes)",
    )
    model.add_argument(
        "--vision-weights",
        metavar="MODEL",
        help="the vision tower's weights, for a model that doesn't hold them (a directory or cached Hugging Face id)",
    )
    model.add_argument(
        "--vision-processor",
        metavar="MODEL",
        help="the image processor, when it isn't with the vision weights",
    )
    model.add_argument("--vision-model-type", help="e.g. kimi_vl")
    model.add_argument("--image-token-id", type=int)

    sampling = parser.add_argument_group(
        "sampling", "What a request that doesn't set a parameter gets"
    )
    sampling.add_argument("--temperature", type=float)
    sampling.add_argument("--top-p", type=float)
    sampling.add_argument("--top-k", type=int)
    sampling.add_argument("--min-p", type=float)
    sampling.add_argument("--repetition-penalty", type=float)
    sampling.add_argument("--presence-penalty", type=float)
    sampling.add_argument("--frequency-penalty", type=float)

    engine = parser.add_argument_group("the engine")
    engine.add_argument(
        "--max-concurrent",
        type=int,
        default=8,
        help="the most requests generating at once; the rest wait (default: 8)",
    )
    engine.add_argument(
        "--batch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="generate for concurrent requests in one batch (default: yes, for the models that can)",
    )
    engine.add_argument(
        "--idle-sync-ms",
        type=float,
        default=5.0,
        metavar="MS",
        help="several ranks: how long an idle model's ranks pause between checks for a request. Longer costs less CPU while idle and adds up to this much to a request's time to first token (default: 5)",
    )
    engine.add_argument(
        "--stall-timeout",
        type=float,
        default=90.0,
        metavar="SECONDS",
        help="exit when the model makes no progress for this long (another rank is gone, or the GPU is stuck) (default: 90)",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("-q", "--quiet", action="store_true")
    return parser.parse_args(argv, namespace=Args())


class UsageError(Exception):
    """The command line doesn't describe something that can be served"""


def build_group_config(args: Args) -> GroupConfig | None:
    if args.jaccl_devices is not None and args.ring_hosts is not None:
        raise UsageError("Give one of --jaccl-devices and --ring-hosts, not both")
    if args.jaccl_devices is not None:
        try:
            devices = cast(object, json.loads(args.jaccl_devices))
        except json.JSONDecodeError as error:
            raise UsageError(f"--jaccl-devices is not JSON: {error}") from error
        if not isinstance(devices, list) or not all(
            isinstance(row, list)
            and len(cast(list[object], row)) == len(cast(list[object], devices))
            and all(
                isinstance(device, str) if i != j else device is None
                for j, device in enumerate(cast(list[object], row))
            )
            for i, row in enumerate(cast(list[object], devices))
        ):
            raise UsageError(
                "--jaccl-devices must be a square matrix of interface names, null on the diagonal"
            )
        if args.jaccl_coordinator is None:
            raise UsageError("--jaccl-devices needs --jaccl-coordinator")
        return JacclGroup(
            devices=cast(list[list[str | None]], devices),
            coordinator=args.jaccl_coordinator,
        )
    if args.ring_hosts is not None:
        hosts = [host.strip() for host in args.ring_hosts.split(",") if host.strip()]
        if len(hosts) < 2:
            raise UsageError("--ring-hosts needs every rank's address, two or more")
        return RingGroup(hosts=hosts)
    return None


def build_card(args: Args) -> tuple[ModelCard, dict[str, object]]:
    model_id, model_path = resolve_model(args.model, args.revision)
    config = read_config(model_path)
    vision = detect_vision(
        config,
        model_path,
        weights_path=resolve_model(args.vision_weights)[1]
        if args.vision_weights is not None
        else None,
        processor_path=resolve_model(args.vision_processor)[1]
        if args.vision_processor is not None
        else None,
        model_type=args.vision_model_type,
        image_token_id=args.image_token_id,
    )
    card = ModelCard(
        model_id=model_id,
        model_path=model_path,
        n_layers=args.n_layers if args.n_layers is not None else layer_count(config),
        storage_size=weights_size(model_path),
        context_length=args.context_length,
        trust_remote_code=args.trust_remote_code,
        vision=vision,
        sampling_defaults=SamplingDefaults(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
        ),
    )
    return card, config


def build_shard(args: Args, card: ModelCard, world_size: int) -> ShardMetadata:
    if not 0 <= args.rank < world_size:
        raise UsageError(f"--rank {args.rank} is not one of the {world_size} ranks")
    n_layers = card.n_layers
    if world_size == 1 or args.sharding == "tensor":
        if args.layers is not None:
            raise UsageError("--layers is for pipeline sharding across several ranks")
        shard_type = PipelineShardMetadata if world_size == 1 else TensorShardMetadata
        return shard_type(
            model_card=card,
            device_rank=args.rank,
            world_size=world_size,
            start_layer=0,
            end_layer=n_layers,
            n_layers=n_layers,
        )
    if args.layers is not None:
        try:
            start, end = (int(part) for part in args.layers.split(":"))
        except ValueError as error:
            raise UsageError("--layers must be START:END") from error
        if not 0 <= start < end <= n_layers:
            raise UsageError(
                f"--layers {args.layers} is not a run of the model's {n_layers} layers"
            )
    else:
        start = args.rank * n_layers // world_size
        end = (args.rank + 1) * n_layers // world_size
    return PipelineShardMetadata(
        model_card=card,
        device_rank=args.rank,
        world_size=world_size,
        start_layer=start,
        end_layer=end,
        n_layers=n_layers,
    )


def serve_api(app: "FastAPI", args: Args, streams: "Streams") -> None:
    """Serve the API from a thread of its own, for as long as the process lives. Returns
    once it is listening."""
    from hypercorn.asyncio import serve  # pyright: ignore[reportUnknownVariableType]
    from hypercorn.config import Config

    config = Config()
    bind = f"unix:{args.uds}" if args.uds is not None else f"{args.host}:{args.port}"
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
        await serve(app, config, shutdown_trigger=never)  # pyright: ignore[reportArgumentType]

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


def run(args: Args) -> NoReturn:
    card, config = build_card(args)
    group_config = build_group_config(args)
    world_size = 1 if group_config is None else group_config.world_size
    shard = build_shard(args, card, world_size)
    served_names = args.served_model_name or [str(card.model_id)]

    # Ctrl-C ends the process even while the model's thread is inside MLX
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(max(soft, 2048), hard), hard))

    # MLX reads this when it starts, so it is set before anything imports MLX
    from exo.engine.models.spec_registry import fast_synch_allowed

    fast_synch = (
        args.fast_synch
        if args.fast_synch is not None
        else isinstance(group_config, JacclGroup)
        and fast_synch_allowed(cast(str | None, config.get("model_type")))
    )
    os.environ["MLX_METAL_FAST_SYNCH"] = "1" if fast_synch else "0"

    from exo.api.app import create_app
    from exo.api.streams import Streams
    from exo.engine.failures import describe_failure
    from exo.engine.group import connect
    from exo.engine.mailbox import Mailbox
    from exo.engine.runner import Watchdog, load_engine, prepare_mlx, run_engine
    from exo.shared.request_errors import DEVICE_DISCONNECTED, MODEL_STALLED
    from exo.shared.types.chunks import Chunk
    from exo.shared.types.common import CommandId

    logger.info(
        f"{card.model_id} from {card.model_path}: rank {args.rank} of {world_size}, "
        f"layers {shard.start_layer}:{shard.end_layer} of {card.n_layers}"
        + (f", {args.sharding} sharding" if world_size > 1 else "")
        + f", fast synch {'on' if fast_synch else 'off'}"
    )
    prepare_mlx()
    try:
        group = connect(args.rank, group_config) if group_config is not None else None
    except RuntimeError as error:
        logger.error(f"Couldn't join the other ranks: {error}")
        _exit(1)
    mailbox = Mailbox(group)
    # Only rank 0 has requests to answer; the other ranks' chunks go nowhere
    streams = Streams(mailbox) if args.rank == 0 else None

    watchdog: Watchdog | None = None

    def emit(command_id: CommandId, chunk: Chunk) -> None:
        # A request's prefill progress: the model is alive, on every rank
        if watchdog is not None:
            watchdog.progress()
        if streams is not None:
            streams.deliver(command_id, chunk)

    def deliver(command_id: CommandId, chunk: Chunk | None) -> None:
        if streams is not None:
            streams.deliver(command_id, chunk)

    def fail(message: str) -> NoReturn:
        """Tell the requests in flight why they are ending, and end the process"""
        if streams is not None:
            streams.fail(message)
            time.sleep(_FAILURE_FLUSH_SECONDS)
        _exit(1)

    def on_stall() -> None:
        logger.error(
            f"The model made no progress for {args.stall_timeout:.0f}s "
            + ("(is another rank gone?)" if group is not None else "")
        )
        # Where the model's thread is stuck
        faulthandler.dump_traceback(all_threads=True)
        fail(DEVICE_DISCONNECTED if group is not None else MODEL_STALLED)

    try:
        engine = load_engine(
            shard,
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
                card,
                served_names,
                context_length=engine.context_length,
                vision=engine.vision_processor is not None,
            )
            serve_api(app, args, streams)
        watchdog = Watchdog(args.stall_timeout, on_stall)
        run_engine(
            engine,
            mailbox,
            deliver,
            watchdog,
            idle_sync_seconds=args.idle_sync_ms / 1000,
        )
    except Exception as error:  # noqa: BLE001
        logger.opt(exception=error).error("The model failed")
        fail(describe_failure(error))


def main() -> NoReturn:
    args = parse_args(sys.argv[1:])
    logger_setup(
        -1 if args.quiet else args.verbose,
        prefix=f"rank {args.rank} | "
        if args.rank or args.jaccl_devices or args.ring_hosts
        else "",
    )
    try:
        run(args)
    except (UsageError, ModelConfigError) as error:
        logger.error(str(error))
        sys.exit(2)


if __name__ == "__main__":
    main()
