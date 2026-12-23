"""`exo-lm MODEL`: load one model and serve its tokens over HTTP, like `vllm serve`.

One machine:

    exo-lm mlx-community/Qwen3-0.6B-4bit --uds /tmp/qwen.sock

Several machines, each running the same command with its own --rank. Rank 0 serves the API;
the others only join the group. Tensor parallel over RDMA (JACCL, between Macs on Thunderbolt):

    exo-lm MODEL --rank 0 --uds /tmp/model.sock \\
        --jaccl-devices '[[null,"rdma_en3"],["rdma_en3",null]]' --jaccl-coordinator 0.0.0.0:52600
    exo-lm MODEL --rank 1 \\
        --jaccl-devices '[[null,"rdma_en3"],["rdma_en3",null]]' --jaccl-coordinator 10.0.0.1:52600

Two cables between a pair of Macs are a list in place of the name (["rdma_en2","rdma_en3"]).
--jaccl-ring runs the ranks as a ring, each talking only to rank - 1 and rank + 1, instead of
as a mesh.

Pipeline parallel over TCP (MLX's ring), each rank naming every rank's address as it sees it:

    exo-lm MODEL --rank 0 --sharding pipeline --ring-hosts 0.0.0.0:52700,10.0.0.2:52700
    exo-lm MODEL --rank 1 --sharding pipeline --ring-hosts 10.0.0.1:52700,0.0.0.0:52700

--ring-source-ip is the local address a rank connects to the next one from, when the machine
has several routes to it.

MODEL is a directory, or a Hugging Face id already in the Hugging Face cache. Nothing is
downloaded, and nothing restarts: when the model fails the process exits with status 1.
"""

import argparse
import ipaddress
import json
import sys
from pathlib import Path
from typing import Literal, NoReturn, cast

from loguru import logger

from exo.log import logger_setup
from exo.types.group import GroupConfig, JacclGroup, JacclLink, RingGroup
from exo.types.model import (
    ModelConfigError,
    ModelSpec,
    SamplingDefaults,
    layer_count,
    read_config,
    resolve_model,
    weights_size,
)


class Args(argparse.Namespace):
    model: str
    revision: str | None
    vision_weights: str | None
    served_model_name: list[str] | None
    host: str
    port: int | None
    uds: Path | None
    rank: int
    sharding: Literal["tensor", "pipeline"]
    layers: str | None
    ring_hosts: str | None
    ring_source_ip: str | None
    jaccl_devices: str | None
    jaccl_coordinator: str | None
    jaccl_ring: bool
    fast_synch: bool | None
    n_layers: int | None
    context_length: int
    trust_remote_code: bool
    temperature: float | None
    top_p: float | None
    top_k: int | None
    min_p: float | None
    repetition_penalty: float | None
    presence_penalty: float | None
    frequency_penalty: float | None
    drafter: str | None
    draft_tokens: int | None
    max_concurrent: int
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
        "--vision-weights",
        metavar="MODEL",
        help="where the model's vision tower is, for a checkpoint that came without it: a directory, or a Hugging Face id that is already in the Hugging Face cache, with the tower's weights, config.json and preprocessor_config.json (default: the model's own, and a model without one takes text alone). On several machines, every rank is given it",
    )
    parser.add_argument(
        "--served-model-name",
        nargs="+",
        metavar="NAME",
        help="the name(s) requests give for the model (default: MODEL as given here and, for a directory, its id: org/name in the Hugging Face cache, the directory's name otherwise)",
    )

    listen = parser.add_argument_group(
        "where it listens",
        "Rank 0 serves the API here once the model is ready. From the start of the process, a rank also reports its start-up progress beside it: on PATH.metrics, or on the port after --port. A rank other than 0 does so only if it is given --uds or --port.",
    )
    listen.add_argument("--host", default="127.0.0.1")
    listen.add_argument("--port", type=int, help="default: 8000")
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
        help='RDMA over Thunderbolt: a matrix whose element [i][j] is the interface on rank i that reaches rank j, null on the diagonal, e.g. \'[[null,"rdma_en3"],["rdma_en3",null]]\'. A list of interfaces where several cables join the two; null where none does, if the ranks form a ring. The same on every rank.',
    )
    parallel.add_argument(
        "--jaccl-coordinator",
        metavar="IP:PORT",
        help="where the ranks meet to set RDMA up: rank 0 listens on it, the others connect to it",
    )
    parallel.add_argument(
        "--jaccl-ring",
        action="store_true",
        help="run the ranks of --jaccl-devices as a ring (each talks to rank - 1 and rank + 1) even where they could be a mesh. The same on every rank.",
    )
    parallel.add_argument(
        "--ring-hosts",
        metavar="IP:PORT,...",
        help="TCP: every rank's address in rank order, as this rank reaches it (its own entry is what it listens on)",
    )
    parallel.add_argument(
        "--ring-source-ip",
        metavar="IP",
        help="the local address this rank connects to the next rank of --ring-hosts from (default: the OS chooses). This rank's own.",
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

    drafting = parser.add_argument_group(
        "drafting",
        "A drafter proposes a request's next tokens and the model checks several of them in one pass: the same tokens, sooner. For a request generating alone, on one rank",
    )
    drafting.add_argument(
        "--drafter",
        metavar="DRAFTER",
        help="a drafter made for the model (DFlash, DFlash 2): a directory, or a Hugging Face id that is already in the Hugging Face cache",
    )
    drafting.add_argument(
        "--draft-tokens",
        type=int,
        metavar="N",
        help="the most tokens drafted at a step (default: as many as the drafter was made for)",
    )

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
        help="exit when the model shows no sign of life for this long: while serving (another rank is gone, or the GPU is stuck), and from the start (the other ranks have this long to join; a layer loaded or a warm-up token counts) (default: 90)",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("-q", "--quiet", action="store_true")
    return parser.parse_args(argv, namespace=Args())


class UsageError(Exception):
    """The command line doesn't describe something that can be served"""


def _interfaces(link: object) -> list[str] | None:
    """The interfaces an element of --jaccl-devices names (none for null), or None if it
    isn't one"""
    if link is None:
        return []
    if isinstance(link, str):
        return [link] if link else None
    if not isinstance(link, list) or not link:
        return None
    names = cast(list[object], link)
    if not all(isinstance(name, str) and name for name in names):
        return None
    return cast(list[str], names)


def parse_jaccl_devices(text: str, ring: bool) -> list[list[JacclLink]]:
    """--jaccl-devices, if MLX will take it: it is checked here because MLX's own word for
    every fault in it is that the environment variables are missing."""
    try:
        devices = cast(object, json.loads(text))
    except json.JSONDecodeError as error:
        raise UsageError(f"--jaccl-devices is not JSON: {error}") from error
    malformed = UsageError(
        "--jaccl-devices must be a square matrix, a row for each of two or more ranks: null on the diagonal, and elsewhere an interface name, a list of them, or null"
    )
    if not isinstance(devices, list):
        raise malformed
    rows = cast(list[object], devices)
    size = len(rows)
    if size < 2:
        raise malformed
    # links[i][j]: the interfaces on rank i that reach rank j, one for each cable
    links: list[list[list[str]]] = []
    for rank, row in enumerate(rows):
        if not isinstance(row, list) or len(cast(list[object], row)) != size:
            raise malformed
        interfaces = [_interfaces(link) for link in cast(list[object], row)]
        if any(names is None for names in interfaces) or interfaces[rank]:
            raise malformed
        links.append([names or [] for names in interfaces])

    is_mesh = all(links[i][j] for i in range(size) for j in range(size) if i != j)
    # A ring of two has one neighbour, the same to the left and to the right
    cables_to_neighbours = {
        len(links[i][j]) for i in range(size) for j in ((i - 1) % size, (i + 1) % size)
    }
    is_ring = len(cables_to_neighbours) == 1 and 0 not in cables_to_neighbours
    if ring and not is_ring:
        raise UsageError(
            "--jaccl-ring needs every rank to reach rank - 1 and rank + 1, all over the same number of cables"
        )
    if not is_mesh and not is_ring:
        raise UsageError(
            "--jaccl-devices is neither a mesh (every rank reaches every other) nor a ring (every rank reaches rank - 1 and rank + 1, all over the same number of cables)"
        )
    return cast(list[list[JacclLink]], devices)


def build_group_config(args: Args) -> GroupConfig | None:
    if args.jaccl_devices is not None and args.ring_hosts is not None:
        raise UsageError("Give one of --jaccl-devices and --ring-hosts, not both")
    if args.jaccl_ring and args.jaccl_devices is None:
        raise UsageError("--jaccl-ring needs --jaccl-devices")
    if args.ring_source_ip is not None and args.ring_hosts is None:
        raise UsageError("--ring-source-ip needs --ring-hosts")
    if args.jaccl_devices is not None:
        devices = parse_jaccl_devices(args.jaccl_devices, args.jaccl_ring)
        if args.jaccl_coordinator is None:
            raise UsageError("--jaccl-devices needs --jaccl-coordinator")
        return JacclGroup(
            devices=devices,
            coordinator=args.jaccl_coordinator,
            ring=args.jaccl_ring,
        )
    if args.ring_hosts is not None:
        hosts = [host.strip() for host in args.ring_hosts.split(",") if host.strip()]
        if len(hosts) < 2:
            raise UsageError("--ring-hosts needs every rank's address, two or more")
        if args.ring_source_ip is not None:
            try:
                # MLX's ring is IPv4 only
                _ = ipaddress.IPv4Address(args.ring_source_ip)
            except ValueError as error:
                raise UsageError(
                    f"--ring-source-ip is not an IPv4 address: {error}"
                ) from error
        return RingGroup(hosts=hosts, source_ip=args.ring_source_ip)
    return None


def build_spec(args: Args, world_size: int) -> tuple[ModelSpec, dict[str, object]]:
    """The model and this rank's part of it, and the model's config.json"""
    model_id, model_path = resolve_model(args.model, args.revision)
    config = read_config(model_path)
    n_layers = args.n_layers if args.n_layers is not None else layer_count(config)

    if not 0 <= args.rank < world_size:
        raise UsageError(f"--rank {args.rank} is not one of the {world_size} ranks")
    start, end = 0, n_layers
    if world_size > 1 and args.sharding == "pipeline":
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
    elif args.layers is not None:
        raise UsageError("--layers is for pipeline sharding across several ranks")

    drafter_path: Path | None = None
    if args.drafter is not None:
        if world_size > 1 and args.sharding != "pipeline":
            raise UsageError(
                "--drafter is for a model on one rank, or split by pipeline (--sharding pipeline)"
            )
        _, drafter_path = resolve_model(args.drafter)
    if args.draft_tokens is not None:
        if args.drafter is None:
            raise UsageError("--draft-tokens needs --drafter")
        if args.draft_tokens < 1:
            raise UsageError("--draft-tokens must be at least 1")

    vision_path = None
    if args.vision_weights is not None:
        _, vision_path = resolve_model(args.vision_weights)

    spec = ModelSpec(
        model_id=model_id,
        model_path=model_path,
        drafter_path=drafter_path,
        draft_tokens=args.draft_tokens,
        vision_path=vision_path,
        n_layers=n_layers,
        storage_size=weights_size(model_path),
        context_length=args.context_length,
        trust_remote_code=args.trust_remote_code,
        sampling_defaults=SamplingDefaults(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
        ),
        device_rank=args.rank,
        world_size=world_size,
        sharding=args.sharding if world_size > 1 else "pipeline",
        start_layer=start,
        end_layer=end,
    )
    return spec, config


def main() -> NoReturn:
    args = parse_args(sys.argv[1:])
    logger_setup(
        -1 if args.quiet else args.verbose,
        prefix=f"rank {args.rank} | "
        if args.rank or args.jaccl_devices or args.ring_hosts
        else "",
    )
    try:
        group_config = build_group_config(args)
        world_size = 1 if group_config is None else group_config.world_size
        spec, model_config = build_spec(args, world_size)
    except (UsageError, ModelConfigError) as error:
        logger.error(str(error))
        sys.exit(2)

    # Nothing before here imports MLX, so that --help and a wrong flag answer at once
    from exo.serve import run

    run(args, spec, group_config, model_config)


if __name__ == "__main__":
    main()
