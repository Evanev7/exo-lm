"""Checkpoint metadata for the tests, fetched from Hugging Face without the weights.

The tests check model identification, the chat-template hooks and the checkpoint layouts
that ``sanitize`` reads against real checkpoints, which are hundreds of gigabytes each. What
they need of a checkpoint is small: its config.json, its chat template, and the names,
dtypes and shapes of its tensors. This script fetches those, at pinned revisions, into
``tests/fixtures/<org>__<repo>/``; adding a model to the tests is adding an entry to
``FIXTURES`` and running it again.

Each entry writes the kinds it asks for:

- ``config.json``: the repo's config.json, byte for byte.
- ``chat_template.jinja``: the repo's chat_template.jinja (in the entry's
  ``template_directory``, if it names one), else tokenizer_config.json's ``chat_template``.
  A tokenizer_config.json that lists named templates (``[{"name": ..., "template": ...}]``)
  gets one file per template: the one named ``default`` as ``chat_template.jinja``, every
  other as ``chat_template.<name>.jinja``, as transformers picks ``default`` unless asked
  for another by name. A repo with no Jinja template (Kimi K3, whose tokenizer renders in
  Python) gets none, and the run says so.
- ``weights.json``: ``{tensor name: [dtype, shape]}`` from the safetensors headers, read
  with HTTP range requests, of the tensors of the entry's ``layers`` and of every tensor
  that is not in a layer. A decoder layer is ``layers.<n>.`` at the start of the name, after
  any of ``model.``, ``language_model.`` and ``text_model.`` (``model.layers.3.``,
  ``model.language_model.layers.3.``, ``language_model.model.layers.3.``, Mistral's bare
  ``layers.3.``). Other repeated blocks (a vision tower's ``layers.<n>.``, MTP layers, a
  drafter's ``dfly_layers.<n>.``, ``visual.blocks.<n>.``) keep their first, ``0``, as an
  example of the rest. One tensor per
  line, sorted, so that a re-run at the same revision writes the same bytes and a new
  revision diffs by tensor.

Usage, from the repository's root:

    python scripts/fixtures.py                      # every entry, into tests/fixtures
    python scripts/fixtures.py --only Qwen/Qwen4-35B-A3B --out /tmp/fixtures

Entries are pinned to a commit (``revision``, 40 hex digits): a test that passes against a
fixture keeps passing until the fixture is regenerated on purpose. A gated repo (HTTP 401
or 403) is not fetched with credentials the tests' readers may not have: the entry points
at an open mirror instead, with the original named in a comment, so that anyone can
regenerate the fixtures. ``HF_TOKEN`` is sent when set (the hub's rate limits are higher
with it) but not needed.

What is fetched is untrusted: it is written to disk and its JSON read for names and
shapes. Templates are written as text and never rendered here; file names taken from the
fetched data are checked before they reach a URL or a path.
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
import tempfile
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from urllib.parse import quote

import httpx
from loguru import logger

Kind = Literal["config", "template", "weights"]
CONFIG: Kind = "config"
TEMPLATE: Kind = "template"
WEIGHTS: Kind = "weights"
_IDENTITY = frozenset({CONFIG, TEMPLATE})
_LAYOUT = frozenset({CONFIG, WEIGHTS})
_ALL = frozenset({CONFIG, TEMPLATE, WEIGHTS})


@dataclass(frozen=True)
class Fixture:
    """One repo at one commit, and what to fetch of it."""

    repo: str
    revision: str
    kinds: frozenset[Kind]
    # The decoder layers whose tensors weights.json keeps (with every tensor outside them).
    layers: tuple[int, ...] = ()
    # The folder holding the chat template, for repos that keep their Jinja one out of the
    # root (Qwen/Qwen4-35B-A3B's tokenizer-compat/).
    template_directory: str = ""

    @property
    def directory_name(self) -> str:
        return self.repo.replace("/", "__")


# Each entry's comment says what the tests read it for. Layer numbers are 0-based.
FIXTURES: tuple[Fixture, ...] = (
    # ---------------------------------------------------------------- Qwen
    # Qwen3.5's template, which the Qwen effort hook leaves alone
    Fixture(
        "Qwen/Qwen3.5-35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a", _IDENTITY
    ),
    # Qwen3.6's template, which the Qwen effort hook leaves alone
    Fixture(
        "Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7", _IDENTITY
    ),
    # Qwen3.8's effort hook; the official qwen4_exp layout (gains as w): layer 1 linear with
    # the n-gram table (ple_layer_ids is 1-based), 3 full attention
    Fixture(
        "Qwen/Qwen3.8-Flash-Next",
        "812d96e10a0dd82b69d749e68693698cf6c36daa",
        _ALL,
        layers=(1, 3),
    ),
    # The gain fold's first tricky case: `model.` keys and `shards.N` tables, gains as 1 + w
    Fixture(
        "mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit",
        "378a28d455c35545eaa9e2ccb75db9f2490fd2f7",
        _LAYOUT,
        layers=(1, 3),
    ),
    # The second: `language_model.` keys and `shard_N` tables, gains as 1 + w
    Fixture(
        "TensorFold/Qwen3.8-Flash-Next-MLX-4bit",
        "4fc403bc1b53f2e5cbc763e7a710be1bed1ceb63",
        _LAYOUT,
        layers=(1, 3),
    ),
    # Qwen4's effort hook, through tokenizer-compat/'s template (the root has only a
    # remote-code tokenizer); the official qwen4_moe layout
    Fixture(
        "Qwen/Qwen4-35B-A3B",
        "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        _ALL,
        layers=(1, 3),
        template_directory="tokenizer-compat",
    ),
    # mlx-lm's port: `model.` keys, tables per head, fused injection rows, gains as 1 + w;
    # tokenizer-compat's template at its root
    Fixture(
        "mlx-community/Qwen4-35B-A3B-4bit",
        "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
        _ALL,
        layers=(1, 3),
    ),
    # mlx-vlm's layout: `language_model.` keys, `shards.N` tables, gains as w
    Fixture(
        "mlx-community/Qwen4-35B-A3B-8bit",
        "b53e4e4ca4baad8b669c019e3d84f5235bbc3f91",
        _LAYOUT,
        layers=(1, 3),
    ),
    # oMLX's layout, with MTP (its tokenizer is the remote-code one: no template)
    Fixture(
        "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        "b2ba2a33a33b9885ec2795ad418bcf54735499d1",
        _LAYOUT,
        layers=(1, 3),
    ),
    # ---------------------------------------------------------------- Muse
    # Muse Spark's effort hook (reasoning_effort). Mirrors meta-models/Muse-Spark-Open-816B-A42B,
    # which is gated
    Fixture(
        "mlx-community/Muse-Spark-Open-816B-A42B-4bit",
        "a87282dd8b816996c003dc934a5ee23591afd420",
        _IDENTITY,
    ),
    # Glimmer 1.0's effort hook (reasoning_strength), and its model_type, the same as 1.5's
    Fixture(
        "meta-models/Muse-Glimmer-30B",
        "1b461a261934254dc8f8a1cdce71687c72498b50",
        _IDENTITY,
    ),
    # Glimmer 1.5's effort hook; Meta's layout (`model.language_model.`, `model.vision_*`):
    # layer 0 sliding, 3 full attention without RoPE
    Fixture(
        "meta-models/Muse-Glimmer-1.5-30B",
        "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        _ALL,
        layers=(0, 3),
    ),
    # The MLX layout (`language_model.`, `vision_*` at the root), and the template it ships
    Fixture(
        "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
        "1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607",
        _ALL,
        layers=(0, 3),
    ),
    # ------------------------------------------------------------------ Hy
    # Hy3's effort hook (no_think, low, high)
    Fixture("tencent/Hy3", "a960ebc3da325ba167f069f76c41eb62c9280d22", _IDENTITY),
    # Hy4-flash's effort hook (no_think, high); the official layout: layer 0 dense, 1 indexed
    # MoE with an Engram table (engram_layer_ids is 1-based), 2 sliding MoE
    Fixture(
        "tencent/Hy4-flash",
        "1e3e4005da28b6ef7f53c1298b09c8e00bfc659e",
        _ALL,
        layers=(0, 1, 2),
    ),
    # A 4-bit MLX conversion's layout (quantised experts and Engram table)
    Fixture(
        "nace-ai/Hy4-flash-MLX-4bit",
        "5f41b03efbd7b2c8ac82ae31834424770bb44d51",
        _LAYOUT,
        layers=(0, 1, 2),
    ),
    # ---------------------------------------------------------------- Kimi
    # K2.5's Jinja template, which the K3 kwargs hook leaves alone
    Fixture(
        "moonshotai/Kimi-K2.5", "94b44e57fb4797fde1c1872bed70aef3c93a07f6", _IDENTITY
    ),
    # K3's identification and kwargs hook (thinking_effort); it renders in Python
    # (encoding_k3.py), so there is no Jinja template
    Fixture(
        "moonshotai/Kimi-K3", "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b", _IDENTITY
    ),
    # K3.1's identification and layout: layer 0 dense with KDA, 3 MoE with DSA (no
    # template). Not a MoE KDA layer: each MoE layer lists 896 experts, 0.5 MB
    Fixture(
        "moonshotai/Kimi-K3.1-Pro",
        "c51ef0766d2cef8b78c972f97710245f9866c939",
        _ALL,
        layers=(0, 3),
    ),
    # ------------------------------------------------------------- Mistral
    # Mistral Large 4's effort hook; consolidated naming and FP8: layer 0 dense, 17 a shared
    # indexer, 35 the NoPE KV source, 39 a layer that reads it
    Fixture(
        "mistralai/Mistral-Large-4-1T-A52B",
        "6c0166e17ab8a3d504ff1553804abec9fb0993dc",
        _ALL,
        layers=(0, 17, 35, 39),
    ),
    # The MLX conversion's names, and the template it ships
    Fixture(
        "mlx-community/Mistral-Large-4-1T-A52B-Text-4bit",
        "63473fb03dd265adec7ffd28104434d44491b7e2",
        _ALL,
        layers=(0, 17, 35, 39),
    ),
    # NemoChonk's effort hook and layout: layer 0 linear dense, 2 linear with no FFN, 3 full
    # MoE. mistralai/NemoChonk-Nano-95B-A7B-Preview ships neither config.json nor a template
    Fixture(
        "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        "764746fac552478b10594a3bd6989e3b6e26b608",
        _ALL,
        layers=(0, 2, 3),
    ),
    # ---------------------------------------------------------------- MiMo
    # MiMo's template; its fused FP8 qkv and mxfp4 experts: layer 0 full dense, 1 sliding MoE
    Fixture(
        "XiaomiMiMo/MiMo-V2.6-Flash-RL",
        "9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92",
        _ALL,
        layers=(0, 1),
    ),
    # The MLX conversion's layout
    Fixture(
        "mlx-community/MiMo-V2.6-Flash-RL-mxfp4-q8",
        "f12ddf1cca03c0124f2da1ee94b9ce7aab9d3149",
        _LAYOUT,
        layers=(0, 1),
    ),
    # ------------------------------------------------ other families' hooks
    # GLM-5.2's effort hook (High or Max; enable_thinking)
    Fixture("zai-org/GLM-5.2", "cf457fa734ab149ffef225f80893eb38c6ff5cdc", _IDENTITY),
    # GLM-5.3's effort hook (Low, High or Max; no thinking switch)
    Fixture("zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844", _IDENTITY),
    # GLM-5.3-Flash: GLM-5.3's hook on another architecture
    Fixture(
        "zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c", _IDENTITY
    ),
    # MiniMax M3's hooks (thinking_mode)
    Fixture(
        "MiniMaxAI/MiniMax-M3", "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe", _IDENTITY
    ),
    # MiniMax M3.1's effort hook and thinking-off suffix
    Fixture(
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "ce7f4df87d2e05262f5775f373dac4772f134041",
        _IDENTITY,
    ),
    # Inkling's effort hook and messages hook (the prefill prefix)
    Fixture(
        "thinkingmachines/Inkling",
        "828496eeae4c243ff1a22f7f28ff83694f2f7bc9",
        _IDENTITY,
    ),
    # Llama 3.1's messages hook (one tool call per message). Mirrors
    # meta-llama/Llama-3.1-8B-Instruct, which is gated
    Fixture(
        "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        "241a666dad6cb93c8ff213d39a7f34a36bf26db4",
        _IDENTITY,
    ),
    # gpt-oss's messages hook (reasoning as thinking)
    Fixture(
        "openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee", _IDENTITY
    ),
)

_HUB = "https://huggingface.co"
_REVISION = re.compile(r"[0-9a-f]{40}")
# A repo file's path as the hub lists it: no empty, `.` or `..` component, nothing a URL
# would read as more than a path
_REPO_PATH = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
_TEMPLATE_NAME = re.compile(r"[A-Za-z0-9_-]+")
_DECODER_LAYER = re.compile(
    r"(?:(?:model|language_model|text_model)\.)*layers\.(\d+)\."
)
_STACKED = re.compile(r"(?:^|\.)(?:[a-z_]*layers|blocks)\.(\d+)\.")
# Large enough for the largest index (Kimi K3.1's lists every expert of 93 layers)
_JSON_LIMIT = 256 * 2**20
# The safetensors format's own bound on a header
_HEADER_LIMIT = 100 * 2**20


class FixtureError(Exception):
    """An entry that could not be fetched, with the reason in a sentence."""


class _Hub:
    """The few requests the script makes, all at the entry's revision."""

    def __init__(self, fixture: Fixture, client: httpx.Client):
        self.fixture = fixture
        self.client = client

    def _url(self, path: str) -> str:
        if not _REPO_PATH.fullmatch(path) or ".." in path.split("/"):
            raise FixtureError(f"{self.fixture.repo}: refusing the file name {path!r}")
        return (
            f"{_HUB}/{self.fixture.repo}/resolve/{self.fixture.revision}/{quote(path)}"
        )

    def _check(self, response: httpx.Response, what: str) -> None:
        if response.status_code in (401, 403):
            raise FixtureError(
                f"{self.fixture.repo} is gated (HTTP {response.status_code} on {what}): "
                "point the entry at an open mirror, and name the original in a comment"
            )
        if response.status_code == 404:
            raise FixtureError(
                f"{self.fixture.repo}@{self.fixture.revision} has no {what}"
            )
        if response.status_code not in (200, 206):
            raise FixtureError(
                f"{self.fixture.repo}: HTTP {response.status_code} on {what}"
            )

    def files(self) -> set[str]:
        """The repo's file paths at the revision."""
        url = f"{_HUB}/api/models/{self.fixture.repo}/revision/{self.fixture.revision}"
        response = self.client.get(url)
        self._check(response, "its file list")
        siblings = cast(list[dict[str, object]], response.json().get("siblings", []))
        return {str(sibling["rfilename"]) for sibling in siblings}

    def read(self, path: str, limit: int = _JSON_LIMIT) -> bytes:
        """A whole file, refused past ``limit`` bytes."""
        with self.client.stream("GET", self._url(path)) as response:
            self._check(response, path)
            body = bytearray()
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > limit:
                    raise FixtureError(
                        f"{self.fixture.repo}: {path} is over {limit} bytes"
                    )
        return bytes(body)

    def read_range(self, path: str, start: int, length: int) -> bytes:
        """``length`` bytes of a file from ``start``, by a range request: a server that
        ignores the range would send the whole shard, so anything but 206 is refused
        before its body is read."""
        headers = {"Range": f"bytes={start}-{start + length - 1}"}
        with self.client.stream("GET", self._url(path), headers=headers) as response:
            self._check(response, path)
            if response.status_code != 206:
                raise FixtureError(
                    f"{self.fixture.repo}: {path} was not served by range "
                    f"(HTTP {response.status_code})"
                )
            body = response.read()
        if len(body) != length:
            raise FixtureError(
                f"{self.fixture.repo}: {path} gave {len(body)} bytes of {length}"
            )
        return body

    def json(self, path: str) -> dict[str, object]:
        value = json.loads(self.read(path))
        if not isinstance(value, dict):
            raise FixtureError(f"{self.fixture.repo}: {path} is not a JSON object")
        return cast(dict[str, object], value)


def _templates(hub: _Hub, files: set[str]) -> dict[str, bytes]:
    """The chat templates, by the file name each is written to; none for a repo whose
    tokenizer renders in Python."""
    directory = hub.fixture.template_directory
    prefix = f"{directory}/" if directory else ""
    jinja = f"{prefix}chat_template.jinja"
    if jinja in files:
        return {"chat_template.jinja": hub.read(jinja)}
    tokenizer_config = f"{prefix}tokenizer_config.json"
    if tokenizer_config not in files:
        return {}
    template = hub.json(tokenizer_config).get("chat_template")
    if template is None:
        return {}
    if isinstance(template, str):
        return {"chat_template.jinja": template.encode()}
    if not isinstance(template, list):
        raise FixtureError(
            f"{hub.fixture.repo}: {tokenizer_config}'s chat_template is neither a "
            "template nor a list of them"
        )
    named: dict[str, bytes] = {}
    for item in cast(list[object], template):
        entry = cast(dict[str, object], item) if isinstance(item, dict) else {}
        name, text = entry.get("name"), entry.get("template")
        if not (isinstance(name, str) and isinstance(text, str)):
            raise FixtureError(
                f"{hub.fixture.repo}: a named chat template without a name or a template"
            )
        if not _TEMPLATE_NAME.fullmatch(name):
            raise FixtureError(
                f"{hub.fixture.repo}: refusing the template name {name!r}"
            )
        file_name = (
            "chat_template.jinja"
            if name == "default"
            else f"chat_template.{name}.jinja"
        )
        named[file_name] = text.encode()
    return named


def _index(hub: _Hub, files: set[str]) -> dict[str, str]:
    """Tensor name -> the shard holding it: from the repo's root safetensors index
    (model.safetensors.index.json, or another, as Mistral's consolidated one), or its
    single model.safetensors."""
    indexes = sorted(
        name
        for name in files
        if "/" not in name and name.endswith(".safetensors.index.json")
    )
    if "model.safetensors.index.json" in indexes:
        indexes = ["model.safetensors.index.json"]
    if len(indexes) > 1:
        raise FixtureError(f"{hub.fixture.repo}: several indexes, {indexes}")
    if not indexes:
        if "model.safetensors" not in files:
            raise FixtureError(f"{hub.fixture.repo} has no safetensors weights")
        return dict.fromkeys(_header(hub, "model.safetensors"), "model.safetensors")
    weight_map = hub.json(indexes[0]).get("weight_map")
    if not isinstance(weight_map, dict):
        raise FixtureError(f"{hub.fixture.repo}: {indexes[0]} has no weight_map")
    return {
        str(name): str(shard)
        for name, shard in cast(dict[object, object], weight_map).items()
    }


def _header(hub: _Hub, shard: str) -> dict[str, tuple[str, list[int]]]:
    """A shard's tensors, read from its header alone: a little-endian u64 length, then
    that many bytes of JSON."""
    (length,) = struct.unpack("<Q", hub.read_range(shard, 0, 8))
    if not 0 < length <= _HEADER_LIMIT:
        raise FixtureError(
            f"{hub.fixture.repo}: {shard} claims a header of {length} bytes"
        )
    header = json.loads(hub.read_range(shard, 8, length))
    if not isinstance(header, dict):
        raise FixtureError(f"{hub.fixture.repo}: {shard}'s header is not an object")
    tensors: dict[str, tuple[str, list[int]]] = {}
    for name, value in cast(dict[str, object], header).items():
        if name == "__metadata__":
            continue
        info = cast(dict[str, object], value) if isinstance(value, dict) else {}
        dtype, shape = info.get("dtype"), info.get("shape")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            raise FixtureError(f"{hub.fixture.repo}: {shard} describes {name} oddly")
        tensors[name] = (dtype, [int(cast(int, n)) for n in cast(list[object], shape)])
    return tensors


def is_kept(name: str, layers: Collection[int]) -> bool:
    """Whether weights.json keeps the tensor: in one of ``layers`` if it is in a decoder
    layer, in the first of any other repeated block, or outside them all."""
    decoder = _DECODER_LAYER.match(name)
    if decoder is not None:
        return int(decoder[1]) in layers
    return all(int(index) == 0 for index in _STACKED.findall(name))


def _weights(hub: _Hub, files: set[str]) -> dict[str, tuple[str, list[int]]]:
    index = _index(hub, files)
    layers = frozenset(hub.fixture.layers)
    kept = {name: shard for name, shard in index.items() if is_kept(name, layers)}
    if not any(_DECODER_LAYER.match(name) for name in kept):
        raise FixtureError(
            f"{hub.fixture.repo}: no tensor of layers {hub.fixture.layers}; "
            "is the decoder named another way?"
        )
    by_shard: dict[str, list[str]] = {}
    for name, shard in kept.items():
        by_shard.setdefault(shard, []).append(name)
    tensors: dict[str, tuple[str, list[int]]] = {}
    for shard, names in sorted(by_shard.items()):
        header = _header(hub, shard)
        for name in names:
            if name not in header:
                raise FixtureError(
                    f"{hub.fixture.repo}: the index puts {name} in {shard}, which "
                    "doesn't have it"
                )
            tensors[name] = header[name]
    return tensors


def weights_json(tensors: Mapping[str, tuple[str, list[int]]]) -> str:
    """One tensor per line, sorted: stable bytes, and a diff by tensor."""
    lines = [
        f"{json.dumps(name)}: {json.dumps([dtype, shape])}"
        for name, (dtype, shape) in sorted(tensors.items())
    ]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def _fetch(fixture: Fixture, client: httpx.Client) -> dict[str, bytes]:
    """The entry's files, by name."""
    hub = _Hub(fixture, client)
    files = hub.files()
    out: dict[str, bytes] = {}
    if CONFIG in fixture.kinds:
        out["config.json"] = hub.read("config.json")
    if TEMPLATE in fixture.kinds:
        templates = _templates(hub, files)
        if not templates:
            logger.info(f"{fixture.repo}: no Jinja chat template, none written")
        out.update(templates)
    if WEIGHTS in fixture.kinds:
        tensors = _weights(hub, files)
        out["weights.json"] = weights_json(tensors).encode()
    return out


def _write(directory: Path, files: Mapping[str, bytes]) -> None:
    """Replace the entry's folder whole, so that a file the repo no longer has (a
    template, say) doesn't outlive it."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    for name, data in files.items():
        (staging / name).write_bytes(data)
    if directory.exists():
        shutil.rmtree(directory)
    staging.rename(directory)


def check_table(fixtures: Iterable[Fixture]) -> None:
    """Refuse an entry that isn't pinned, names a repo twice, or asks for weights
    without layers."""
    seen: set[str] = set()
    for fixture in fixtures:
        if not _REVISION.fullmatch(fixture.revision):
            raise FixtureError(
                f"{fixture.repo}: the revision must be a full commit SHA (40 hex "
                f"digits), not {fixture.revision!r}"
            )
        if fixture.repo in seen:
            raise FixtureError(f"{fixture.repo} has two entries")
        seen.add(fixture.repo)
        if WEIGHTS in fixture.kinds and not fixture.layers:
            raise FixtureError(f"{fixture.repo}: weights without layers")


def _client() -> httpx.Client:
    headers = {"User-Agent": "exo-lm-fixtures"}
    token = os.environ.get("HF_TOKEN")
    if token:
        # httpx drops it on the redirect to the CDN, another origin
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(
        headers=headers, follow_redirects=True, timeout=httpx.Timeout(60.0)
    )


def _selected(only: list[str] | None) -> Iterator[Fixture]:
    if not only:
        yield from FIXTURES
        return
    by_repo = {fixture.repo: fixture for fixture in FIXTURES}
    unknown = sorted(set(only) - set(by_repo))
    if unknown:
        raise FixtureError(f"no entry for {', '.join(unknown)}")
    yield from (by_repo[repo] for repo in only)


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Fetch the test fixtures' checkpoint metadata from Hugging Face."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "tests" / "fixtures",
        help="where the <org>__<repo> folders go (default: tests/fixtures)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="REPO",
        help="regenerate these entries only, by repo id",
    )
    args = parser.parse_args(argv)
    out = cast(Path, args.out)
    logger.remove()
    logger.add(sys.stderr, format="{level: <7} {message}")

    only = cast(list[str] | None, args.only)
    try:
        check_table(FIXTURES)
        fixtures = list(_selected(only))
    except FixtureError as error:
        logger.error(str(error))
        return 2
    failed: list[str] = []
    with _client() as client:
        for fixture in fixtures:
            try:
                files = _fetch(fixture, client)
            # One entry's failure (a gated repo, a moved file) keeps its old fixture and
            # doesn't stop the rest
            except FixtureError as error:
                logger.error(str(error))
                failed.append(fixture.repo)
                continue
            except (httpx.HTTPError, ValueError) as error:
                logger.error(f"{fixture.repo}: {error!r}")
                failed.append(fixture.repo)
                continue
            _write(out / fixture.directory_name, files)
            logger.info(f"{fixture.repo}: {', '.join(sorted(files))}")

    if not only and out.is_dir():
        known = {fixture.directory_name for fixture in FIXTURES}
        stale = sorted(
            path.name
            for path in out.iterdir()
            if path.is_dir() and "__" in path.name and path.name not in known
        )
        if stale:
            logger.warning(f"in {out} but not in the table: {', '.join(stale)}")
    if failed:
        logger.error(f"failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
