"""The model this process serves, as the command line and the model's directory describe it.

Nothing is downloaded: the weights are a directory on this machine (a snapshot in the Hugging
Face cache, usually), and what exo's model cards used to say about a model (its default
sampling) comes from flags.
"""

import json
import re
from pathlib import Path
from typing import Literal, cast

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

from exo.types.base import FrozenModel
from exo.types.common import ModelId

_LAYER_COUNT_KEYS = (
    "num_hidden_layers",
    "num_layers",
    "n_layer",
    "n_layers",
    "num_decoder_layers",
    "decoder_layers",
)
# A snapshot in the Hugging Face cache: .../models--org--name/snapshots/<revision>
_HF_CACHE_DIR = re.compile(r"^models--(.+)$")


class ModelConfigError(ValueError):
    """The model's directory doesn't say what is needed to serve it"""


class SamplingDefaults(FrozenModel):
    """What a request that doesn't set a sampling parameter gets"""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None


class ModelSpec(FrozenModel):
    """The model, and the part of it this rank runs."""

    # The model's Hugging Face id, or its directory's name: shown, never asked what the model
    # is (its family is its config.json model_type's).
    model_id: ModelId
    model_path: Path
    # Where the model's vision tower is, for a checkpoint that came without it
    # (--vision-weights): a directory with the tower's weights and its configs. None for
    # the model's own, if it has one.
    vision_path: Path | None = None
    n_layers: int
    # Bytes of weights in model_path
    storage_size: int
    # 0 if unknown; the model's config.json is read for it too (exo.engine.context_length)
    context_length: int = 0
    trust_remote_code: bool = True
    sampling_defaults: SamplingDefaults = SamplingDefaults()
    # A drafter for the model (exo.engine.drafters), and the most tokens it is asked for at
    # a step; None for as many as it was made to draft
    drafter_path: Path | None = None
    draft_tokens: int | None = None

    # This rank, of the world_size the model is split across
    device_rank: int = 0
    world_size: int = 1
    # tensor: every rank runs a share of every layer. pipeline: this rank runs the layers
    # [start_layer, end_layer), and the ranks run one after the other.
    sharding: Literal["tensor", "pipeline"] = "pipeline"
    start_layer: int
    end_layer: int

    @property
    def weights_bytes(self) -> int:
        """Bytes of weights this rank holds"""
        share = (self.end_layer - self.start_layer) / self.n_layers
        if self.sharding == "tensor":
            share /= self.world_size
        return round(share * self.storage_size)


def resolve_model(model: str, revision: str | None = None) -> tuple[ModelId, Path]:
    """The id and directory of a model named on the command line: a directory, or a Hugging
    Face id whose snapshot is already in the Hugging Face cache. Nothing is downloaded."""
    path = Path(model).expanduser()
    if path.is_dir():
        return model_id_from_path(path), path
    try:
        snapshot = snapshot_download(model, revision=revision, local_files_only=True)
    except (LocalEntryNotFoundError, HFValidationError) as error:
        raise ModelConfigError(
            f"{model!r} is not a directory, and not a model in the Hugging Face cache "
            "(this server doesn't download)"
        ) from error
    return ModelId(model), Path(snapshot)


def model_id_from_path(model_path: Path) -> ModelId:
    """The id of the model in a directory: `org/name` for a Hugging Face cache snapshot
    (.../models--org--name/snapshots/<revision>), the directory's name otherwise."""
    for part in reversed(model_path.resolve().parts):
        if (match := _HF_CACHE_DIR.match(part)) is not None:
            return ModelId(match.group(1).replace("--", "/", 1))
    return ModelId(model_path.resolve().name)


def read_config(model_path: Path) -> dict[str, object]:
    config_path = model_path / "config.json"
    try:
        config = cast(object, json.loads(config_path.read_text()))
    except (OSError, ValueError) as error:
        raise ModelConfigError(f"Can't read {config_path}: {error}") from error
    if not isinstance(config, dict):
        raise ModelConfigError(f"{config_path} is not a JSON object")
    return cast(dict[str, object], config)


def _text_config(config: dict[str, object]) -> dict[str, object]:
    """The language model's config: `text_config` in most multimodal checkpoints, `llm_config`
    in NVIDIA's Nemotron-H Omni ones, the config itself otherwise. Its keys win."""
    inner = config.get("text_config") or config.get("llm_config")
    if isinstance(inner, dict):
        return {**config, **cast(dict[str, object], inner)}
    return config


def layer_count(config: dict[str, object]) -> int:
    text = _text_config(config)
    for key in _LAYER_COUNT_KEYS:
        value = text.get(key)
        if isinstance(value, int) and value > 0:
            return value
    # Nemotron-H configs saved by transformers list their blocks instead of counting them
    block_types = text.get("layers_block_type")
    if isinstance(block_types, list) and block_types:
        return len(cast(list[object], block_types))
    raise ModelConfigError(
        "config.json doesn't give the model's number of layers; pass --n-layers"
    )


def weights_size(model_path: Path) -> int:
    return sum(file.stat().st_size for file in model_path.glob("*.safetensors"))
