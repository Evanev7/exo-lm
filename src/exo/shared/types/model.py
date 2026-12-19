"""The model this process serves, as the command line and the model's directory describe it.

Nothing is downloaded: the weights are a directory on this machine (a snapshot in the Hugging
Face cache, usually), and what exo's model cards used to say about a model (its vision weights,
its default sampling) comes from flags.
"""

import json
import re
from pathlib import Path
from typing import Literal, cast

from huggingface_hub import snapshot_download  # pyright: ignore[reportUnknownVariableType]
from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

from exo.shared.types.common import ModelId
from exo.utils.pydantic_ext import FrozenModel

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


class VisionCardConfig(FrozenModel):
    image_token_id: int
    model_type: str
    # Directory with the vision tower's weights and config
    weights_path: Path
    image_token: str | None = None
    # Directory with the image processor, when it isn't with the weights
    processor_path: Path | None = None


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

    # The model's Hugging Face id. Model families are recognised by it (a tokenizer, extra
    # end-of-sequence tokens), so it must be the model's own even when it is served by another name.
    model_id: ModelId
    model_path: Path
    n_layers: int
    # Bytes of weights in model_path
    storage_size: int
    # 0 if unknown; the model's config.json is read for it too (exo.engine.context_length)
    context_length: int = 0
    trust_remote_code: bool = True
    vision: VisionCardConfig | None = None
    sampling_defaults: SamplingDefaults = SamplingDefaults()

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
        snapshot = snapshot_download(model, revision=revision, local_files_only=True)  # pyright: ignore[reportUnknownMemberType]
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


def detect_vision(
    config: dict[str, object],
    model_path: Path,
    *,
    weights_path: Path | None = None,
    processor_path: Path | None = None,
    model_type: str | None = None,
    image_token_id: int | None = None,
) -> VisionCardConfig | None:
    """The model's vision tower, or None for a model without one.

    A checkpoint that comes with its vision tower says so in its config.json (`vision_config`
    and `image_token_id`). One whose tower is kept apart (Kimi's text-only MLX conversions)
    names it on the command line: the weights' directory, and whatever of the rest that
    directory's config.json doesn't say."""
    if weights_path is not None and "vision_config" not in config:
        config = read_config(weights_path)
    vision_config = config.get("vision_config")
    if image_token_id is None:
        found = config.get("image_token_id")
        image_token_id = found if isinstance(found, int) else None
    if model_type is None and isinstance(vision_config, dict):
        vision_config = cast(dict[str, object], vision_config)
        model_type = str(config.get("model_type", vision_config.get("model_type", "")))
    if image_token_id is None or model_type is None:
        if weights_path is not None:
            raise ModelConfigError(
                "The vision weights' config.json doesn't say how to use them; "
                "pass --vision-model-type and --image-token-id"
            )
        return None
    return VisionCardConfig(
        image_token_id=image_token_id,
        model_type=model_type,
        weights_path=weights_path if weights_path is not None else model_path,
        processor_path=processor_path,
    )


def weights_size(model_path: Path) -> int:
    return sum(file.stat().st_size for file in model_path.glob("*.safetensors"))
