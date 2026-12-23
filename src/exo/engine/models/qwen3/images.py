"""Images in the prompts of Qwen3.5, Qwen3.6, Qwen3.8 and Qwen4 (exo.engine.media): the
tower loaded from a checkpoint, and a request's prompt made of its template's tokens and
its images.

The chat template writes `<|vision_start|><|image_pad|><|vision_end|>` for an image. The
one `<|image_pad|>` (the config's image_token_id) becomes as many as the image has rows of
the tower's merger, whose embeddings the model is given in their place, with the three
positions each of the prompt's tokens then has (vision.py).

On more than one rank, rank 0 alone has the tower. It runs it and the rows go to every
rank in a collective, so every rank gives its part of the model the same numbers; the
layout, the tokens and the positions each rank works out for itself, from the image's
size.
"""

import dataclasses
import json
import os
import struct
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
from loguru import logger
from mlx import nn

from exo.engine.images import ImageRefusedError, PromptImage
from exo.engine.media import MediaPrompt, RequestMedia, prefix_cache_key
from exo.engine.models.qwen3.vision import (
    ImageLayout,
    VisionArgs,
    VisionTower,
    image_patches,
    plan_image,
    rope_positions,
)

_WEIGHT_PREFIXES = ("model.visual.", "model.vision_tower.", "vision_tower.")
# The most pixels an image is resized to, whatever the checkpoint's own most. The tower
# attends from every patch of an image to every other, so its memory goes with the square
# of the pixels: at the checkpoints' own 16.8 million an image is 65,536 patches, and one
# attention's scores alone are over a hundred gigabytes. This is the most the Qwen-VL line
# has recommended since Qwen2-VL (1280 tokens of its 28 pixels): 980 tokens of an image
# here, and half a gigabyte of scores. An image past it is scaled down to it, as the
# checkpoint's own limit would scale down a larger one.
_MAX_PIXELS = int(os.environ.get("EXO_IMAGE_MAX_PIXELS", str(1280 * 28 * 28)))
# The towers' rows of the last images seen, by image: a conversation sends its images
# again with every turn, and the prefix cache does not always hold them
_ROWS_KEPT = 16


@dataclass(frozen=True)
class _Span:
    """An image's tokens in a prompt."""

    start: int
    image: PromptImage
    layout: ImageLayout

    @property
    def end(self) -> int:
        return self.start + self.layout.n_tokens


class QwenImagePrompt:
    def __init__(
        self,
        images: "QwenImages",
        tokens: list[int],
        spans: list[_Span],
        positions: npt.NDArray[np.int64],
        after: int,
    ):
        self._images = images
        self._tokens = tokens
        self._spans = spans
        self._positions = positions
        self._after = after
        self._cache_key = prefix_cache_key(
            tokens, [(s.start, s.layout.n_tokens, s.image) for s in spans]
        )

    @property
    def tokens(self) -> Sequence[int]:
        return self._tokens

    @property
    def cache_key(self) -> npt.NDArray[np.int64]:
        return self._cache_key

    @property
    def position_gap(self) -> int:
        return self._after - len(self._tokens)

    def _images_in(self, start: int, end: int) -> list[_Span]:
        return [s for s in self._spans if s.start < end and start < s.end]

    def ends_in_text(self, tokens: int) -> bool:
        total = len(self._tokens)
        return not self._images_in(max(total - tokens, 0), total)

    def model_inputs(self, start: int, end: int) -> Mapping[str, mx.array | int]:
        spans = self._images_in(start, end)
        if not spans:
            # A run of text: its positions are the cache's, less what the images before
            # it took and did not use
            gap = int(self._positions[0, start]) - start
            return {"position_gap": gap} if gap else {}
        embeddings = self._images.embed(mx.array(self._tokens[start:end]))
        parts: list[mx.array] = []
        at = start
        for span in spans:
            parts.append(embeddings[at - start : max(span.start, start) - start])
            rows = self._images.rows(span.image, span.layout)
            first, last = max(span.start, start), min(span.end, end)
            parts.append(
                rows[first - span.start : last - span.start].astype(embeddings.dtype)
            )
            at = last
        parts.append(embeddings[at - start :])
        return {
            "input_embeddings": mx.concatenate(parts, axis=0)[None],
            "positions": mx.array(self._positions[:, start:end])[None],
        }


class QwenImages:
    """A loaded model's images: its tower (on rank 0), and what its checkpoint says of
    them."""

    def __init__(
        self,
        model: nn.Module,
        args: VisionArgs,
        image_token_id: int,
        tower: VisionTower | None,
        group: mx.distributed.Group | None,
    ):
        assert (tower is None) == (group is not None and group.rank() != 0)
        self._model = model
        self.args = args
        self.image_token_id = image_token_id
        self._tower = tower
        self._group = group
        self._rows: OrderedDict[bytes, mx.array] = OrderedDict()

    def prompt(self, tokens: Sequence[int], media: RequestMedia) -> MediaPrompt:
        images = media.images
        placeholders = sum(token == self.image_token_id for token in tokens)
        if placeholders != len(images):
            raise ImageRefusedError(
                f"The prompt has {placeholders} image placeholders for {len(images)} "
                "images."
            )
        expanded: list[int] = []
        spans: list[_Span] = []
        segments: list[int | ImageLayout] = []
        text = 0
        remaining = iter(images)
        for token in tokens:
            if token != self.image_token_id:
                expanded.append(token)
                text += 1
                continue
            image = next(remaining)
            try:
                layout = plan_image(image.image.width, image.image.height, self.args)
            except ValueError as error:
                raise ImageRefusedError(str(error)) from None
            segments += [text, layout]
            text = 0
            spans.append(_Span(len(expanded), image, layout))
            expanded += [self.image_token_id] * layout.n_tokens
        segments.append(text)
        positions, after = rope_positions(segments)
        return QwenImagePrompt(self, expanded, spans, positions, after)

    def embed(self, tokens: mx.array) -> mx.array:
        """The text model's embeddings of tokens, `[tokens, hidden]`."""
        embedded: mx.array = cast(Any, self._model).model.embed_tokens(tokens)
        return embedded

    def rows(self, image: PromptImage, layout: ImageLayout) -> mx.array:
        """The tower's rows for an image's tokens, `[n_tokens, hidden]`: the same array
        on every rank."""
        kept = self._rows.get(image.digest)
        if kept is not None:
            self._rows.move_to_end(image.digest)
            return kept
        if self._tower is not None:
            patches, planned = image_patches(image.image, self.args)
            assert planned == layout
            rows = self._tower(mx.array(patches), layout)
        else:
            rows = mx.zeros((layout.n_tokens, self.args.out_hidden_size))
        mx.eval(rows)
        if self._group is not None:
            # Rank 0's rows and the other ranks' zeros, summed: every rank has rank 0's.
            # On the CPU, where a wait for another rank is not a GPU command buffer's
            rows = mx.distributed.all_sum(
                rows.astype(mx.float32),
                group=self._group,
                stream=mx.default_stream(mx.Device(mx.cpu)),
            )
            mx.eval(rows)
        self._rows[image.digest] = rows
        while len(self._rows) > _ROWS_KEPT:
            self._rows.popitem(last=False)
        return rows


def _tensor_names(path: Path) -> list[str]:
    """The names of a safetensors file's tensors, from its header."""
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = cast(dict[str, object], json.loads(file.read(length)))
    return [name for name in header if name != "__metadata__"]


def _tower_weights(model_path: Path) -> dict[str, mx.array]:
    """The tower's tensors of a checkpoint, by the names it has them under; none for a
    checkpoint without them."""
    weights: dict[str, mx.array] = {}
    for path in sorted(model_path.glob("*.safetensors")):
        names = [n for n in _tensor_names(path) if n.startswith(_WEIGHT_PREFIXES)]
        if not names:
            continue
        loaded = cast(dict[str, mx.array], mx.load(str(path)))
        weights.update({name: loaded[name] for name in names})
    return weights


def _json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text()))


def make_tower(
    config: dict[str, object], preprocessor: dict[str, object]
) -> VisionTower:
    """The tower of a checkpoint's config.json and preprocessor_config.json, without its
    weights."""
    return VisionTower(VisionArgs.from_config(config, preprocessor))


def load_images(
    model: nn.Module,
    model_path: Path,
    vision_path: Path | None,
    group: mx.distributed.Group | None,
) -> QwenImages | None:
    """What the checkpoint has for images, or None for one that serves text alone: one
    whose config has no vision_config, or that came without its tower or without its
    preprocessor_config.json (conversions leave them out).

    With a `vision_path` the tower's weights are read from there, whatever the
    checkpoint has, and so is whatever of the two configs the checkpoint lacks."""
    tower_path = vision_path or model_path
    config = _json(model_path / "config.json")
    if vision_path is not None and "vision_config" not in config:
        theirs = _json(vision_path / "config.json")
        config = {
            **config,
            **{
                name: theirs[name]
                for name in ("vision_config", "image_token_id")
                if name in theirs and name not in config
            },
        }
    image_token_id = config.get("image_token_id")
    if "vision_config" not in config or not isinstance(image_token_id, int):
        return None
    preprocessor_path = next(
        (
            folder / "preprocessor_config.json"
            for folder in (model_path, tower_path)
            if (folder / "preprocessor_config.json").exists()
        ),
        None,
    )
    if preprocessor_path is None:
        logger.warning(
            f"{model_path} has a vision_config and no preprocessor_config.json: "
            "serving text alone"
        )
        return None
    args = VisionArgs.from_config(config, _json(preprocessor_path))
    if args.max_pixels > _MAX_PIXELS:
        logger.info(
            f"Images are resized to at most {_MAX_PIXELS} pixels, not the checkpoint's "
            f"{args.max_pixels} (EXO_IMAGE_MAX_PIXELS)"
        )
        args = dataclasses.replace(args, max_pixels=max(_MAX_PIXELS, args.min_pixels))
    if group is not None and group.rank() != 0:
        has_tower = any(
            name.startswith(_WEIGHT_PREFIXES)
            for path in tower_path.glob("*.safetensors")
            for name in _tensor_names(path)
        )
        if not has_tower:
            return None
        return QwenImages(model, args, image_token_id, None, group)
    weights = _tower_weights(tower_path)
    if not weights:
        logger.info(f"{tower_path} has no vision tower: serving text alone")
        return None
    tower = VisionTower(args)
    tower.load_weights(list(tower.sanitize(weights).items()), strict=True)
    mx.eval(tower.parameters())
    logger.info(f"Vision tower loaded from {tower_path}: {len(weights)} tensors")
    return QwenImages(model, args, image_token_id, tower, group)
