"""The vision path of Qwen3.5, Qwen3.6, Qwen3.8 and Qwen4, for MLX: how an image is laid out
among the prompt's tokens, the patches it is cut into, the tower that turns them into the
rows the text model reads in place of token embeddings, and the positions the text model
then rotates by.

One tower serves all of them: their config.json vision_configs differ only in the width of
the text model (out_hidden_size), and transformers' classes for them are the same code
under other names.

Provenance: transformers 5.27.1 (Apache-2.0, Copyright the Qwen team, Alibaba Group and
The HuggingFace Inc. team): models/qwen3_5/modeling_qwen3_5.py (Qwen3_5VisionModel and
Qwen3_5Model.get_rope_index), vision_utils.py (the tower's position ids and the
resampling of its learned positions) and models/qwen2_vl/image_processing_pil_qwen2_vl.py
(the resize and the patches). tests/test_qwen_vision.py holds this file against them, the
tower from the same weights.

What an image becomes. It is resized to a grid of patch_size pixels, `grid_h x grid_w`
patches, both even; the tower attends over all of them and its merger folds each
spatial_merge_size squared into one row, `llm_h x llm_w` rows. In the prompt the image is
that many `<|image_pad|>` tokens (the config's image_token_id), between a
`<|vision_start|>` and a `<|vision_end|>` that are tokens like any other. The patches, and
so the rows, are in the order of the merger's blocks: a block's patches in reading order,
block after block in reading order, which for the rows is plain reading order.

What it does to the positions after it. The text model's rotary embedding takes three
positions a token (rope_positions): a text token's are all its own, an image row's are the
image's first, plus its row, plus its column, and the text after an image goes on from the
largest of them. So an image of `llm_h x llm_w` rows moves on by max(llm_h, llm_w), not by
the number of its tokens, and from there on a token's position is not its index.

The names of the tower's parameters are the checkpoint's, under `model.visual.` (the
release), `vision_tower.` or `model.vision_tower.` (MLX conversions); sanitize takes any.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Self, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
from mlx import nn
from PIL import Image

# The tower's rotary embedding (transformers' default for these configs, none of which
# gives another)
_ROPE_THETA: Final = 10000.0
# Past this the reference refuses an image
_MAX_ASPECT_RATIO: Final = 200
_WEIGHT_PREFIXES: Final = ("model.visual.", "model.vision_tower.", "vision_tower.")


@dataclass(frozen=True)
class VisionArgs:
    """A checkpoint's config.json vision_config and its preprocessor_config.json."""

    depth: int = 27
    hidden_size: int = 1152
    num_heads: int = 16
    intermediate_size: int = 4304
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    # The text model's hidden_size
    out_hidden_size: int = 2048
    # The learned positions: a square grid of this many, resampled to each image's
    num_position_embeddings: int = 2304
    # preprocessor_config.json: an image is resized to between these numbers of pixels
    # (its size.shortest_edge and size.longest_edge, which are not edges)
    min_pixels: int = 65536
    max_pixels: int = 16777216
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    @classmethod
    def from_config(
        cls, config: dict[str, object], preprocessor: dict[str, object]
    ) -> Self:
        """From a checkpoint's whole config.json and preprocessor_config.json."""
        vision = cast(dict[str, object], config["vision_config"])
        if vision.get("deepstack_visual_indexes"):
            raise ValueError(
                "This checkpoint feeds the text model from inside its vision tower "
                "(deepstack_visual_indexes), which exo-lm's tower does not do."
            )
        size = cast(dict[str, int], preprocessor["size"])
        of_the_tower = (
            "depth",
            "hidden_size",
            "num_heads",
            "intermediate_size",
            "in_channels",
            "patch_size",
            "temporal_patch_size",
            "spatial_merge_size",
            "out_hidden_size",
            "num_position_embeddings",
        )
        for name, ours in (
            ("patch_size", "patch_size"),
            ("temporal_patch_size", "temporal_patch_size"),
            ("merge_size", "spatial_merge_size"),
        ):
            if name in preprocessor and preprocessor[name] != vision[ours]:
                raise ValueError(
                    f"preprocessor_config.json's {name} ({preprocessor[name]}) is not "
                    f"the vision_config's {ours} ({vision[ours]})."
                )
        given = {name: vision[name] for name in of_the_tower if name in vision}
        return cls(
            **cast(dict[str, Any], given),
            min_pixels=size["shortest_edge"],
            max_pixels=size["longest_edge"],
            image_mean=_triple(preprocessor["image_mean"]),
            image_std=_triple(preprocessor["image_std"]),
        )


def _triple(values: object) -> tuple[float, float, float]:
    red, green, blue = cast(Sequence[float], values)
    return (float(red), float(green), float(blue))


@dataclass(frozen=True)
class ImageLayout:
    """Where an image of some size goes: the pixels it is resized to, and its two grids."""

    # The size in pixels the tower sees, a multiple of patch_size * spatial_merge_size
    height: int
    width: int
    # The tower's patches
    grid_h: int
    grid_w: int
    # The merger's rows
    llm_h: int
    llm_w: int

    @property
    def n_tokens(self) -> int:
        """The image tokens the image takes in a prompt."""
        return self.llm_h * self.llm_w

    @property
    def n_positions(self) -> int:
        """How far the image moves the text model's positions on."""
        return max(self.llm_h, self.llm_w)


def plan_image(width: int, height: int, args: VisionArgs) -> ImageLayout:
    """The layout of an image of this size in pixels. It depends on nothing else, so a
    prompt's tokens are known before its images are read any further than their sizes.

    Raises ValueError for an image more than 200 times as long one way as the other."""
    factor = args.patch_size * args.spatial_merge_size
    if max(height, width) / min(height, width) > _MAX_ASPECT_RATIO:
        raise ValueError(
            f"An image may be at most {_MAX_ASPECT_RATIO} times as long one way as the "
            f"other; this one is {width}x{height}."
        )
    resized_h = round(height / factor) * factor
    resized_w = round(width / factor) * factor
    if resized_h * resized_w > args.max_pixels:
        beta = math.sqrt((height * width) / args.max_pixels)
        resized_h = max(factor, math.floor(height / beta / factor) * factor)
        resized_w = max(factor, math.floor(width / beta / factor) * factor)
    elif resized_h * resized_w < args.min_pixels:
        beta = math.sqrt(args.min_pixels / (height * width))
        resized_h = math.ceil(height * beta / factor) * factor
        resized_w = math.ceil(width * beta / factor) * factor
    grid_h, grid_w = resized_h // args.patch_size, resized_w // args.patch_size
    return ImageLayout(
        height=resized_h,
        width=resized_w,
        grid_h=grid_h,
        grid_w=grid_w,
        llm_h=grid_h // args.spatial_merge_size,
        llm_w=grid_w // args.spatial_merge_size,
    )


def image_patches(
    image: Image.Image, args: VisionArgs
) -> tuple[npt.NDArray[np.float32], ImageLayout]:
    """An RGB image as the tower's patches, `[grid_h * grid_w, channels * temporal_patch_size
    * patch * patch]` in the order of the merger's blocks. Each is a patch's channels, then
    its frames (a still image's frame, temporal_patch_size times), rows and columns."""
    assert image.mode == "RGB", image.mode
    layout = plan_image(image.width, image.height, args)
    resized = image.resize(
        (layout.width, layout.height), resample=Image.Resampling.BICUBIC
    )
    pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255
    mean = np.asarray(args.image_mean, dtype=np.float32)[:, None, None]
    std = np.asarray(args.image_std, dtype=np.float32)[:, None, None]
    pixels = (pixels - mean) / std
    patch, merge = args.patch_size, args.spatial_merge_size
    channels = pixels.shape[0]
    # (llm_h, llm_w, block row, block column, channel, patch row, patch column)
    blocks = pixels.reshape(
        channels, layout.llm_h, merge, patch, layout.llm_w, merge, patch
    ).transpose(1, 4, 2, 5, 0, 3, 6)
    frames = np.broadcast_to(
        blocks[:, :, :, :, :, None],
        (*blocks.shape[:5], args.temporal_patch_size, patch, patch),
    )
    return (
        np.ascontiguousarray(frames).reshape(layout.grid_h * layout.grid_w, -1),
        layout,
    )


def rope_positions(
    segments: Sequence[int | ImageLayout], start: int = 0
) -> tuple[npt.NDArray[np.int64], int]:
    """The text model's three rotary positions for each token of a prompt, `[3, tokens]`,
    and the position the token after it has. A segment is a run of that many text tokens,
    or an image's tokens. `start` is the position of the first token, for a prompt that is
    taken up part of the way through."""
    position = start
    parts: list[npt.NDArray[np.int64]] = []
    for segment in segments:
        if isinstance(segment, int):
            run = np.arange(position, position + segment, dtype=np.int64)
            parts.append(np.broadcast_to(run, (3, segment)))
            position += segment
            continue
        rows, columns = np.meshgrid(
            np.arange(segment.llm_h, dtype=np.int64),
            np.arange(segment.llm_w, dtype=np.int64),
            indexing="ij",
        )
        frame = np.zeros_like(rows)
        parts.append(
            np.stack([frame, rows, columns]).reshape(3, segment.n_tokens) + position
        )
        position += segment.n_positions
    if not parts:
        return np.zeros((3, 0), dtype=np.int64), position
    return np.concatenate(parts, axis=1), position


def _block_order(layout: ImageLayout, merge: int) -> tuple[npt.NDArray[np.int64], ...]:
    """The row and the column of each patch, in the order the tower takes them."""
    rows, columns = np.meshgrid(
        np.arange(layout.grid_h, dtype=np.int64),
        np.arange(layout.grid_w, dtype=np.int64),
        indexing="ij",
    )
    shape = (layout.llm_h, merge, layout.llm_w, merge)
    return tuple(
        axis.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)
        for axis in (rows, columns)
    )


def _resampling(
    index: npt.NDArray[np.int64], size: int, side: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """Along one axis: the two of a table's `side` entries that each of `size` places lies
    between, and how much of each it takes. The places' ends are the table's ends."""
    source = (
        index.astype(np.float32) * np.float32(side - 1) / np.float32(max(size - 1, 1))
    )
    below = np.floor(source)
    offsets = np.arange(2)
    taps = np.clip(below.astype(np.int64)[:, None] + offsets, 0, side - 1)
    distance = np.abs(source[:, None] - below[:, None] - offsets.astype(np.float32))
    return taps, np.clip(1 - distance, 0, None).astype(np.float32)


def _rotate_half(x: mx.array) -> mx.array:
    x1, x2 = mx.split(x, 2, axis=-1)
    return mx.concatenate([-x2, x1], axis=-1)


class PatchEmbed(nn.Module):
    """The convolution of the release, whose stride is its kernel, over patches that come
    already cut: a matrix product. A row of its weight is a patch as image_patches lays one
    out, channels, frames, rows, columns."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        patch_dims = args.in_channels * args.temporal_patch_size * args.patch_size**2
        self.proj = nn.Linear(patch_dims, args.hidden_size)

    def __call__(self, patches: mx.array) -> mx.array:
        return self.proj(patches.astype(self.proj.weight.dtype))


class Attention(nn.Module):
    """Every patch of an image attends to every other."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.num_heads = args.num_heads
        self.head_dim = args.hidden_size // args.num_heads
        self.qkv = nn.Linear(args.hidden_size, args.hidden_size * 3)
        self.proj = nn.Linear(args.hidden_size, args.hidden_size)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        n = x.shape[0]
        qkv = self.qkv(x).reshape(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        wide_q, wide_k = q.astype(mx.float32), k.astype(mx.float32)
        q = (wide_q * cos + _rotate_half(wide_q) * sin).astype(x.dtype)
        k = (wide_k * cos + _rotate_half(wide_k) * sin).astype(x.dtype)
        # [1, heads, n, head_dim]
        q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5)
        return self.proj(out[0].transpose(1, 0, 2).reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.linear_fc1 = nn.Linear(args.hidden_size, args.intermediate_size)
        self.linear_fc2 = nn.Linear(args.intermediate_size, args.hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        # gelu_pytorch_tanh
        return self.linear_fc2(nn.gelu_approx(self.linear_fc1(x)))


class Block(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.norm1 = nn.LayerNorm(args.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(args.hidden_size, eps=1e-6)
        self.attn = Attention(args)
        self.mlp = MLP(args)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    """Folds each block of spatial_merge_size squared patches, which are next to each
    other in the tower's order, into one row of the text model's width."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.block_dims = args.hidden_size * args.spatial_merge_size**2
        self.norm = nn.LayerNorm(args.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.block_dims, self.block_dims)
        self.linear_fc2 = nn.Linear(self.block_dims, args.out_hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x).reshape(-1, self.block_dims)
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


class VisionTower(nn.Module):
    """One image's patches in, its image tokens' rows out."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.args = args
        self.patch_embed = PatchEmbed(args)
        self.pos_embed = nn.Embedding(args.num_position_embeddings, args.hidden_size)
        self.blocks = [Block(args) for _ in range(args.depth)]
        self.merger = PatchMerger(args)

    def _learned_positions(self, layout: ImageLayout) -> mx.array:
        """The learned positions, a square table, resampled to the image's grid: bilinear,
        the grid's corners the table's corners."""
        side = int(self.args.num_position_embeddings**0.5)
        rows, columns = _block_order(layout, self.args.spatial_merge_size)
        row_taps, row_weights = _resampling(rows, layout.grid_h, side)
        column_taps, column_weights = _resampling(columns, layout.grid_w, side)
        indices = (row_taps[:, :, None] * side + column_taps[:, None, :]).reshape(-1, 4)
        weights = (row_weights[:, :, None] * column_weights[:, None, :]).reshape(-1, 4)
        taken = self.pos_embed(mx.array(indices))
        return (taken * mx.array(weights)[:, :, None].astype(taken.dtype)).sum(axis=1)

    def _rotary(self, layout: ImageLayout) -> tuple[mx.array, mx.array]:
        """The rotary angles of each patch, `[patches, 1, head_dim]`: a quarter of the
        head's dimensions turn with the patch's row, a quarter with its column, and the
        other half the same again."""
        spatial = self.args.hidden_size // self.args.num_heads // 2
        inv_freq = 1.0 / (
            _ROPE_THETA ** (np.arange(0, spatial, 2, dtype=np.float32) / spatial)
        )
        rows, columns = _block_order(layout, self.args.spatial_merge_size)
        positions = np.stack([rows, columns], axis=-1).astype(np.float32)
        angles = (positions[:, :, None] * inv_freq).reshape(positions.shape[0], -1)
        angles = np.concatenate([angles, angles], axis=-1)[:, None]
        return mx.array(np.cos(angles)), mx.array(np.sin(angles))

    def __call__(self, patches: mx.array, layout: ImageLayout) -> mx.array:
        """`[llm_h * llm_w, out_hidden_size]`, in reading order."""
        x = self.patch_embed(patches)
        x = x + self._learned_positions(layout).astype(x.dtype)
        cos, sin = self._rotary(layout)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.merger(x)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """The tower's weights out of a checkpoint's, whichever of the three names it has
        them under, with the patch embedding's weight as a matrix. mlx-lm's conversions
        (mlx-community/Qwen4-35B-A3B-{3,4,6}bit) have it so. The release has a torch
        convolution's, `[out, channels, frames, rows, columns]`, which is that matrix
        unflattened; other conversions have an MLX convolution's, `[out, frames, rows,
        columns, channels]`. Everything else of the checkpoint is left out."""
        args = self.args
        as_mlx = (
            args.temporal_patch_size,
            args.patch_size,
            args.patch_size,
            args.in_channels,
        )
        ours: dict[str, mx.array] = {}
        for key, tensor in weights.items():
            prefix = next((p for p in _WEIGHT_PREFIXES if key.startswith(p)), None)
            if prefix is None:
                continue
            name, value = key.removeprefix(prefix), tensor
            if name == "patch_embed.proj.weight":
                if tuple(value.shape[1:]) == as_mlx:
                    # The channels back to where torch has them
                    value = value.transpose(0, 4, 1, 2, 3)
                value = value.reshape(value.shape[0], -1)
            ours[name] = value
        return ours
