"""DeepSeek-V4.1's vision path, for MLX: how an image is laid out among the prompt's tokens,
the patches it is cut into, and the tower and aligner that turn them into the rows the text
model reads in place of token embeddings.

Provenance: inference/vision.py and inference/image_processor.py of
https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash at revision
314113f8a7dadb388215396ba5fbee2c610a04d6, MIT licence, Copyright (c) 2023 DeepSeek. Both are
kept as they are in tests/references/deepseek_v41, and tests/test_deepseek_v41_vision.py
holds this file against them: the layout for a sweep of image sizes, the patches of images,
and the tower's output from the same weights.

What an image becomes. It is resized to a grid of patch_size pixels, `n_vit_h x n_vit_w`
patches, which the tower attends over all at once; the aligner folds every downsample_ratio
squared of them into one row, `n_llm_h x n_llm_w` rows. In the prompt it takes

    IMAGE_START, (IMAGE x n_llm_w, IMAGE_NEW_LINE) x n_llm_h, IMAGE_END

positions. Every one of them carries the same token id (the config's image_token_id): only
these token types tell them apart. The IMAGE positions take the aligner's rows in reading
order; the three delimiters take embeddings the text model has learned (its `image_start`,
`image_end` and `image_newline`), so they are not this file's.

The names of the modules' parameters are the checkpoint's, under `vision.` and `aligner.`.
"""

import math
from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any, Final, Self, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
from mlx import nn
from PIL import Image, ImageOps

# A position's token type; TEXT for every position outside an image's span
TEXT: Final = -1
IMAGE_START: Final = 0
IMAGE: Final = 1
IMAGE_NEW_LINE: Final = 2
IMAGE_END: Final = 3

# What an image is padded with to its grid's aspect ratio
_PAD_COLOUR: Final = (127, 127, 127)


@dataclass(frozen=True)
class VisionArgs:
    """A checkpoint's config.json vision_config, and the width of the text model."""

    num_hidden_layers: int = 32
    hidden_size: int = 1024
    num_attention_heads: int = 16
    intermediate_size: int = 2816
    patch_size: int = 14
    rope_theta: float = 10000.0
    downsample_ratio: int = 3
    max_image_tokens: int = 1024
    min_pixels: int = 544 * 544
    max_wh_ratio: int | None = None
    # The text model's hidden_size: the width of the aligner's rows
    text_hidden_size: int = 5120

    @classmethod
    def from_config(cls, config: dict[str, object]) -> Self:
        """From a checkpoint's whole config.json."""
        vision = cast(dict[str, object], config["vision_config"])
        text = cast(dict[str, object], config.get("text_config", config))
        names = {field.name for field in fields(cls)} - {"text_hidden_size"}
        given = {name: vision[name] for name in names if name in vision}
        return cls(
            **cast(dict[str, Any], given),
            text_hidden_size=cast(int, text["hidden_size"]),
        )


@dataclass(frozen=True)
class ImageLayout:
    """Where an image of some size goes: the pixels it is resized to, and its two grids."""

    # The size in pixels the tower sees, a multiple of patch_size each way
    height: int
    width: int
    # The tower's patches
    n_vit_h: int
    n_vit_w: int
    # The aligner's rows
    n_llm_h: int
    n_llm_w: int

    @property
    def n_tokens(self) -> int:
        """The positions the image takes in a prompt, its delimiters among them."""
        return num_image_tokens(self.n_llm_h, self.n_llm_w)

    def token_types(self) -> list[int]:
        """The token type of each of those positions, in order."""
        row = [IMAGE] * self.n_llm_w + [IMAGE_NEW_LINE]
        return [IMAGE_START, *(row * self.n_llm_h), IMAGE_END]


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def _llm_grid(height: int, width: int, args: VisionArgs) -> tuple[int, int]:
    """The rows the aligner makes of a patch grid of this size in pixels."""
    return (
        math.ceil((height // args.patch_size) / args.downsample_ratio),
        math.ceil((width // args.patch_size) / args.downsample_ratio),
    )


def _largest_fitting_size(height: int, width: int, args: VisionArgs) -> tuple[int, int]:
    """The largest size in pixels, of the image's aspect ratio, whose rows fit in
    max_image_tokens."""
    patch, budget = args.patch_size, args.max_image_tokens
    ratio = height / width
    max_w = math.sqrt((budget - 2) / ratio + 0.25) - 0.5
    max_h = max_w * ratio
    cell = patch * args.downsample_ratio
    if max_w < 1.0:  # very tall: a single column
        return (budget - 2) // 2 * cell, cell
    if max_h < 1.0:  # very wide: a single row
        return cell, (budget - 3) * cell
    scale = min(
        math.floor(max_w) * cell / width,
        math.floor(max_h) * cell / height,
    )
    return (
        math.floor(height * scale / patch) * patch,
        math.floor(width * scale / patch) * patch,
    )


def plan_image(width: int, height: int, args: VisionArgs) -> ImageLayout:
    """The layout of an image of this size in pixels. It depends on nothing else, so a
    prompt's tokens are known before its images are read any further than their sizes."""
    patch = args.patch_size
    if args.max_wh_ratio is not None and width > height * args.max_wh_ratio:
        width = height * args.max_wh_ratio
    if 0 < width * height < args.min_pixels:
        ratio = (args.min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / patch) * patch
    best_height = math.ceil(height / patch) * patch
    n_llm_h, n_llm_w = _llm_grid(best_height, best_width, args)
    if num_image_tokens(n_llm_h, n_llm_w) > args.max_image_tokens:
        best_height, best_width = _largest_fitting_size(height, width, args)
        n_llm_h, n_llm_w = _llm_grid(best_height, best_width, args)
        assert num_image_tokens(n_llm_h, n_llm_w) <= args.max_image_tokens
    return ImageLayout(
        height=best_height,
        width=best_width,
        n_vit_h=best_height // patch,
        n_vit_w=best_width // patch,
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
    )


def image_patches(
    image: Image.Image, args: VisionArgs
) -> tuple[npt.NDArray[np.float32], ImageLayout]:
    """An RGB image as the tower's patches, `[n_vit_h * n_vit_w, 3 * patch * patch]` in
    reading order, each a patch's channels, then rows, then columns; values in [-1, 1]."""
    assert image.mode == "RGB", image.mode
    patch = args.patch_size
    layout = plan_image(image.width, image.height, args)
    size = (layout.width, layout.height)
    if (
        args.max_wh_ratio is not None
        and image.width >= args.max_wh_ratio * image.height
    ):
        image = image.resize(size)
    else:
        image = ImageOps.pad(image, size, color=_PAD_COLOUR)
    pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
    pixels = ((pixels - 0.5) / 0.5).astype(np.float32)
    patches = (
        pixels.reshape(3, layout.n_vit_h, patch, layout.n_vit_w, patch)
        .transpose(1, 3, 0, 2, 4)
        .reshape(layout.n_vit_h * layout.n_vit_w, 3 * patch * patch)
    )
    return patches, layout


@lru_cache(8)
def _rotary_cos_sin(
    n_h: int, n_w: int, dim: int, theta: float
) -> tuple[mx.array, mx.array]:
    """The 2D rotary angles of a grid's patches, `[n_h * n_w, 1, dim]` each: the first half
    of dim turns with a patch's row, the second with its column."""
    inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    rows = np.broadcast_to(np.arange(n_h)[:, None], (n_h, n_w))
    columns = np.broadcast_to(np.arange(n_w)[None, :], (n_h, n_w))
    positions = np.stack([rows, columns], axis=-1).reshape(-1, 2, 1)
    angles = (positions.astype(np.float32) * inv_freq).reshape(n_h * n_w, -1)
    return mx.array(np.cos(angles))[:, None], mx.array(np.sin(angles))[:, None]


def _apply_rotary(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    x1, x2 = mx.split(x.astype(mx.float32), 2, axis=-1)
    turned = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return turned.astype(x.dtype)


class RMSNorm(nn.Module):
    """Computed in float32, whatever the tower's dtype"""

    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        wide = x.astype(mx.float32)
        wide = wide * mx.rsqrt(wide.square().mean(-1, keepdims=True) + self.eps)
        return (self.weight.astype(mx.float32) * wide).astype(x.dtype)


class PatchEmbed(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.proj = nn.Linear(3 * args.patch_size**2, args.hidden_size)

    def __call__(self, patches: mx.array) -> mx.array:
        return self.proj(patches)


class Attention(nn.Module):
    """Every patch of an image attends to every other."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.head_dim = args.hidden_size // args.num_attention_heads
        self.wqkv = nn.Linear(args.hidden_size, 3 * args.hidden_size)
        self.wo = nn.Linear(args.hidden_size, args.hidden_size)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        n = x.shape[0]
        q, k, v = (
            t.reshape(n, self.n_heads, self.head_dim)
            for t in mx.split(self.wqkv(x), 3, axis=-1)
        )
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        # [1, heads, n, head_dim]
        q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5)
        return self.wo(out[0].transpose(1, 0, 2).reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.w1 = nn.Linear(args.hidden_size, 2 * args.intermediate_size, bias=False)
        self.w2 = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.w1(x), 2, axis=-1)
        return self.w2(nn.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.norm1 = RMSNorm(args.hidden_size)
        self.attn = Attention(args)
        self.norm2 = RMSNorm(args.hidden_size)
        self.mlp = MLP(args)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """The tower: one image's patches in, one row for each out. The checkpoint's `vision.`"""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.rope_dim = args.hidden_size // args.num_attention_heads // 2
        self.rope_theta = args.rope_theta
        self.patch_embed = PatchEmbed(args)
        self.blocks = [Block(args) for _ in range(args.num_hidden_layers)]
        self.norm = RMSNorm(args.hidden_size)

    def __call__(self, patches: mx.array, n_h: int, n_w: int) -> mx.array:
        x = self.patch_embed(patches)
        cos, sin = _rotary_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class Aligner(nn.Module):
    """Folds each downsample_ratio squared of the tower's rows into one row of the text
    model's width. The checkpoint's `aligner.`"""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.downsample_ratio = args.downsample_ratio
        in_dims = args.hidden_size * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dims, args.text_hidden_size)
        self.w2 = nn.Linear(args.text_hidden_size, args.text_hidden_size)

    def __call__(self, x: mx.array, n_h: int, n_w: int) -> mx.array:
        r = self.downsample_ratio
        # A grid that is not a multiple of r is filled out with zeros below and to the right
        x = mx.pad(x.reshape(n_h, n_w, -1), [(0, -n_h % r), (0, -n_w % r), (0, 0)])
        rows, columns, dims = x.shape[0] // r, x.shape[1] // r, x.shape[2]
        # A cell's values: a channel's r by r patches, then the next channel's
        x = x.reshape(rows, r, columns, r, dims).transpose(0, 2, 4, 1, 3)
        return self.w2(nn.gelu(self.w1(x.reshape(rows * columns, dims * r * r))))


class VisionEncoder(nn.Module):
    """The tower and the aligner as the checkpoint names them, at its root."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.args = args
        self.vision = ViT(args)
        self.aligner = Aligner(args)

    def __call__(self, patches: mx.array, layout: ImageLayout) -> mx.array:
        """The rows of an image's IMAGE positions, `[n_llm_h * n_llm_w, text_hidden_size]`
        in reading order."""
        n_h, n_w = layout.n_vit_h, layout.n_vit_w
        dtype = self.vision.patch_embed.proj.weight.dtype
        return self.aligner(self.vision(patches.astype(dtype), n_h, n_w), n_h, n_w)
