"""Prompts with images for a model of the Qwen family held against transformers' whole
model: the tiny tower's shape, a prompt's tokens and patches, and the reference's logits."""

from typing import Any

import mlx.core as mx
import numpy as np
import torch

from exo.engine.models.qwen3.vision import ImageLayout, VisionArgs, VisionTower

IMAGE_TOKEN = 60
VISION = VisionArgs(
    depth=2,
    hidden_size=32,
    num_heads=4,
    intermediate_size=48,
    patch_size=4,
    out_hidden_size=32,
    num_position_embeddings=25,
)
# Fed to a model one at a time after its prompt
DECODED = [20, 21, 22, 23]

Segments = list[list[int] | ImageLayout]


def layout_of(grid_h: int, grid_w: int) -> ImageLayout:
    return ImageLayout(
        height=grid_h * VISION.patch_size,
        width=grid_w * VISION.patch_size,
        grid_h=grid_h,
        grid_w=grid_w,
        llm_h=grid_h // VISION.spatial_merge_size,
        llm_w=grid_w // VISION.spatial_merge_size,
    )


def image_prompt(
    segments: Segments, seed: int
) -> tuple[list[int], list[int], list[np.ndarray], list[ImageLayout]]:
    """A prompt's tokens and token types (1: an image's), and its images' patches."""
    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    types: list[int] = []
    patches: list[np.ndarray] = []
    layouts: list[ImageLayout] = []
    patch_dims = VISION.in_channels * VISION.temporal_patch_size * VISION.patch_size**2
    for segment in segments:
        if isinstance(segment, ImageLayout):
            tokens += [IMAGE_TOKEN] * segment.n_tokens
            types += [1] * segment.n_tokens
            layouts.append(segment)
            patches.append(
                rng.standard_normal(
                    (segment.grid_h * segment.grid_w, patch_dims), np.float32
                )
            )
        else:
            tokens += segment
            types += [0] * len(segment)
    return tokens, types, patches, layouts


def reference_logits(
    reference: Any,
    tokens: list[int],
    types: list[int],
    patches: list[np.ndarray],
    layouts: list[ImageLayout],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The reference's logits at every position of the prompt, and after each of DECODED
    fed to it one at a time."""
    with torch.inference_mode():
        out = reference(
            input_ids=torch.tensor([tokens]),
            pixel_values=torch.from_numpy(np.concatenate(patches)),
            image_grid_thw=torch.tensor(
                [[1, layout.grid_h, layout.grid_w] for layout in layouts]
            ),
            mm_token_type_ids=torch.tensor([types]),
            use_cache=True,
        )
        prompt_logits = out.logits[0].numpy()
        decoded: list[np.ndarray] = []
        cache = out.cache
        for token in DECODED:
            out = reference(
                input_ids=torch.tensor([[token]]),
                cache=cache,
                use_cache=True,
            )
            cache = out.cache
            decoded.append(out.logits[0, -1].numpy())
    return prompt_logits, decoded


def prompt_embeddings(
    model: Any,
    tower: VisionTower,
    tokens: list[int],
    patches: list[np.ndarray],
    layouts: list[ImageLayout],
) -> mx.array:
    """The prompt's embeddings, `[1, tokens, hidden]`: an image token's is the tower's row
    for it, in order."""
    embedded = model.model.embed_tokens(mx.array(tokens))
    rows = mx.concatenate(
        [
            tower(mx.array(image), layout)
            for image, layout in zip(patches, layouts, strict=True)
        ]
    )
    is_image = np.array(tokens) == IMAGE_TOKEN
    index = mx.array(np.cumsum(is_image) - 1)
    return mx.where(mx.array(is_image)[:, None], rows[index], embedded)[None]


def segment_lengths(segments: Segments) -> list[int | ImageLayout]:
    return [s if isinstance(s, ImageLayout) else len(s) for s in segments]


def greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)
