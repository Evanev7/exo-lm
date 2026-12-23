"""The vision path of Qwen3.5 to Qwen4 held against transformers': where an image goes, the
patches it is cut into, what the tower makes of them from the same weights, and the
positions the text model is then given.

The tower's weights are random and the tower is small. What is compared is the arithmetic,
which is the same at any size. That the released checkpoints' tensors are the tower's is
checked by name and shape against their fixture.
"""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
from PIL import Image
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
    smart_resize,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Model,
    Qwen3_5VisionModel,
)

from exo.engine.models.qwen3.vision import (
    ImageLayout,
    VisionArgs,
    VisionTower,
    image_patches,
    plan_image,
    rope_positions,
)

FIXTURES = Path(__file__).parent / "fixtures"

# preprocessor_config.json of Qwen/Qwen3.6-35B-A3B, whole. Qwen/Qwen3.6-27B's is the same.
PREPROCESSOR: dict[str, object] = {
    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
}
RELEASED = VisionArgs()
# A budget small enough for a test's image to be past it
SMALL = VisionArgs(min_pixels=64 * 64, max_pixels=256 * 256)

RELEASES = [
    "Qwen__Qwen3.5-35B-A3B",
    "Qwen__Qwen3.6-35B-A3B",
    "Qwen__Qwen3.8-Flash-Next",
    "Qwen__Qwen4-35B-A3B",
    "mlx-community__Qwen4-35B-A3B-4bit",
]


def _config(release: str) -> dict[str, object]:
    return cast(
        dict[str, object], json.loads((FIXTURES / release / "config.json").read_text())
    )


@pytest.mark.parametrize("release", RELEASES)
def test_every_release_has_the_one_tower(release: str) -> None:
    config = _config(release)
    args = VisionArgs.from_config(config, PREPROCESSOR)
    text = cast(dict[str, object], config["text_config"])
    assert args.out_hidden_size == text["hidden_size"]
    # Nothing but the text model's width differs from one release to the next
    assert args == VisionArgs(out_hidden_size=args.out_hidden_size)


def test_a_tower_that_feeds_the_text_model_from_inside_is_refused() -> None:
    config = _config(RELEASES[0])
    vision = cast(dict[str, object], config["vision_config"])
    config["vision_config"] = {**vision, "deepstack_visual_indexes": [8, 16, 24]}
    with pytest.raises(ValueError, match="deepstack_visual_indexes"):
        VisionArgs.from_config(config, PREPROCESSOR)


# Around the least and the most pixels, at multiples of a merger's block (32 pixels) and
# halfway between them, where the rounding turns
_EDGES = [1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 255, 256, 257, 1000, 4095, 4096, 4097]
_FAR = [5000, 10000]
SIZES = [
    *itertools.product(_EDGES, _EDGES),
    *itertools.product(_FAR, _EDGES),
    *itertools.product(_EDGES, _FAR),
    *itertools.product(_FAR, _FAR),
]


@pytest.mark.parametrize("args", [RELEASED, SMALL])
def test_an_image_is_laid_out_as_the_reference_lays_it_out(args: VisionArgs) -> None:
    factor = args.patch_size * args.spatial_merge_size
    refused = 0
    for width, height in SIZES:
        try:
            theirs = smart_resize(
                height, width, factor, args.min_pixels, args.max_pixels
            )
        except ValueError:
            refused += 1
            with pytest.raises(ValueError, match="200 times"):
                plan_image(width, height, args)
            continue
        layout = plan_image(width, height, args)
        assert (layout.height, layout.width) == theirs, (width, height)
        assert layout.grid_h * args.patch_size == layout.height
        assert layout.grid_w * args.patch_size == layout.width
        assert layout.llm_h * args.spatial_merge_size == layout.grid_h
        assert layout.llm_w * args.spatial_merge_size == layout.grid_w
    # Both kinds of size are among them
    assert 0 < refused < len(SIZES)


def _noise(width: int, height: int, seed: int) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return Image.fromarray(pixels, "RGB")


# Scaled up to the least pixels, as it is, rounded each way, and scaled down to the most
PATCH_CASES = [
    (RELEASED, 60, 40),
    (RELEASED, 320, 256),
    (RELEASED, 333, 271),
    (RELEASED, 271, 333),
    (SMALL, 500, 300),
]


@pytest.mark.parametrize(("args", "width", "height"), PATCH_CASES)
def test_an_image_is_cut_into_the_references_patches(
    args: VisionArgs, width: int, height: int
) -> None:
    image = _noise(width, height, seed=width * 10007 + height)
    processor = Qwen2VLImageProcessorPil(
        **{
            **PREPROCESSOR,
            "size": {
                "shortest_edge": args.min_pixels,
                "longest_edge": args.max_pixels,
            },
        }
    )

    patches, layout = image_patches(image, args)
    theirs = processor(images=[image], return_tensors="np")

    assert theirs["image_grid_thw"].tolist() == [[1, layout.grid_h, layout.grid_w]]
    assert patches.shape == theirs["pixel_values"].shape
    np.testing.assert_allclose(patches, theirs["pixel_values"], rtol=0, atol=1e-6)


TINY = VisionArgs(
    depth=2,
    hidden_size=32,
    num_heads=4,
    intermediate_size=48,
    patch_size=4,
    out_hidden_size=40,
    # A table of 5 by 5 learned positions
    num_position_embeddings=25,
)


def _reference_tower(args: VisionArgs, seed: int) -> Any:
    """transformers' tower, every parameter random (its norms' too, which start as ones
    and zeros)."""
    torch.manual_seed(seed)
    tower: Any = Qwen3_5VisionModel(
        Qwen3_5VisionConfig(
            depth=args.depth,
            hidden_size=args.hidden_size,
            num_heads=args.num_heads,
            intermediate_size=args.intermediate_size,
            in_channels=args.in_channels,
            patch_size=args.patch_size,
            temporal_patch_size=args.temporal_patch_size,
            spatial_merge_size=args.spatial_merge_size,
            out_hidden_size=args.out_hidden_size,
            num_position_embeddings=args.num_position_embeddings,
        )
    )
    tower.eval()
    for parameter in tower.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    return tower


def _released(tower: Any) -> dict[str, mx.array]:
    """The tower's weights as a release's checkpoint has them, among its other tensors."""
    weights = {
        f"model.visual.{name}": mx.array(tensor.numpy())
        for name, tensor in tower.state_dict().items()
    }
    weights["model.language_model.embed_tokens.weight"] = mx.zeros((4, 4))
    return weights


def _converted(tower: Any, prefix: str) -> dict[str, mx.array]:
    """As an MLX conversion has them: under another name, the patch embedding's weight as
    MLX keeps a convolution's."""
    weights: dict[str, mx.array] = {}
    for name, tensor in tower.state_dict().items():
        value = mx.array(tensor.numpy())
        if name == "patch_embed.proj.weight":
            value = value.transpose(0, 2, 3, 4, 1)
        weights[f"{prefix}{name}"] = value
    weights["language_model.model.embed_tokens.weight"] = mx.zeros((4, 4))
    return weights


def _flattened(tower: Any) -> dict[str, mx.array]:
    """As mlx-lm's conversions have them: the release's, the patch embedding a matrix."""
    weights = {
        name.replace("model.visual.", "model.vision_tower."): value
        for name, value in _released(tower).items()
    }
    name = "model.vision_tower.patch_embed.proj.weight"
    weights[name] = weights[name].reshape(weights[name].shape[0], -1)
    return weights


def _loaded(args: VisionArgs, weights: dict[str, mx.array]) -> VisionTower:
    tower = VisionTower(args)
    tower.load_weights(list(tower.sanitize(weights).items()), strict=True)
    return tower


def _layout(grid_h: int, grid_w: int, args: VisionArgs) -> ImageLayout:
    return ImageLayout(
        height=grid_h * args.patch_size,
        width=grid_w * args.patch_size,
        grid_h=grid_h,
        grid_w=grid_w,
        llm_h=grid_h // args.spatial_merge_size,
        llm_w=grid_w // args.spatial_merge_size,
    )


# Wider than tall and taller than wide, so that a row taken for a column shows; smaller
# and larger than the table of learned positions; a single block
GRIDS = [(2, 2), (4, 6), (6, 4), (2, 10), (12, 8)]
LAYOUTS = [
    pytest.param(_released, id="released"),
    pytest.param(_flattened, id="flattened"),
    pytest.param(lambda tower: _converted(tower, "vision_tower."), id="vision_tower"),
    pytest.param(
        lambda tower: _converted(tower, "model.vision_tower."), id="model.vision_tower"
    ),
]


@pytest.mark.parametrize("checkpoint", LAYOUTS)
@pytest.mark.parametrize(("grid_h", "grid_w"), GRIDS)
def test_the_tower_computes_what_the_reference_does(
    grid_h: int, grid_w: int, checkpoint: Any
) -> None:
    reference = _reference_tower(TINY, seed=0)
    tower = _loaded(TINY, checkpoint(reference))
    layout = _layout(grid_h, grid_w, TINY)
    rng = np.random.default_rng(grid_h * 100 + grid_w)
    patch_dims = TINY.in_channels * TINY.temporal_patch_size * TINY.patch_size**2
    patches = rng.standard_normal((grid_h * grid_w, patch_dims), np.float32)

    ours = np.asarray(tower(mx.array(patches), layout))
    with torch.inference_mode():
        theirs = reference(
            torch.from_numpy(patches), grid_thw=torch.tensor([[1, grid_h, grid_w]])
        ).pooler_output.numpy()

    assert ours.shape == (layout.n_tokens, TINY.out_hidden_size)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize(
    "checkpoint",
    [
        "Qwen__Qwen4-35B-A3B",
        "Qwen__Qwen3.8-Flash-Next",
        "mlx-community__Qwen4-35B-A3B-4bit",
        "mlx-community__Qwen4-35B-A3B-8bit",
        "mlx-community__Qwen4-35B-A3B-oQ4e-mtp",
    ],
)
def test_the_towers_parameters_are_a_checkpoints(checkpoint: str) -> None:
    """By name and shape, against the tensors of a release and of its conversions. A
    fixture keeps the first of the tower's blocks, as it does of every run of numbered
    layers."""
    args = VisionArgs.from_config(_config(checkpoint), PREPROCESSOR)
    listed = cast(
        dict[str, tuple[str, list[int]]],
        json.loads((FIXTURES / checkpoint / "weights.json").read_text()),
    )
    tower = VisionTower(args)
    theirs = tower.sanitize(
        {
            name: mx.zeros(shape, dtype=mx.bool_)
            for name, (_, shape) in listed.items()
            if "visual." in name or "vision_tower." in name
        }
    )
    ours = {
        name: tuple(value.shape)
        for name, value in tree_flatten(tower.parameters())
        if not name.startswith("blocks.") or name.startswith("blocks.0.")
    }
    assert ours == {name: tuple(value.shape) for name, value in theirs.items()}


def _reference_positions(
    segments: list[int | ImageLayout], args: VisionArgs
) -> tuple[np.ndarray, int]:
    """transformers' get_rope_index for one prompt of these segments. It is a method of
    the whole model, of which it reads the merge size alone."""
    merge = args.spatial_merge_size
    types: list[int] = []
    grids: list[list[int]] = []
    for segment in segments:
        if isinstance(segment, int):
            types += [0] * segment
        else:
            types += [1] * segment.n_tokens
            grids.append([1, segment.grid_h, segment.grid_w])
    model = SimpleNamespace(
        config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=merge)),
        get_vision_position_ids=lambda *a, **k: Qwen3_5Model.get_vision_position_ids(
            cast(Any, None), *a, **k
        ),
    )
    get_rope_index: Any = Qwen3_5Model.get_rope_index
    positions, delta = get_rope_index(
        model,
        torch.zeros((1, len(types)), dtype=torch.long),
        mm_token_type_ids=torch.tensor([types]),
        image_grid_thw=torch.tensor(grids) if grids else None,
    )
    return positions[:, 0].numpy(), int(delta.item()) + len(types)


_WIDE = _layout(4, 12, RELEASED)
_TALL = _layout(10, 2, RELEASED)
_ONE = _layout(2, 2, RELEASED)
# Never two images with no token between them: the reference takes a run of image tokens
# for one image, and a prompt never has one (each image is between its own
# <|vision_start|> and <|vision_end|>)
PROMPTS: list[list[int | ImageLayout]] = [
    [7],
    [3, _WIDE, 5],
    [_TALL, 4],
    [2, _WIDE, 1, _TALL, 6],
    [2, _ONE, 1, _ONE, 3],
    [4, _WIDE],
]


@pytest.mark.parametrize("segments", PROMPTS)
def test_the_text_models_positions_are_the_references(
    segments: list[int | ImageLayout],
) -> None:
    ours, after = rope_positions(segments)
    theirs, their_after = _reference_positions(segments, RELEASED)
    np.testing.assert_array_equal(ours, theirs)
    assert after == their_after


def test_a_prompt_taken_up_part_of_the_way_has_the_positions_it_had() -> None:
    whole, after = rope_positions([2, _WIDE, 1, _TALL, 6])
    head, at = rope_positions([2, _WIDE, 1])
    tail, tail_after = rope_positions([_TALL, 6], start=at)
    np.testing.assert_array_equal(np.concatenate([head, tail], axis=1), whole)
    assert tail_after == after
