"""DeepSeek-V4.1's vision path held against DeepSeek's own (tests/references/deepseek_v41):
where an image goes, the patches it is cut into, and what the tower and aligner make of them
from the same weights.

The weights are random and the tower is small. What is compared is the arithmetic, which is
the same at any size; nothing here says the real checkpoint's weights load.
"""

import importlib.util
import io
import itertools
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
from PIL import Image

from exo.engine.models.deepseek_v41.vision import (
    ImageLayout,
    VisionArgs,
    VisionEncoder,
    image_patches,
    plan_image,
)

_REFERENCE = Path(__file__).parent / "references" / "deepseek_v41"


def _reference(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"deepseek_v41_reference_{name}", _REFERENCE / f"{name}.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference_vision: Any = _reference("vision")
reference_images: Any = _reference("image_processor")


def _reference_args(args: VisionArgs) -> SimpleNamespace:
    """The reference's names for a VisionArgs (its inference/config.json's)."""
    return SimpleNamespace(
        dim=args.text_hidden_size,
        vision_n_layers=args.num_hidden_layers,
        vision_dim=args.hidden_size,
        vision_n_heads=args.num_attention_heads,
        vision_inter_dim=args.intermediate_size,
        vision_patch_size=args.patch_size,
        vision_rope_theta=args.rope_theta,
        vision_downsample_ratio=args.downsample_ratio,
        vision_max_n_token=args.max_image_tokens,
        vision_min_pixels=args.min_pixels,
        vision_max_wh_ratio=args.max_wh_ratio,
    )


# The released checkpoint's, and ones that take the paths it does not: an aspect ratio
# that is cut off, a budget small enough for the single row and the single column
RELEASED = VisionArgs()
LAYOUT_ARGS = [
    RELEASED,
    VisionArgs(max_wh_ratio=4),
    VisionArgs(max_image_tokens=16, min_pixels=28 * 28),
    VisionArgs(patch_size=16, downsample_ratio=2, max_image_tokens=256, min_pixels=0),
]
# Sizes around every threshold of the released config: below min_pixels, at multiples of
# the patch and one off them, past the token budget, and far from square both ways
_EDGES = [1, 2, 13, 14, 15, 41, 42, 43, 100, 543, 544, 545, 1000, 1343, 1344, 1345]
_FAR = [2000, 4096, 10000]
SIZES = [
    *itertools.product(_EDGES, _EDGES),
    *itertools.product(_FAR, _EDGES),
    *itertools.product(_EDGES, _FAR),
    *itertools.product(_FAR, _FAR),
]


@pytest.mark.parametrize("args", LAYOUT_ARGS)
def test_an_image_is_laid_out_as_the_reference_lays_it_out(args: VisionArgs) -> None:
    for width, height in SIZES:
        layout = plan_image(width, height, args)
        n_llm_h, n_llm_w, best_height, best_width = reference_images.plan_image_grid(
            width, height, _reference_args(args)
        )
        assert (layout.n_llm_h, layout.n_llm_w, layout.height, layout.width) == (
            n_llm_h,
            n_llm_w,
            best_height,
            best_width,
        ), (width, height)
        types = reference_images.image_token_types(n_llm_h, n_llm_w)
        assert layout.token_types() == types.tolist(), (width, height)
        assert layout.n_tokens == types.numel() <= args.max_image_tokens


def _noise(width: int, height: int, seed: int) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return Image.fromarray(pixels, "RGB")


# Smaller than min_pixels (scaled up), padded on either side, a multiple of the patch as
# it is, past the token budget (scaled down), and, for a config that cuts the aspect
# ratio off, an image that is resized without padding
PATCH_CASES = [
    (RELEASED, 64, 48),
    (RELEASED, 601, 547),
    (RELEASED, 547, 601),
    (RELEASED, 560, 560),
    (RELEASED, 1500, 1300),
    (VisionArgs(max_wh_ratio=2), 900, 300),
    (VisionArgs(max_wh_ratio=2), 600, 590),
]


@pytest.mark.parametrize(("args", "width", "height"), PATCH_CASES)
def test_an_image_is_cut_into_the_references_patches(
    args: VisionArgs, width: int, height: int
) -> None:
    image = _noise(width, height, seed=width * 10007 + height)
    png = io.BytesIO()
    image.save(png, format="PNG")

    patches, layout = image_patches(image, args)
    theirs, n_vit_h, n_vit_w, n_llm_h, n_llm_w = reference_images.load_image(
        {"data": png.getvalue()}, _reference_args(args)
    )

    assert (layout.n_vit_h, layout.n_vit_w) == (n_vit_h, n_vit_w)
    assert (layout.n_llm_h, layout.n_llm_w) == (n_llm_h, n_llm_w)
    # The reference's are bfloat16, and its patch embedding flattens them
    ours = torch.from_numpy(patches).to(torch.bfloat16)
    assert torch.equal(ours, theirs.flatten(1))


TINY = VisionArgs(
    num_hidden_layers=2,
    hidden_size=32,
    num_attention_heads=4,
    intermediate_size=24,
    patch_size=2,
    downsample_ratio=3,
    text_hidden_size=40,
)


def _reference_encoder(args: VisionArgs, seed: int) -> tuple[Any, Any]:
    """The reference's tower and aligner, every parameter random (its norms' too, which
    start as ones)."""
    torch.manual_seed(seed)
    vit = reference_vision.ViT(_reference_args(args))
    aligner = reference_vision.Aligner(_reference_args(args))
    for parameter in itertools.chain(vit.parameters(), aligner.parameters()):
        torch.nn.init.normal_(parameter, std=0.5)
    return vit, aligner


def _with_the_weights_of(args: VisionArgs, vit: Any, aligner: Any) -> VisionEncoder:
    """Our encoder, loaded as a checkpoint would load it: by the reference's names, under
    `vision.` and `aligner.`"""
    weights = [
        (f"{prefix}.{name}", mx.array(tensor.numpy()))
        for prefix, module in (("vision", vit), ("aligner", aligner))
        for name, tensor in module.state_dict().items()
    ]
    encoder = VisionEncoder(args)
    encoder.load_weights(weights, strict=True)
    return encoder


# Grids the aligner folds exactly, and ones it fills out with zeros on either side or both
GRIDS = [(3, 3), (6, 9), (4, 5), (7, 2), (1, 1), (2, 12)]


@pytest.mark.parametrize(("n_vit_h", "n_vit_w"), GRIDS)
def test_the_tower_and_aligner_compute_what_the_references_do(
    n_vit_h: int, n_vit_w: int
) -> None:
    vit, aligner = _reference_encoder(TINY, seed=0)
    encoder = _with_the_weights_of(TINY, vit, aligner)
    patch = TINY.patch_size
    rng = np.random.default_rng(n_vit_h * 100 + n_vit_w)
    patches = rng.standard_normal((n_vit_h * n_vit_w, 3 * patch * patch), np.float32)
    ratio = TINY.downsample_ratio
    layout = ImageLayout(
        height=n_vit_h * patch,
        width=n_vit_w * patch,
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        n_llm_h=-(-n_vit_h // ratio),
        n_llm_w=-(-n_vit_w // ratio),
    )

    ours = np.asarray(encoder(mx.array(patches), layout))
    with torch.inference_mode():
        towered = vit(
            torch.from_numpy(patches).view(-1, 3, patch, patch), n_vit_h, n_vit_w
        )
        theirs = aligner(towered, n_vit_h, n_vit_w).numpy()

    assert ours.shape == (layout.n_llm_h * layout.n_llm_w, TINY.text_hidden_size)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=2e-4, atol=2e-4)


def test_the_towers_parameters_are_named_as_the_checkpoints_are() -> None:
    vit, aligner = _reference_encoder(TINY, seed=0)
    theirs = {f"vision.{name}" for name in vit.state_dict()} | {
        f"aligner.{name}" for name in aligner.state_dict()
    }
    ours = {name for name, _ in tree_flatten(VisionEncoder(TINY).parameters())}
    assert ours == theirs
