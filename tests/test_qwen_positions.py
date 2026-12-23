"""Qwen3.5 with an image in its prompt, held against transformers' whole model: the same
random weights, the same patches, and the logits of the prompt and of the tokens decoded
after it.

This is the one place the pieces meet a reference together: the tower's rows in place of
the image tokens' embeddings, the three positions a token is rotated by, and the gap that
a sequence's positions are behind its cache by from the image on. Rows with images in a
batch are tests/test_batching.py's.
"""

from typing import Any, cast

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx_lm.models.qwen3_5 import Model as MlxLmModel
from mlx_lm.models.qwen3_5 import ModelArgs as MlxLmModelArgs
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)

from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.models.qwen3.positions import frequency_axes, rotate
from exo.engine.models.qwen3.qwen3_5 import Model, ModelArgs
from exo.engine.models.qwen3.vision import VisionTower, rope_positions
from tests.qwen_images import (
    DECODED,
    IMAGE_TOKEN,
    VISION,
    Segments,
    image_prompt,
    layout_of,
    prompt_embeddings,
    reference_logits,
    segment_lengths,
)

# Three Gated DeltaNet layers, then one of full attention, twice: the positions reach the
# two attention layers. A head of 64 rotates 16 features, 8 frequencies, of which the
# sections below give 3 to the rows and 2 to the columns.
TEXT: dict[str, object] = {
    "vocab_size": 64,
    "hidden_size": 32,
    "num_hidden_layers": 8,
    "intermediate_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [3, 3, 2],
        "partial_rotary_factor": 0.25,
        "rope_theta": 100.0,
        "rope_type": "default",
    },
}


def test_the_frequencies_take_the_axes_the_reference_gives_them() -> None:
    # The released checkpoints': 32 frequencies, sections of 11, 11 and 10
    axes = frequency_axes(32, (11, 11, 10))
    assert [axes.count(axis) for axis in (0, 1, 2)] == [11, 11, 10]
    assert axes[:7] == [0, 1, 2, 0, 1, 2, 0]
    # The row's last is the 32nd frequency, past the column's last
    assert axes[29:] == [2, 0, 1]


@pytest.mark.parametrize("rows", [1, 3])
def test_a_rotation_is_the_references(rows: int) -> None:
    rope = cast(dict[str, Any], TEXT["rope_parameters"])
    config = Qwen3_5Config(text_config=TEXT).text_config
    reference = Qwen3_5TextRotaryEmbedding(cast(Any, config))
    rng = np.random.default_rng(rows)
    tokens, head_dim, dims = 9, cast(int, TEXT["head_dim"]), 16
    x = rng.standard_normal((rows, 2, tokens, head_dim), np.float32)
    positions = rng.integers(0, 200, (rows, 3, tokens))

    ours = rotate(
        mx.array(x),
        mx.array(positions),
        dims,
        rope["rope_theta"],
        rope["mrope_section"],
    )
    with torch.inference_mode():
        # Theirs are [3, rows, tokens]
        cos, sin = reference(
            torch.from_numpy(x), torch.from_numpy(positions).permute(1, 0, 2)
        )
        apply: Any = apply_rotary_pos_emb
        theirs, _ = apply(torch.from_numpy(x), torch.from_numpy(x), cos, sin)

    assert cos.shape[-1] == dims
    np.testing.assert_allclose(np.asarray(ours), theirs.numpy(), rtol=1e-4, atol=1e-4)


def test_text_positions_rotate_as_the_plain_embedding_does() -> None:
    rng = np.random.default_rng(0)
    x = mx.array(rng.standard_normal((2, 2, 7, 64), np.float32))
    at = mx.array([5, 40])
    positions = mx.broadcast_to((at[:, None] + mx.arange(7))[:, None], (2, 3, 7))
    ours = rotate(x, positions, 16, 100.0, (3, 3, 2))
    plain = mx.fast.rope(x, 16, traditional=False, base=100.0, scale=1.0, offset=at)
    np.testing.assert_allclose(
        np.asarray(ours), np.asarray(plain), rtol=1e-4, atol=1e-4
    )


def _reference_model(seed: int) -> Any:
    """transformers' whole model, small, every parameter random."""
    torch.manual_seed(seed)
    vision = {
        "depth": VISION.depth,
        "hidden_size": VISION.hidden_size,
        "num_heads": VISION.num_heads,
        "intermediate_size": VISION.intermediate_size,
        "patch_size": VISION.patch_size,
        "out_hidden_size": VISION.out_hidden_size,
        "num_position_embeddings": VISION.num_position_embeddings,
    }
    model: Any = Qwen3_5ForConditionalGeneration(
        Qwen3_5Config(
            text_config=TEXT,
            vision_config=vision,
            image_token_id=IMAGE_TOKEN,
            video_token_id=IMAGE_TOKEN + 1,
        )
    )
    model.eval()
    for name, parameter in model.named_parameters():
        # The Gated DeltaNet's decay and step size keep the values they start with:
        # random ones make a state that grows without bound
        if name.endswith(("A_log", "dt_bias")):
            continue
        torch.nn.init.normal_(parameter, std=0.3 if parameter.ndim > 1 else 0.1)
    return model


def _ours(reference: Any) -> tuple[Any, VisionTower]:
    """mlx-lm's text model and exo-lm's tower, loaded from the reference's weights as a
    released checkpoint has them."""
    weights = {
        name: mx.array(tensor.numpy())
        for name, tensor in reference.state_dict().items()
    }
    model: Any = Model(
        ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": TEXT})
    )
    model.load_weights(list(model.sanitize(dict(weights)).items()), strict=True)
    tower = VisionTower(VISION)
    tower.load_weights(list(tower.sanitize(weights).items()), strict=True)
    return model, tower


@pytest.fixture(scope="module")
def models() -> tuple[Any, Any, VisionTower]:
    reference = _reference_model(seed=0)
    return (reference, *_ours(reference))


# Text on both sides of an image wider than tall, an image taller than wide first, and
# two images: the gap after each is another. Each image has more than one row and more
# than one column of tokens: one of a single row or column moves the positions on by as
# many as its tokens, and leaves no gap.
WIDE, TALL = layout_of(4, 8), layout_of(6, 4)
PROMPTS: list[Segments] = [
    [[1, 2, 3], WIDE, [4, 5, 6, 7]],
    [TALL, [8, 9]],
    [[10], WIDE, [11, 12], TALL, [13, 14, 15]],
]


@pytest.mark.parametrize("segments", PROMPTS)
def test_a_prompt_with_images_gives_the_references_logits(
    models: tuple[Any, Any, VisionTower], segments: Segments
) -> None:
    reference, model, tower = models
    tokens, types, patches, layouts = image_prompt(segments, seed=len(segments))
    their_prompt, their_decoded = reference_logits(
        reference, tokens, types, patches, layouts
    )

    positions, after = rope_positions(segment_lengths(segments))
    cache = model.make_cache()
    ours = model(
        mx.array([tokens]),
        cache=cache,
        input_embeddings=prompt_embeddings(model, tower, tokens, patches, layouts),
        positions=mx.array(positions)[None],
    )
    np.testing.assert_allclose(np.asarray(ours[0]), their_prompt, rtol=2e-3, atol=2e-3)

    # From here on a token's position is its place in the cache less what the images
    # took and did not use
    gap = after - len(tokens)
    assert gap < 0
    for token, theirs in zip(DECODED, their_decoded, strict=True):
        step = model(mx.array([[token]]), cache=cache, position_gap=gap)
        np.testing.assert_allclose(
            np.asarray(step[0, -1]), theirs, rtol=2e-3, atol=2e-3
        )


def test_without_the_gap_the_decoded_tokens_are_not_the_references(
    models: tuple[Any, Any, VisionTower],
) -> None:
    """The comparison above can tell: a sequence decoded at its cache's positions after an
    image is another sequence."""
    reference, model, tower = models
    segments = PROMPTS[0]
    tokens, types, patches, layouts = image_prompt(segments, seed=len(segments))
    _, their_decoded = reference_logits(reference, tokens, types, patches, layouts)
    positions, _ = rope_positions(segment_lengths(segments))
    cache = model.make_cache()
    model(
        mx.array([tokens]),
        cache=cache,
        input_embeddings=prompt_embeddings(model, tower, tokens, patches, layouts),
        positions=mx.array(positions)[None],
    )
    step = model(mx.array([[DECODED[0]]]), cache=cache)
    assert np.abs(np.asarray(step[0, -1]) - their_decoded[0]).max() > 0.05


def test_without_positions_the_model_computes_what_mlx_lms_does(
    models: tuple[Any, Any, VisionTower],
) -> None:
    """The model is mlx-lm's with two arguments more: given neither, to the bit."""
    reference, model, _ = models
    theirs = MlxLmModel(
        MlxLmModelArgs.from_dict({"model_type": "qwen3_5", "text_config": TEXT})
    )
    weights = {
        name: mx.array(tensor.numpy())
        for name, tensor in reference.state_dict().items()
    }
    theirs.load_weights(list(theirs.sanitize(weights).items()), strict=True)
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    np.testing.assert_array_equal(
        np.asarray(model(tokens, cache=model.make_cache())),
        np.asarray(theirs(tokens, cache=theirs.make_cache())),
    )


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def test_a_batch_refuses_a_gap_for_a_model_that_takes_none() -> None:
    theirs = MlxLmModel(
        MlxLmModelArgs.from_dict({"model_type": "qwen3_5", "text_config": TEXT})
    )
    cache: Any = theirs.make_cache()
    mx.eval(theirs(mx.array([[1, 2, 3]]), cache=cache))
    batch = DecodeBatch(cast(Any, theirs), frozenset())
    batch.add([4, 5], cache, _greedy, [], 2, None, position_gap=-3)
    with pytest.raises(TypeError, match="position_gap"):
        batch.step(want_top_k=False)
