"""Qwen3.5 with an image in its prompt, held against transformers' whole model: the same
random weights, the same patches, and the logits of the prompt and of the tokens decoded
after it.

This is the one place the pieces meet a reference together: the tower's rows in place of
the image tokens' embeddings, the three positions a token is rotated by, and the gap that
a sequence's positions are behind its cache by from the image on.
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
from exo.engine.models.qwen3.vision import (
    ImageLayout,
    VisionArgs,
    VisionTower,
    rope_positions,
)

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


def _layout(grid_h: int, grid_w: int) -> ImageLayout:
    return ImageLayout(
        height=grid_h * VISION.patch_size,
        width=grid_w * VISION.patch_size,
        grid_h=grid_h,
        grid_w=grid_w,
        llm_h=grid_h // VISION.spatial_merge_size,
        llm_w=grid_w // VISION.spatial_merge_size,
    )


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


Segments = list[list[int] | ImageLayout]

# Text on both sides of an image wider than tall, an image taller than wide first, and
# two images: the gap after each is another. Each image has more than one row and more
# than one column of tokens: one of a single row or column moves the positions on by as
# many as its tokens, and leaves no gap.
WIDE, TALL = _layout(4, 8), _layout(6, 4)
PROMPTS: list[Segments] = [
    [[1, 2, 3], WIDE, [4, 5, 6, 7]],
    [TALL, [8, 9]],
    [[10], WIDE, [11, 12], TALL, [13, 14, 15]],
]
DECODED = [20, 21, 22, 23]


def _prompt(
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


def _reference_logits(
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


def _embeddings(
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


def _segment_lengths(segments: Segments) -> list[int | ImageLayout]:
    return [s if isinstance(s, ImageLayout) else len(s) for s in segments]


@pytest.mark.parametrize("segments", PROMPTS)
def test_a_prompt_with_images_gives_the_references_logits(
    models: tuple[Any, Any, VisionTower], segments: Segments
) -> None:
    reference, model, tower = models
    tokens, types, patches, layouts = _prompt(segments, seed=len(segments))
    their_prompt, their_decoded = _reference_logits(
        reference, tokens, types, patches, layouts
    )

    positions, after = rope_positions(_segment_lengths(segments))
    cache = model.make_cache()
    ours = model(
        mx.array([tokens]),
        cache=cache,
        input_embeddings=_embeddings(model, tower, tokens, patches, layouts),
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
    tokens, types, patches, layouts = _prompt(segments, seed=len(segments))
    _, their_decoded = _reference_logits(reference, tokens, types, patches, layouts)
    positions, _ = rope_positions(_segment_lengths(segments))
    cache = model.make_cache()
    model(
        mx.array([tokens]),
        cache=cache,
        input_embeddings=_embeddings(model, tower, tokens, patches, layouts),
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


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def _prefilled(
    model: Any, tower: VisionTower, segments: Segments, seed: int
) -> tuple[list[Any], list[int], int]:
    """A prompt in a cache but for its last two tokens, as a request has it when it joins
    the decode batch: the cache, those two tokens, and the gap its positions are behind
    by."""
    tokens, _, patches, layouts = _prompt(segments, seed)
    cache = model.make_cache()
    lengths = _segment_lengths(segments)
    if layouts:
        positions, after = rope_positions(lengths)
        embeddings = _embeddings(model, tower, tokens, patches, layouts)
        mx.eval(
            model(
                mx.array([tokens[:-2]]),
                cache=cache,
                input_embeddings=embeddings[:, :-2],
                positions=mx.array(positions[:, :-2])[None],
            )
        )
    else:
        after = len(tokens)
        mx.eval(model(mx.array([tokens[:-2]]), cache=cache))
    return cache, tokens[-2:], after - len(tokens)


def _decoded_alone(
    model: Any, tower: VisionTower, segments: Segments, seed: int, max_tokens: int
) -> list[int]:
    cache, last, gap = _prefilled(model, tower, segments, seed)
    generated: list[int] = []
    fed = list(last)
    while len(generated) < max_tokens:
        logits = model(mx.array([fed]), cache=cache, position_gap=gap or None)
        generated.append(int(mx.argmax(logits[0, -1]).item()))
        fed = generated[-1:]
    return generated


# (the prompt, the tokens it decodes, the step of the batch it joins at): a row with no
# image between two whose gaps differ, each joining a batch the others are in and one
# leaving before the rest
REQUESTS: list[tuple[Segments, int, int]] = [
    ([[1, 2, 3], WIDE, [4, 5, 6, 7]], 9, 0),
    ([[30, 31, 32, 33, 34, 35, 36, 37, 38]], 5, 1),
    ([[10], WIDE, [11, 12], TALL, [13, 14, 15]], 8, 3),
]


def test_rows_with_and_without_images_decode_in_a_batch_as_they_do_alone(
    models: tuple[Any, Any, VisionTower],
) -> None:
    _, model, tower = models
    expected = [
        _decoded_alone(model, tower, segments, seed, max_tokens)
        for seed, (segments, max_tokens, _) in enumerate(REQUESTS)
    ]

    batch = DecodeBatch(cast(Any, model), frozenset())
    generated: dict[int, list[int]] = {}
    uids: list[int] = []
    gaps: list[int] = []
    most_rows = 0
    step = 0
    while len(batch) or step <= max(at for _, _, at in REQUESTS):
        for seed, (segments, max_tokens, at) in enumerate(REQUESTS):
            if at != step:
                continue
            cache, last, gap = _prefilled(model, tower, segments, seed)
            gaps.append(gap)
            uids.append(
                batch.add(last, cache, _greedy, [], max_tokens, None, position_gap=gap)
            )
            generated[uids[-1]] = []
        most_rows = max(most_rows, len(batch))
        for token in batch.step(want_top_k=False):
            generated[token.uid].append(token.token)
        step += 1

    assert most_rows == 3
    # None, and two that differ
    assert gaps[1] == 0 and len({*gaps}) == 3
    for uid, tokens in zip(uids, expected, strict=True):
        assert generated[uid] == tokens


def test_a_row_decoded_without_its_gap_is_another_sequence(
    models: tuple[Any, Any, VisionTower],
) -> None:
    """The batch test can tell: the gap changes what is decoded."""
    _, model, tower = models
    segments, max_tokens, _ = REQUESTS[2]
    expected = _decoded_alone(model, tower, segments, 2, max_tokens)
    cache, last, gap = _prefilled(model, tower, segments, 2)
    assert gap != 0
    batch = DecodeBatch(cast(Any, model), frozenset())
    uid = batch.add(last, cache, _greedy, [], max_tokens, None)
    generated: list[int] = []
    while len(batch):
        generated += [t.token for t in batch.step(want_top_k=False) if t.uid == uid]
    assert generated != expected
