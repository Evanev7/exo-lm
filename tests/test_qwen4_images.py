"""Qwen4 with an image in its prompt, held against transformers' whole model as
tests/test_qwen_positions.py holds Qwen3.5.

What Qwen4 has besides is Qwen Sparse Attention: an indexer that scores blocks of keys, each
rotated to the position of its first token, at every call. So the model needs the positions
of a prompt's tokens for as long as the sequence lasts, where Qwen3.5 is done with them once
its keys are rotated. The indexer chooses nothing until a sequence is past its budget, and a
fault in it shows only from there: every prompt here is past it. The hashed n-gram embedding
is here too, which hashes an image's tokens as the placeholders they are.
"""

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForConditionalGeneration,
)

from exo.engine.models.qwen3.qwen4_exp import QSAKVCache
from exo.engine.models.qwen3.qwen4_moe import Model, ModelArgs
from exo.engine.models.qwen3.vision import VisionTower, rope_positions
from tests.batching import device_tolerance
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

# The indexer keeps 16 tokens, in blocks of 4: it chooses from the 20th on
BUDGET, BLOCK = 16, 4
# Three Gated DeltaNet layers, then one of full attention, twice; the n-gram embedding is at
# the second. Heads of 64 and the indexer's of 32 both rotate 16 features.
#
# The indexer has 8 query heads, not the release's 4: a block's score is a sum over them of
# what is above zero, so one that every head scores below it scores exactly 0, and which of
# several such blocks fill the budget is a tie that two implementations break differently.
# With random weights a head is below zero half the time: 2 heads tie in every other prompt.
TEXT: dict[str, Any] = {
    "vocab_size": 64,
    "hidden_size": 32,
    "num_hidden_layers": 8,
    "layer_types": [
        *["linear_attention"] * 3,
        "full_attention",
        *["linear_attention"] * 3,
        "full_attention",
    ],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "hc_count": 4,
    "hc_lowrank": 8,
    "indexer_n_heads": 8,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": BUDGET,
    "indexer_compress_ratio": BLOCK,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 128,
    "split_ngram_parts": 1,
    "ple_embed_dim": 32,
    "ple_layer_ids": [2],
    "eos_token_id": 62,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [3, 3, 2],
        "partial_rotary_factor": 0.25,
        "rope_theta": 100.0,
        "rope_type": "default",
    },
}
_TABLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def _reference_model() -> Any:
    """transformers' whole model, small, every parameter random."""
    torch.manual_seed(0)
    vision = {
        "depth": VISION.depth,
        "hidden_size": VISION.hidden_size,
        "num_heads": VISION.num_heads,
        "intermediate_size": VISION.intermediate_size,
        "patch_size": VISION.patch_size,
        "out_hidden_size": VISION.out_hidden_size,
        "num_position_embeddings": VISION.num_position_embeddings,
    }
    model: Any = Qwen4MoeForConditionalGeneration(
        Qwen4MoeConfig(
            text_config=TEXT,
            vision_config=vision,
            image_token_id=IMAGE_TOKEN,
            video_token_id=IMAGE_TOKEN + 1,
        )
    )
    model.eval()
    for name, parameter in model.named_parameters():
        # As test_qwen_positions.py's: the Gated DeltaNet's decay and step size stay
        if name.endswith(("A_log", "dt_bias")):
            continue
        torch.nn.init.normal_(parameter, std=0.3 if parameter.ndim > 1 else 0.1)
    return model


def _ours(reference: Any, directory: Path) -> tuple[Model, VisionTower]:
    """exo-lm's text model and tower from the reference's weights, the n-gram table in a
    checkpoint's file as a release has it."""
    weights = {
        name: mx.array(tensor.numpy())
        for name, tensor in reference.state_dict().items()
    }
    table = {f"{_TABLE}.shard_0.weight": weights.pop(f"{_TABLE}.weight")}
    mx.save_safetensors(str(directory / "model.safetensors"), table)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(table, "model.safetensors")})
    )
    model = Model(ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": TEXT}))
    model.load_weights(list(model.sanitize(dict(weights)).items()), strict=True)
    model.attach_ngram_table(directory)
    tower = VisionTower(VISION)
    tower.load_weights(list(tower.sanitize(weights).items()), strict=True)
    return model, tower


Models = tuple[Any, Model, VisionTower]


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> Models:
    reference = _reference_model()
    return (reference, *_ours(reference, tmp_path_factory.mktemp("qwen4")))


def _text(length: int, seed: int) -> list[int]:
    """Tokens that are neither a placeholder nor the end of a text."""
    tokens = np.random.default_rng(seed).integers(0, IMAGE_TOKEN, length)
    return [int(token) for token in tokens]


WIDE, TALL = layout_of(4, 8), layout_of(6, 4)
# One row of tokens: its positions are not its tokens' places, and yet the text after it is
# behind the cache by nothing
ONE_ROW = layout_of(2, 16)
PROMPTS: dict[str, Segments] = {
    # Blocks that begin in text and end in the image, and the other way about
    "one image": [_text(7, 1), WIDE, _text(18, 2)],
    "an image first": [TALL, _text(27, 3)],
    "two images": [_text(5, 4), WIDE, _text(9, 5), TALL, _text(11, 6)],
    "one row": [_text(6, 7), ONE_ROW, _text(17, 8)],
    "a late image": [_text(30, 9), WIDE, _text(3, 10)],
}


def _prefilled(
    model: Model,
    tower: VisionTower,
    segments: Segments,
    seed: int,
    chunk: int | None = None,
) -> tuple[mx.array, list[Any], int | None]:
    """A prompt's logits, its cache, and the gap the tokens after it have: None for none,
    as the engine gives it."""
    tokens, _, patches, layouts = image_prompt(segments, seed)
    cache: list[Any] = model.make_cache()
    if not layouts:
        return model(mx.array([tokens]), cache=cache)[0], cache, None
    positions, after = rope_positions(segment_lengths(segments))
    embeddings = prompt_embeddings(model, tower, tokens, patches, layouts)
    logits: list[mx.array] = []
    step = chunk or len(tokens)
    for start in range(0, len(tokens), step):
        end = min(start + step, len(tokens))
        logits.append(
            model(
                mx.array([tokens[start:end]]),
                cache=cache,
                input_embeddings=embeddings[:, start:end],
                positions=mx.array(positions[:, start:end])[None],
            )[0]
        )
        mx.eval(logits[-1])
    return mx.concatenate(logits), cache, (after - len(tokens)) or None


# A chunk of 7 cuts the images, and the indexer's blocks at every place in them
@pytest.mark.parametrize("chunk", [None, 7])
@pytest.mark.parametrize("name", PROMPTS)
def test_a_prompt_with_images_gives_the_references_logits(
    models: Models, name: str, chunk: int | None
) -> None:
    reference, model, tower = models
    segments, seed = PROMPTS[name], len(name)
    prompt = image_prompt(segments, seed)
    assert len(prompt[0]) >= BUDGET + BLOCK
    their_prompt, their_decoded = reference_logits(reference, *prompt)

    ours, cache, gap = _prefilled(model, tower, segments, seed, chunk)
    np.testing.assert_allclose(np.asarray(ours), their_prompt, rtol=2e-3, atol=2e-3)
    assert (gap is None) == (name == "one row")
    for token, theirs in zip(DECODED, their_decoded, strict=True):
        step = model(mx.array([[token]]), cache=cache, position_gap=gap)
        np.testing.assert_allclose(
            np.asarray(step[0, -1]), theirs, rtol=2e-3, atol=2e-3
        )


@pytest.mark.parametrize("name", PROMPTS)
def test_the_indexer_needs_the_positions_its_cache_keeps(
    models: Models, name: str
) -> None:
    """The comparison above can tell: with the blocks rotated to their places in the cache,
    and everything else right, the tokens after an image are not the reference's."""
    reference, model, tower = models
    segments, seed = PROMPTS[name], len(name)
    _, their_decoded = reference_logits(reference, *image_prompt(segments, seed))
    _, cache, gap = _prefilled(model, tower, segments, seed)
    furthest = 0.0
    for token, theirs in zip(DECODED, their_decoded, strict=True):
        for entry in cache:
            if isinstance(entry, QSAKVCache):
                assert entry.index_positions is not None
                counted = mx.arange(entry.index_positions.shape[1])[None, :, None]
                entry.index_positions = mx.broadcast_to(
                    counted, entry.index_positions.shape
                )
        step = model(mx.array([[token]]), cache=cache, position_gap=gap)
        furthest = max(furthest, float(np.abs(np.asarray(step[0, -1]) - theirs).max()))
    assert furthest > 0.02


def test_text_keeps_no_positions(models: Models) -> None:
    _, model, tower = models
    _, cache, _ = _prefilled(model, tower, [_text(30, 0)], 0)
    kept = [entry for entry in cache if isinstance(entry, QSAKVCache)]
    assert kept and all(entry.index_positions is None for entry in kept)


# The rows of a batch: the prompt, the step it joins at and the one it leaves before. The
# first two have no image: a batch that kept no positions is joined by one that does, and
# one that does by a row without. The last is under the budget when it joins.
ROWS: list[tuple[Segments, int, int]] = [
    ([_text(31, 20)], 0, 14),
    ([_text(22, 21), WIDE, _text(4, 22)], 2, 10),
    ([_text(25, 23)], 4, 16),
    ([_text(3, 24), TALL, _text(9, 25), WIDE, _text(21, 26)], 5, 16),
    ([_text(2, 27), WIDE, _text(3, 28)], 7, 16),
]


def test_rows_with_and_without_images_decode_in_a_batch_as_they_do_alone(
    models: Models,
) -> None:
    _, model, tower = models
    fed = [_text(leaves - joins, 40 + joins) for _, joins, leaves in ROWS]
    alone: list[list[mx.array]] = []
    for seed, (segments, _, _) in enumerate(ROWS):
        _, cache, gap = _prefilled(model, tower, segments, seed)
        alone.append(
            [
                model(mx.array([[token]]), cache=cache, position_gap=gap)[0, -1]
                for token in fed[seed]
            ]
        )
    assert len(image_prompt(ROWS[-1][0], 0)[0]) < BUDGET

    batch: list[Any] = []
    active: list[int] = []
    gaps = [0] * len(ROWS)
    most_rows = 0
    for step in range(max(leaves for _, _, leaves in ROWS)):
        keep = [at for at, row in enumerate(active) if ROWS[row][2] > step]
        if len(keep) < len(active):
            active = [active[at] for at in keep]
            for entry in batch:
                entry.filter(keep)
        for row, (segments, joins, _) in enumerate(ROWS):
            if joins != step:
                continue
            _, cache, gap = _prefilled(model, tower, segments, row)
            gaps[row] = gap or 0
            merged = [entry.merge([entry]) for entry in cache]
            if batch:
                for ours, theirs in zip(batch, merged, strict=True):
                    ours.extend(theirs)
            else:
                batch = merged
            active.append(row)
        most_rows = max(most_rows, len(active))
        inputs = mx.array([[fed[row][step - ROWS[row][1]]] for row in active])
        given = [gaps[row] for row in active]
        logits = model(
            inputs, cache=batch, position_gap=mx.array(given) if any(given) else None
        )
        for at, row in enumerate(active):
            expected = alone[row][step - ROWS[row][1]]
            np.testing.assert_allclose(
                np.asarray(logits[at, -1]),
                np.asarray(expected),
                atol=device_tolerance() * max(1.0, float(mx.abs(expected).max())),
                rtol=0,
                err_msg=f"row {row} at step {step}",
            )
    assert most_rows == 5
    assert len({*gaps}) == 3


def test_a_batch_gives_a_rows_positions_back(models: Models) -> None:
    """A cache cut back past its last tokens, merged beside one without an image, and taken
    out again."""
    _, model, tower = models
    singles: list[QSAKVCache] = []
    for name in ("one image", "a late image"):
        _, cache, _ = _prefilled(model, tower, PROMPTS[name], 0)
        singles.append(next(c for c in cache if isinstance(c, QSAKVCache)))
    _, cache, _ = _prefilled(model, tower, [_text(50, 0)], 0)
    singles.append(next(c for c in cache if isinstance(c, QSAKVCache)))
    singles[0].trim(6)
    batch = QSAKVCache.merge(singles[:2])
    batch.extend(QSAKVCache.merge(singles[2:]))
    for at, single in enumerate(singles[:2]):
        back = batch.extract(at)
        assert back.offset == single.offset
        assert single.index_positions is not None and back.index_positions is not None
        assert mx.array_equal(
            back.index_positions, single.index_positions[:, : single.offset]
        )
    text = batch.extract(2).index_positions
    assert text is not None
    np.testing.assert_array_equal(
        np.asarray(text[0]), np.repeat(np.arange(50)[:, None], 3, axis=1)
    )
