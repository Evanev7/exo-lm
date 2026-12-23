"""Sequences decoding in one batch get what they get alone, for every architecture a family
registers.

Each architecture is run as its tiny checkpoint (tests/tiny.py), loaded as exo loads a
model, with its caches made as exo's generator makes them. Rows of different lengths join
and leave a running batch: first through the caches alone (tests/batching.py), which is the
arithmetic a cache must get right to be merged, extended and filtered, then through exo's own
decode batch, greedily, as requests do.

A tiny checkpoint's thresholds (its sliding windows, sparse-attention budgets and n-gram
sizes) sit below THRESHOLDS_BELOW, so the rows here start on either side of them and the
long ones run well past: the paths an architecture takes beyond one are in these tests. An
architecture with a threshold that cannot sit there (Architecture.tiny_late_threshold) has
one more row, which crosses it in the batch.

An architecture that takes images (Architecture.media) has rows with images among the
others, which a batch of text is joined by and goes on without: their tokens' positions are
not their places in the cache, and nor are those of the text after them.

A prompt scored as it is prefilled (a completion's prompt_logprobs) is scored as the model's
own logits on the whole prompt at once say, in chunks that start on either side of the
thresholds, and the request decodes from that prefill as it does from any other.
"""

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest
from mlx import nn

from exo.engine.caches.prefix import make_kv_cache
from exo.engine.generator.batch_generate import clamp_rotating_caches
from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.generator.generate import scored_prefill
from exo.engine.generator.media_prefill import media_prefill
from exo.engine.images import decode_image
from exo.engine.media import MediaModel, MediaPrompt, RequestMedia
from exo.engine.models.family import Architecture
from exo.engine.models.registry import FAMILIES, architecture_for_model
from exo.engine.types import Model
from exo.engine.utils_mlx import load_model_checked, run_post_load
from tests.batching import (
    Row,
    assert_batch_matches_alone,
    device_tolerance,
    random_rows,
)
from tests.tiny import MODEL_VOCABULARY_SIZE, tiny_marks, write_tiny_checkpoint
from tests.tiny_vision import data_url, picture

# Every tiny_config's thresholds sit below this many tokens (Architecture.tiny_config): the
# rows below are built around it. Each set of rows has one whose cache is past it before it
# joins the batch, and one that starts under it and crosses it in the batch.
THRESHOLDS_BELOW = 40
# (length, tokens its own cache takes first, the step it joins the batch at)
ROWS_ONE_TOKEN_A_STEP = [
    # Its cache past every threshold before it joins
    (64, 41, 0),
    # Short, and leaves early
    (14, 1, 0),
    # Crosses every threshold in the batch
    (48, 2, 0),
    # An empty cache, joining a batch under way
    (52, 0, 3),
    # Joins late, leaves before the others
    (25, 10, 8),
]
ROWS_SEVERAL_TOKENS_A_STEP = [(64, 41, 0), (47, 5, 0), (58, 19, 1), (33, 0, 2)]
for _rows in (ROWS_ONE_TOKEN_A_STEP, ROWS_SEVERAL_TOKENS_A_STEP):
    assert any(prefilled > THRESHOLDS_BELOW for _, prefilled, _ in _rows)
    assert any(prefilled < THRESHOLDS_BELOW < n for n, prefilled, _ in _rows)
# A prompt with images: how many tokens of text, or an image's width and height in pixels
Segments = list[int | tuple[int, int]]
# Rows with images: (the prompt, how many of its last tokens the batch feeds, the step it
# joins at). They join a batch of text, and the last to leave is text. An image is of as many
# tokens as its architecture makes of it (Qwen's tiny_config: one for 8 pixels by 8).
IMAGE_ROWS: list[tuple[Segments, int, int]] = [
    # Its cache past every threshold before it joins
    ([9, (48, 32), 21], 12, 2),
    # An image of one row: the text after it is behind the cache by nothing, and yet the
    # image's tokens are not at their places. Its cache is under the thresholds of 20 tokens
    # when it joins, and past them when it leaves.
    ([3, (64, 8), 14], 14, 4),
    # Two images, of which the gap after them is another than the first row's
    ([5, (24, 40), 4, (48, 48), 30], 27, 5),
]
# How far a row with a late threshold (Architecture.tiny_late_threshold) runs on either
# side of it in the batch
LATE_THRESHOLD_MARGIN = 8
# The batch empties at step 7 and a row joins an empty batch at step 10
ROWS_THAT_EMPTY_THE_BATCH = [(20, 13, 0), (60, 50, 10)]
# Requests to exo's decode batch: (prompt length, tokens to generate, the step it joins
# at). The third's prompt is past every threshold; the first crosses them as it decodes.
REQUESTS = [(30, 40, 0), (9, 12, 0), (47, 25, 6), (3, 30, 15), (21, 8, 15)]
# ... and those with images: (prompt, tokens to generate, the step it joins at)
IMAGE_REQUESTS: list[tuple[Segments, int, int]] = [
    ([3, (48, 32), 4], 24, 2),
    ([10, (24, 40), 2, (48, 48), 12], 12, 8),
]

# A scored prefill's chunks: none a multiple of another threshold, so that its chunks start on
# either side of them
SCORED_CHUNK = 7
# The likeliest tokens a scored prefill reports at each position
SCORED_TOP_K = 5
# How far past the last threshold a scored prompt goes, and how many tokens its request
# generates after it
SCORED_MARGIN = 2 * LATE_THRESHOLD_MARGIN
SCORED_MAX_TOKENS = 6

# Architectures expected to get rows wrong when rows at different positions share a batch,
# by model_type, and why. Strict: one that gets them right after all fails until taken out.
RAGGED_BATCH_XFAIL: dict[str, str] = {}


def _architectures() -> list[Any]:
    return [
        pytest.param(
            architecture, id=architecture.model_type, marks=tiny_marks(architecture)
        )
        for family in FAMILIES
        for architecture in family.architectures
    ]


def _expect_ragged_batches_to_fail(
    request: pytest.FixtureRequest, architecture: Architecture
) -> None:
    """Marks the test, which puts rows at different positions in one batch, as expected to
    fail for an architecture in RAGGED_BATCH_XFAIL."""
    reason = RAGGED_BATCH_XFAIL.get(architecture.model_type)
    if reason is not None:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.fixture(scope="module", params=_architectures())
def architecture(request: pytest.FixtureRequest) -> Architecture:
    under_test: Architecture = request.param
    return under_test


@pytest.fixture(scope="module")
def checkpoint(
    architecture: Architecture, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    # A directory whose name says nothing of the model, as in tests/test_sharding.py:
    # its family is its config.json model_type's
    directory = tmp_path_factory.mktemp(architecture.model_type) / "checkpoint"
    write_tiny_checkpoint(architecture, directory)
    return directory


@pytest.fixture(scope="module")
def model(checkpoint: Path) -> Model:
    """The architecture's tiny checkpoint, loaded as exo loads a model on one rank: its
    sanitize and its family's post-load step run."""
    loaded = load_model_checked(checkpoint)
    mx.eval(loaded.parameters())
    run_post_load(loaded, checkpoint)
    return cast(Model, loaded)


@pytest.fixture(scope="module")
def media(
    architecture: Architecture, model: Model, checkpoint: Path
) -> MediaModel | None:
    """What the model does with images, loaded as exo loads it; None for an architecture
    that takes none."""
    if architecture.media is None:
        return None
    loaded = architecture.media.load(cast(nn.Module, model), checkpoint, None, None)
    assert loaded is not None, "its tiny checkpoint loads without its tower"
    return loaded


def _image_prompt(
    architecture: Architecture, media: MediaModel, segments: Segments, seed: int
) -> MediaPrompt:
    """Random tokens and pictures of noise."""
    placeholder = cast(int, architecture.tiny_config["image_token_id"])
    text = [token for token in range(MODEL_VOCABULARY_SIZE) if token != placeholder]
    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    images = []
    for at, segment in enumerate(segments):
        if isinstance(segment, int):
            tokens += [int(token) for token in rng.choice(text, segment)]
        else:
            tokens.append(placeholder)
            images.append(decode_image(data_url(picture(*segment, seed=at))))
    return media.prompt(tokens, RequestMedia(images=images))


def _image_rows(architecture: Architecture, media: MediaModel | None) -> list[Row]:
    if media is None:
        return []
    rows: list[Row] = []
    for seed, (segments, fed, joins_at) in enumerate(IMAGE_ROWS):
        prompt = _image_prompt(architecture, media, segments, seed)
        tokens = list(prompt.tokens)
        rows.append(Row(tokens, len(tokens) - fed, joins_at, chunk=7, media=prompt))
    # None, and two that differ
    assert len({row.position_gap for row in rows} | {0}) == 3
    return rows


def _late_row(architecture: Architecture) -> list[tuple[int, int, int]]:
    """The row (length, prefilled, joins_at) that crosses the architecture's late
    threshold in the batch, if it has one: its cache takes its tokens up to a little before
    the threshold, and it joins a batch under way."""
    threshold = architecture.tiny_late_threshold
    if threshold is None:
        return []
    assert threshold > THRESHOLDS_BELOW, (
        "a threshold below THRESHOLDS_BELOW is not late"
    )
    # The threshold's token, the threshold-th, is at index threshold - 1
    return [
        (threshold + LATE_THRESHOLD_MARGIN, threshold - 1 - LATE_THRESHOLD_MARGIN, 3)
    ]


def _assert_batch_matches_alone(
    model: Model,
    shapes: Sequence[tuple[int, int, int]],
    image_rows: Sequence[Row] = (),
    stride: int = 1,
) -> int:
    return assert_batch_matches_alone(
        # An image's row gives the call arguments that only a model that takes images has
        lambda inputs, cache, **given: cast(Any, model)(inputs, cache=cache, **given),
        lambda: list(make_kv_cache(model)),
        [*random_rows(MODEL_VOCABULARY_SIZE, shapes), *image_rows],
        tolerance=device_tolerance(),
        stride=stride,
    )


def test_rows_join_and_leave_one_token_a_step(
    model: Model,
    media: MediaModel | None,
    architecture: Architecture,
    request: pytest.FixtureRequest,
) -> None:
    """Rows at different positions, some with empty caches, joining a batch under way and
    leaving it, each fed its tokens one a step; their caches took their prompts in chunks.
    With a late threshold, one more row crosses it; with images, more rows have them."""
    _expect_ragged_batches_to_fail(request, architecture)
    steps = _assert_batch_matches_alone(
        model,
        [*ROWS_ONE_TOKEN_A_STEP, *_late_row(architecture)],
        _image_rows(architecture, media),
    )
    assert steps > 0


def test_rows_join_and_leave_several_tokens_a_step(
    model: Model,
    media: MediaModel | None,
    architecture: Architecture,
    request: pytest.FixtureRequest,
) -> None:
    """Rows at different positions fed three tokens in one call: in each row, windows
    slide and groups close at different tokens of the call."""
    _expect_ragged_batches_to_fail(request, architecture)
    steps = _assert_batch_matches_alone(
        model,
        ROWS_SEVERAL_TOKENS_A_STEP,
        _image_rows(architecture, media),
        stride=3,
    )
    assert steps > 0


def test_a_batch_that_empties_takes_rows_again(model: Model) -> None:
    """One row at a time: the first leaves the batch before the second, whose cache is past
    every threshold, joins it."""
    _assert_batch_matches_alone(model, ROWS_THAT_EMPTY_THE_BATCH)


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def _alone(
    model: Model, prompt: list[int], max_tokens: int, media: MediaPrompt | None = None
) -> list[int]:
    # As in _assert_batch_matches_alone
    forward = cast(Any, model)
    cache = make_kv_cache(model)
    given = {} if media is None else media.model_inputs(0, len(prompt))
    gap = 0 if media is None else media.position_gap
    logits = forward(mx.array([prompt]), cache=cache, **given)
    tokens: list[int] = []
    for _ in range(max_tokens):
        tokens.append(int(mx.argmax(logits[0, -1]).item()))
        after = {"position_gap": gap} if gap else {}
        logits = forward(mx.array([tokens[-1:]]), cache=cache, **after)
    return tokens


def test_requests_join_and_leave_exos_decode_batch(
    model: Model,
    media: MediaModel | None,
    architecture: Architecture,
    request: pytest.FixtureRequest,
) -> None:
    """exo's decode batch, greedy: requests that join and leave a running batch, some with
    images if the architecture takes them, get the tokens they get alone."""
    _expect_ragged_batches_to_fail(request, architecture)
    # (prompt, its images, tokens to generate, the step it joins at)
    requests: list[tuple[list[int], MediaPrompt | None, int, int]] = [
        (row.tokens, None, max_tokens, at)
        for row, (_, max_tokens, at) in zip(
            random_rows(
                MODEL_VOCABULARY_SIZE, [(length, 0, 0) for length, _, _ in REQUESTS]
            ),
            REQUESTS,
            strict=True,
        )
    ]
    if media is not None:
        for seed, (segments, max_tokens, at) in enumerate(IMAGE_REQUESTS):
            prompt = _image_prompt(architecture, media, segments, seed)
            requests.append((list(prompt.tokens), prompt, max_tokens, at))
    expected = [
        _alone(model, tokens, max_tokens, images)
        for tokens, images, max_tokens, _ in requests
    ]

    batch = DecodeBatch(model, frozenset())
    generated: dict[int, list[int]] = {}
    uids: dict[int, int] = {}
    most_rows = 0
    step = 0
    while len(batch) or step <= max(at for _, _, _, at in requests):
        for i, (tokens, images, max_tokens, at) in enumerate(requests):
            if at != step:
                continue
            # As exo.engine.generator.batch_generate: the request's own cache takes its
            # prompt but for the last two tokens
            cache = make_kv_cache(model)
            if images is None:
                mx.eval(model(mx.array([tokens[:-2]]), cache=cache))
            else:
                last = len(tokens) - 2
                media_prefill(model, images, 0, last, cache, None, None, None)
            clamp_rotating_caches(cache)
            uids[i] = batch.add(
                tokens[-2:],
                cache,
                _greedy,
                [],
                max_tokens,
                None,
                position_gap=0 if images is None else images.position_gap,
            )
            generated[uids[i]] = []
        most_rows = max(most_rows, len(batch))
        for token in batch.step(want_top_k=False):
            generated[token.uid].append(token.token)
        step += 1

    assert most_rows >= 3
    for i, tokens in enumerate(expected):
        assert generated[uids[i]] == tokens, f"request {i}"


def _scored_prompt(architecture: Architecture) -> list[int]:
    """Random tokens past the architecture's last threshold"""
    length = (
        max(THRESHOLDS_BELOW, architecture.tiny_late_threshold or 0) + SCORED_MARGIN
    )
    return random_rows(MODEL_VOCABULARY_SIZE, [(length, 0, 0)])[0].tokens


def _log_softmax(logits: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    logprobs: npt.NDArray[np.float64] = shifted - np.log(
        np.exp(shifted).sum(axis=-1, keepdims=True)
    )
    return logprobs


def test_a_scored_prefill_reports_the_models_own_logits(
    model: Model, architecture: Architecture
) -> None:
    """At every position of the prompt, the likeliest tokens and the next token's
    log-probability and rank are those of the model's logits on the whole prompt in one
    call, up to rounding: the prefill's chunks are a different sum of the same numbers.
    Where rounding could reorder two tokens (their log-probabilities within the tolerance of
    each other), either order is the model's."""
    prompt = _scored_prompt(architecture)
    logits = model(mx.array([prompt[:-1]]), cache=make_kv_cache(model))[0]
    expected_logits = np.array(logits.astype(mx.float32), dtype=np.float64)
    expected = _log_softmax(expected_logits)

    _, scores = scored_prefill(
        model,
        mx.array(prompt),
        make_kv_cache(model),
        None,
        SCORED_TOP_K,
        SCORED_CHUNK,
        None,
        None,
    )

    ids = np.array(scores.ids)
    logprobs = np.array(scores.logprobs)
    assert ids.shape == logprobs.shape == (len(prompt) - 1, SCORED_TOP_K + 1)
    for at, token in enumerate(prompt[1:]):
        row = expected[at]
        tolerance = device_tolerance() * max(
            float(np.abs(expected_logits[at]).max()), 1.0
        )
        top_ids, rank = ids[at, :SCORED_TOP_K], int(ids[at, SCORED_TOP_K])
        # The likeliest, in order: each as likely as the token the model puts there
        for got, want in zip(top_ids, np.argsort(-row)[:SCORED_TOP_K], strict=True):
            assert abs(row[got] - row[want]) <= tolerance, (at, top_ids)
        np.testing.assert_allclose(
            logprobs[at, :SCORED_TOP_K], row[top_ids], atol=tolerance
        )
        # The next token: its log-probability, and its rank as vLLM counts it (the tokens
        # at least as likely as it), give or take the tokens all but tied with it
        assert logprobs[at, SCORED_TOP_K] == pytest.approx(row[token], abs=tolerance)
        surely_ahead = int((row > row[token] + tolerance).sum())
        perhaps_ahead = int((row >= row[token] - tolerance).sum())
        assert surely_ahead + 1 <= rank <= perhaps_ahead, (at, token, rank)


def test_a_request_decodes_from_a_scored_prefill_as_it_does_alone(
    model: Model, architecture: Architecture
) -> None:
    """A scored prefill leaves the cache one token short of the prompt, not two as prefill
    does: the request joins exo's decode batch with its last token, and greedily generates
    what the model generates alone."""
    prompt = _scored_prompt(architecture)
    cache = make_kv_cache(model)
    scored_prefill(
        model, mx.array(prompt), cache, None, SCORED_TOP_K, SCORED_CHUNK, None, None
    )
    clamp_rotating_caches(cache)

    batch = DecodeBatch(model, frozenset())
    batch.add(prompt[-1:], cache, _greedy, [], SCORED_MAX_TOKENS, None)
    generated: list[int] = []
    while len(batch):
        generated.extend(step.token for step in batch.step(want_top_k=False))

    assert generated == _alone(model, prompt, SCORED_MAX_TOKENS)


def test_rows_of_a_model_without_a_family() -> None:
    """mlx-lm's model served as it is, whose recurrent layers write mlx-lm's own cache."""
    lfm2 = importlib.import_module("mlx_lm.models.lfm2")
    model = lfm2.Model(
        lfm2.ModelArgs(
            model_type="lfm2",
            vocab_size=MODEL_VOCABULARY_SIZE,
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            norm_eps=1e-5,
            conv_bias=False,
            conv_L_cache=3,
            block_dim=32,
            block_multiple_of=8,
            block_ffn_dim_multiplier=1.0,
            block_auto_adjust_ff_dim=False,
            block_ff_dim=64,
            full_attn_idxs=[1],
        )
    )
    mx.eval(model.parameters())
    assert architecture_for_model(model) is None
    rows = random_rows(MODEL_VOCABULARY_SIZE, ROWS_ONE_TOKEN_A_STEP)
    ragged = assert_batch_matches_alone(
        model, lambda: list(make_kv_cache(model)), rows, device_tolerance()
    )
    assert ragged > 0
