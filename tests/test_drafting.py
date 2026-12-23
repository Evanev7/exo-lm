"""A sequence with a drafter gets the tokens it gets without one, for every architecture a
family registers: whatever the drafter proposes, right or wrong, the model's own sampler
decides, and the caches go back past the drafts it refused.

The drafters here know the answer (the sequence's greedy continuation) and get a chosen
part of it wrong, so that a step's drafts stand in full, in part and not at all, at prompts
on either side of the tiny checkpoints' thresholds (tests/test_batching.py).
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import pytest
from mlx import nn

from exo.engine.cache import make_kv_cache
from exo.engine.drafters.drafter import DraftSession
from exo.engine.generator.batch_generate import clamp_rotating_caches
from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.generator.media_prefill import media_prefill
from exo.engine.models.family import Architecture
from exo.engine.types import Model
from exo.engine.utils_mlx import load_model_checked, run_post_load
from tests.batching import random_rows
from tests.test_batching import (
    LATE_THRESHOLD_MARGIN,
    Segments,
    _alone,
    _architectures,
    _greedy,
    _image_prompt,
)
from tests.tiny import MODEL_VOCABULARY_SIZE, write_tiny_checkpoint

# (prompt length, max_tokens): prompts under the thresholds whose answers cross them, and
# one past them
REQUESTS = [(30, 40), (3, 45), (58, 24)]
DRAFT_TOKENS = 4

# Whether the draft of the answer's token at this index is wrong
Wrong = Callable[[int], bool]


class _KnowsTheAnswer:
    """Drafts the sequence's own continuation, but for the tokens `wrong` picks, and checks
    that it is told the truth: every token observed or drafted after is the sequence's."""

    def __init__(self, prompt: list[int], answer: list[int], wrong: Wrong) -> None:
        self.sequence = [*prompt, *answer]
        self.answer_from = len(prompt)
        self.wrong = wrong
        # The cache holds the prompt but for its last two tokens when the row joins
        self.observed = len(prompt) - 2
        self.drafted = 0

    def observe(self, tokens: list[int], hidden: mx.array | None) -> None:
        assert hidden is None
        end = self.observed + len(tokens)
        assert tokens == self.sequence[self.observed : end]
        self.observed = end

    def session(self) -> DraftSession:
        return DraftSession(observe=self.observe, draft=self.draft)

    def draft(self, next_token: int, count: int) -> list[int]:
        assert next_token == self.sequence[self.observed]
        start = self.observed + 1
        drafts = [
            (token + 1) % MODEL_VOCABULARY_SIZE
            if self.wrong(at - self.answer_from)
            else token
            for at, token in enumerate(self.sequence[start : start + count], start)
        ]
        self.drafted += len(drafts)
        return drafts


WRONG: dict[str, Wrong] = {
    "never": lambda _at: False,
    "always": lambda _at: True,
    # Drafts that stand in part, the first refused at each place in a step
    "every_third": lambda at: at % 3 == 2,
    "every_seventh": lambda at: at % 7 == 6,
}


@pytest.fixture(scope="module", params=_architectures())
def architecture(request: pytest.FixtureRequest) -> Architecture:
    return cast(Architecture, request.param)


@pytest.fixture(scope="module")
def model(
    architecture: Architecture, tmp_path_factory: pytest.TempPathFactory
) -> Model:
    directory = tmp_path_factory.mktemp(architecture.model_type) / "checkpoint"
    write_tiny_checkpoint(architecture, directory)
    loaded = load_model_checked(directory)
    mx.eval(loaded.parameters())
    run_post_load(loaded, directory)
    return cast(Model, loaded)


def _requests(architecture: Architecture) -> list[tuple[int, int]]:
    """REQUESTS, and for an architecture with a late threshold one whose answer crosses it"""
    threshold = architecture.tiny_late_threshold
    if threshold is None:
        return REQUESTS
    return [*REQUESTS, (threshold - LATE_THRESHOLD_MARGIN, 2 * LATE_THRESHOLD_MARGIN)]


def _drafted(
    model: Model, prompt: list[int], max_tokens: int, drafter: _KnowsTheAnswer
) -> tuple[list[int], int]:
    """The request's tokens from exo's decode batch with the drafter, and the steps taken"""
    batch = DecodeBatch(model, frozenset(), draft_tokens=DRAFT_TOKENS)
    cache = make_kv_cache(model)
    mx.eval(model(mx.array([prompt[:-2]]), cache=cache))
    clamp_rotating_caches(cache)
    batch.add(prompt[-2:], cache, _greedy, [], max_tokens, None, drafter.session())
    tokens: list[int] = []
    steps = 0
    while len(batch):
        tokens += [step.token for step in batch.step(want_top_k=False)]
        steps += 1
    return tokens, steps


@pytest.mark.parametrize("wrong", WRONG)
def test_a_drafted_sequence_gets_its_own_tokens(
    model: Model, architecture: Architecture, wrong: str
) -> None:
    requests = _requests(architecture)
    prompts = [
        row.tokens
        for row in random_rows(
            MODEL_VOCABULARY_SIZE, [(length, 0, 0) for length, _ in requests]
        )
    ]
    for prompt, (_, max_tokens) in zip(prompts, requests, strict=True):
        expected = _alone(model, prompt, max_tokens)
        drafter = _KnowsTheAnswer(prompt, expected, WRONG[wrong])
        tokens, steps = _drafted(model, prompt, max_tokens, drafter)
        assert tokens == expected, f"prompt of {len(prompt)} tokens"
        assert drafter.drafted > 0
        if wrong == "never":
            # Two steps for the prompt's last two tokens, then DRAFT_TOKENS + 1 a step
            assert steps <= 2 + -(-max_tokens // (DRAFT_TOKENS + 1)) + 1
        if wrong == "always":
            assert steps >= max_tokens


def _prompt(length: int) -> list[int]:
    return random_rows(MODEL_VOCABULARY_SIZE, [(length, 0, 0)])[0].tokens


def _joined(model: Model, batch: DecodeBatch, prompt: list[int], **row: object) -> int:
    cache = make_kv_cache(model)
    mx.eval(model(mx.array([prompt[:-2]]), cache=cache))
    clamp_rotating_caches(cache)
    return batch.add(prompt[-2:], cache, **row)  # type: ignore[arg-type]


def test_a_sequence_drafts_before_and_after_another_shares_its_batch(
    model: Model,
) -> None:
    """A drafted sequence that another joins goes on a token a step with it, and drafts
    again once it is alone; both get their own tokens."""
    first, second = _prompt(30), _prompt(47)
    first_tokens, second_tokens = 60, 6
    expected = [
        _alone(model, first, first_tokens),
        _alone(model, second, second_tokens),
    ]
    drafter = _KnowsTheAnswer(first, expected[0], WRONG["every_seventh"])
    batch = DecodeBatch(model, frozenset(), draft_tokens=DRAFT_TOKENS)
    row: dict[str, object] = {
        "sampler": _greedy,
        "logits_processors": [],
        "history": None,
    }
    uids = [
        _joined(
            model,
            batch,
            first,
            max_tokens=first_tokens,
            drafter=drafter.session(),
            **row,
        )
    ]
    generated: dict[int, list[int]] = {uids[0]: []}
    step = 0
    drafted_alone: list[int] = []
    while len(batch):
        if step == 4:
            drafted_alone.append(drafter.drafted)
            uids.append(_joined(model, batch, second, max_tokens=second_tokens, **row))
            generated[uids[1]] = []
        rows = len(batch)
        before = drafter.drafted
        for token in batch.step(want_top_k=False):
            generated[token.uid].append(token.token)
        if rows == 2:
            assert drafter.drafted == before
        step += 1
    assert [generated[uid] for uid in uids] == expected
    # It drafted before the other joined, and after it left
    assert 0 < drafted_alone[0] < drafter.drafted


def _penalised(tokens: mx.array, logits: mx.array) -> mx.array:
    """A logits processor that reads the row's tokens: the last one is made unlikely"""
    penalty = mx.zeros(logits.shape[-1]).at[tokens[-1]].add(-2.0)
    return logits + penalty


def test_a_drafted_sequence_reports_what_it_reports_alone(model: Model) -> None:
    """With a logits processor, a stop token and top-k asked for, each token of a drafted
    sequence comes with the log-probs, the top-k and the finish reason it has undrafted."""
    prompt, max_tokens = _prompt(30), 40
    undrafted = DecodeBatch(model, frozenset())
    row: dict[str, object] = {
        "sampler": _greedy,
        "logits_processors": [_penalised],
        "max_tokens": max_tokens,
        "history": 20,
    }
    _joined(model, undrafted, prompt, **row)
    answer: list[int] = []
    while len(undrafted):
        answer += [step.token for step in undrafted.step(want_top_k=True)]
    assert len(answer) == max_tokens
    # The last token of the answer that is not in it before: the sequence stops there
    stop_at = max(at for at in range(max_tokens) if answer[at] not in answer[:at])
    stop_tokens = frozenset({answer[stop_at]})

    reports = []
    for drafter in (None, _KnowsTheAnswer(prompt, answer, WRONG["every_seventh"])):
        batch = DecodeBatch(model, stop_tokens, draft_tokens=DRAFT_TOKENS)
        session = None if drafter is None else drafter.session()
        _joined(model, batch, prompt, drafter=session, **row)
        steps = []
        while len(batch):
            steps += batch.step(want_top_k=True)
        reports.append(steps)
    alone, drafted = reports
    assert [step.token for step in drafted] == answer[: stop_at + 1]
    assert [(step.token, step.finish_reason) for step in drafted] == [
        (step.token, step.finish_reason) for step in alone
    ]
    assert drafted[-1].finish_reason == "stop"
    for ours, theirs in zip(drafted, alone, strict=True):
        assert mx.abs(ours.logprobs - theirs.logprobs).max().item() < 1e-2
        # The first token's top-k was not asked for by a step before it, in either
        assert (ours.top_k is None) == (theirs.top_k is None)
        if ours.top_k is not None and theirs.top_k is not None:
            assert ours.top_k[0][0] == theirs.top_k[0][0] == ours.token
            assert abs(ours.top_k[2] - theirs.top_k[2]) < 1e-2


def _rewindable() -> list[Any]:
    return [
        param
        for param in _architectures()
        if cast(Architecture, param.values[0]).make_rewindable is not None
    ]


class _CountsPasses:
    """The model, counting its forward passes"""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.passes = 0

    def __call__(self, *args: Any, **kwargs: Any) -> mx.array:
        self.passes += 1
        return self.model(*args, **kwargs)


@pytest.mark.parametrize("rewindable", _rewindable())
@pytest.mark.parametrize("wrong", WRONG)
def test_a_model_made_rewindable_goes_back_without_a_second_pass(
    rewindable: Architecture, wrong: str, tmp_path: Path
) -> None:
    """An architecture whose caches cannot all trim, made rewindable as it is when a
    drafter is loaded for it: a drafted sequence still gets its own tokens, and every step
    is one pass of the model, whatever was refused."""
    assert rewindable.make_rewindable is not None
    directory = tmp_path / "checkpoint"
    write_tiny_checkpoint(rewindable, directory)
    model = cast(Model, load_model_checked(directory))
    mx.eval(model.parameters())
    run_post_load(model, directory)
    prompts = [
        row.tokens
        for row in random_rows(
            MODEL_VOCABULARY_SIZE, [(length, 0, 0) for length, _ in REQUESTS]
        )
    ]
    expected = [
        _alone(model, prompt, max_tokens)
        for prompt, (_, max_tokens) in zip(prompts, REQUESTS, strict=True)
    ]
    rewindable.make_rewindable(model)
    for prompt, (_, max_tokens), answer in zip(
        prompts, REQUESTS, expected, strict=True
    ):
        drafter = _KnowsTheAnswer(prompt, answer, WRONG[wrong])
        counted = _CountsPasses(model)
        batch = DecodeBatch(
            cast(Model, counted), frozenset(), draft_tokens=DRAFT_TOKENS
        )
        cache = make_kv_cache(model)
        mx.eval(model(mx.array([prompt[:-2]]), cache=cache))
        clamp_rotating_caches(cache)
        batch.add(prompt[-2:], cache, _greedy, [], max_tokens, None, drafter.session())
        tokens: list[int] = []
        steps = 0
        while len(batch):
            tokens += [step.token for step in batch.step(want_top_k=False)]
            steps += 1
        assert tokens == answer, f"prompt of {len(prompt)} tokens"
        # No step made a second pass (the step a sequence ends at may make none)
        assert counted.passes <= steps


# Prompts with images (tests/test_batching.py) and max_tokens: one whose answer crosses the
# thresholds, one past them; the text after each is behind its cache by another gap
IMAGE_REQUESTS: list[tuple[Segments, int]] = [
    ([3, (48, 32), 4], 30),
    ([10, (24, 40), 2, (48, 48), 12], 20),
]


def _that_take_images() -> list[Any]:
    return [
        param
        for param in _architectures()
        if cast(Architecture, param.values[0]).media is not None
    ]


@pytest.mark.parametrize("rewindable", [False, True])
@pytest.mark.parametrize("takes_images", _that_take_images())
def test_a_drafted_sequence_after_images_gets_its_own_tokens(
    takes_images: Architecture, rewindable: bool, tmp_path: Path
) -> None:
    """The model checks drafts, and takes again those that stood, at the positions the
    sequence has after its images, which are not its cache's."""
    assert takes_images.media is not None
    directory = tmp_path / "checkpoint"
    write_tiny_checkpoint(takes_images, directory)
    loaded: nn.Module = load_model_checked(directory)
    mx.eval(loaded.parameters())
    run_post_load(loaded, directory)
    model = cast(Model, loaded)
    media = takes_images.media.load(loaded, directory, None, None)
    assert media is not None
    if rewindable:
        if takes_images.make_rewindable is None:
            pytest.skip("its caches go back by a second pass")
        takes_images.make_rewindable(loaded)
    for seed, (segments, max_tokens) in enumerate(IMAGE_REQUESTS):
        prompt = _image_prompt(takes_images, media, segments, seed)
        assert prompt.position_gap
        tokens = list(prompt.tokens)
        expected = _alone(model, tokens, max_tokens, prompt)
        for wrong in WRONG.values():
            drafter = _KnowsTheAnswer(tokens, expected, wrong)
            batch = DecodeBatch(model, frozenset(), draft_tokens=DRAFT_TOKENS)
            cache = make_kv_cache(model)
            media_prefill(model, prompt, 0, len(tokens) - 2, cache, None, None, None)
            batch.add(
                tokens[-2:],
                cache,
                _greedy,
                [],
                max_tokens,
                None,
                drafter.session(),
                prompt.position_gap,
            )
            generated: list[int] = []
            while len(batch):
                generated += [step.token for step in batch.step(want_top_k=False)]
            assert generated == expected
            assert drafter.drafted > 0
