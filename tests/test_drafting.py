"""A sequence with a drafter gets the tokens it gets without one, for every architecture a
family registers: whatever the drafter proposes, right or wrong, the model's own sampler
decides, and the caches keep the drafts that stood and no other (tests/test_keep.py).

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

from exo.engine.caches.prefix import make_kv_cache
from exo.engine.drafters.drafter import DraftPrompt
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
    """Drafts a sequence's own continuation, but for the tokens `wrong` picks, and checks
    that it is told the truth: every token observed or drafted after is the sequence's."""

    def __init__(self, prompt: list[int], answer: list[int], wrong: Wrong) -> None:
        self.sequence = [*prompt, *answer]
        self.answer_from = len(prompt)
        self.wrong = wrong
        self.observed = 0
        self.drafted = 0

    def observe(self, tokens: list[int]) -> None:
        end = self.observed + len(tokens)
        assert tokens == self.sequence[self.observed : end]
        self.observed = end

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


class _TheyKnow:
    """A decode batch's drafting (DraftBatch) by those who know: a sequence that joins is
    the next of `joining`."""

    def __init__(self, *joining: _KnowsTheAnswer) -> None:
        self.joining = list(joining)
        self.rows: list[_KnowsTheAnswer] = []

    def add(self, prompt: DraftPrompt) -> None:
        assert prompt.start == 0 and prompt.hidden is None
        self.rows.append(self.joining.pop(0))
        self.rows[-1].observe(prompt.tokens)

    def filter(self, rows: list[int]) -> None:
        self.rows = [self.rows[row] for row in rows]

    def observe(
        self, tokens: list[list[int]], hidden: mx.array | None, counts: list[int]
    ) -> None:
        assert hidden is None
        for row, fed, count in zip(self.rows, tokens, counts, strict=True):
            assert 1 <= count <= len(fed)
            row.observe(fed[:count])

    def draft(self, next_tokens: list[int], count: int) -> list[list[int]]:
        return [
            row.draft(token, count)
            for row, token in zip(self.rows, next_tokens, strict=True)
        ]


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


class _CountsPasses(nn.Module):
    """The model, counting its forward passes"""

    def __init__(self, model: Model) -> None:
        super().__init__()
        self.model = model
        self.passes = 0

    def __call__(self, *args: Any, **kwargs: Any) -> mx.array:
        self.passes += 1
        return self.model(*args, **kwargs)


def _drafted(
    model: Model, prompt: list[int], max_tokens: int, drafter: _KnowsTheAnswer
) -> tuple[list[int], int]:
    """The request's tokens from exo's decode batch with the drafter, and the steps taken,
    each one pass of the model at most, whatever was refused"""
    counted = _CountsPasses(model)
    batch = DecodeBatch(
        cast(Model, counted), frozenset(), _TheyKnow(drafter), DRAFT_TOKENS
    )
    cache = make_kv_cache(model)
    mx.eval(model(mx.array([prompt[:-2]]), cache=cache))
    clamp_rotating_caches(cache)
    draft_prompt = DraftPrompt(0, prompt[:-2], None)
    batch.add(prompt[-2:], cache, _greedy, [], max_tokens, None, draft_prompt)
    tokens: list[int] = []
    steps = 0
    while len(batch):
        tokens += [step.token for step in batch.step(want_top_k=False)]
        steps += 1
    # The step a sequence ends at may make none
    assert counted.passes <= steps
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
            # One step for the prompt's last two tokens, then DRAFT_TOKENS + 1 a step
            assert steps <= 1 + -(-max_tokens // (DRAFT_TOKENS + 1)) + 1
        if wrong == "always":
            assert steps >= max_tokens


def _prompt(length: int) -> list[int]:
    return random_rows(MODEL_VOCABULARY_SIZE, [(length, 0, 0)])[0].tokens


def _joined(model: Model, batch: DecodeBatch, prompt: list[int], **row: object) -> int:
    cache = make_kv_cache(model)
    if prompt[:-2]:
        mx.eval(model(mx.array([prompt[:-2]]), cache=cache))
    clamp_rotating_caches(cache)
    draft_prompt = DraftPrompt(0, prompt[:-2], None)
    return batch.add(prompt[-2:], cache, draft_prompt=draft_prompt, **row)  # type: ignore[arg-type]


# (prompt length, max_tokens, the step it joins at): each joins others under way or an empty
# batch, on either side of the thresholds, and they end at different steps. The third is of
# two tokens: its cache holds none when it joins.
TOGETHER = [(30, 40, 0), (58, 12, 0), (2, 45, 2), (47, 20, 4), (9, 30, 40)]


@pytest.mark.parametrize("wrong", [*WRONG, "each_its_own"])
def test_sequences_drafted_together_get_their_own_tokens(
    model: Model, wrong: str
) -> None:
    """Sequences that join and leave a batch that drafts, whose drafts stand as many at a
    time as they happen to: "each_its_own" has one row's all stand beside another's that
    never do."""
    prompts = [_prompt(length) for length, _, _ in TOGETHER]
    expected = [
        _alone(model, prompt, max_tokens)
        for prompt, (_, max_tokens, _) in zip(prompts, TOGETHER, strict=True)
    ]
    wrongs = list(WRONG.values())
    drafters = [
        _KnowsTheAnswer(
            prompt,
            answer,
            wrongs[at % len(wrongs)] if wrong == "each_its_own" else WRONG[wrong],
        )
        for at, (prompt, answer) in enumerate(zip(prompts, expected, strict=True))
    ]
    counted = _CountsPasses(model)
    batch = DecodeBatch(
        cast(Model, counted), frozenset(), _TheyKnow(*drafters), DRAFT_TOKENS
    )
    uids: list[int] = []
    generated: dict[int, list[int]] = {}
    step = 0
    while len(batch) or len(uids) < len(TOGETHER):
        for prompt, (_, max_tokens, joins_at) in zip(prompts, TOGETHER, strict=True):
            if joins_at == step:
                uids.append(
                    _joined(
                        model,
                        batch,
                        prompt,
                        sampler=_greedy,
                        logits_processors=[],
                        max_tokens=max_tokens,
                        history=None,
                    )
                )
        for token in batch.step(want_top_k=False):
            generated.setdefault(token.uid, []).append(token.token)
        step += 1
    assert [generated[uid] for uid in uids] == expected
    assert counted.passes <= step
    for uid, drafter in zip(uids, drafters, strict=True):
        counts = batch.take_draft_counts(uid)
        # Not every draft is fed: a row that joins has the rest of its prompt to take first
        assert counts is not None and 0 < counts.drafted <= drafter.drafted
        assert (counts.accepted == 0) == (drafter.wrong is WRONG["always"])


def test_a_cancelled_sequence_leaves_a_batch_that_drafts(model: Model) -> None:
    prompts = [_prompt(30), _prompt(47)]
    answers = [_alone(model, prompt, 20) for prompt in prompts]
    drafters = [
        _KnowsTheAnswer(prompt, answer, WRONG["every_third"])
        for prompt, answer in zip(prompts, answers, strict=True)
    ]
    batch = DecodeBatch(model, frozenset(), _TheyKnow(*drafters), DRAFT_TOKENS)
    cancelled, other = [
        _joined(
            model,
            batch,
            prompt,
            sampler=_greedy,
            logits_processors=[],
            max_tokens=20,
            history=None,
        )
        for prompt in prompts
    ]
    generated: dict[int, list[int]] = {cancelled: [], other: []}
    step = 0
    while len(batch):
        if step == 3:
            batch.cancel(cancelled)
            before = len(generated[cancelled])
        for token in batch.step(want_top_k=False):
            generated[token.uid].append(token.token)
        step += 1
    assert generated[other] == answers[1]
    assert len(generated[cancelled]) == before < 20


def test_a_short_sequence_drafts_after_a_long_one_leaves(model: Model) -> None:
    """The batch it joined was past every sliding window, which it is not: its row of the
    window has padding when it goes on alone."""
    long, short = _prompt(58), _prompt(3)
    answers = [_alone(model, long, 8), _alone(model, short, 45)]
    drafters = [
        _KnowsTheAnswer(prompt, answer, WRONG[wrong])
        for prompt, answer, wrong in zip(
            (long, short), answers, ("always", "every_third"), strict=True
        )
    ]
    batch = DecodeBatch(model, frozenset(), _TheyKnow(*drafters), DRAFT_TOKENS)
    row: dict[str, object] = {
        "sampler": _greedy,
        "logits_processors": [],
        "history": None,
    }
    _joined(model, batch, long, max_tokens=8, **row)
    generated: dict[int, list[int]] = {}
    joined: int | None = None
    step = 0
    while len(batch):
        if step == 6:
            joined = _joined(model, batch, short, max_tokens=45, **row)
        for token in batch.step(want_top_k=False):
            generated.setdefault(token.uid, []).append(token.token)
        step += 1
    assert joined is not None
    assert generated[joined] == answers[1]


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
        drafting = None if drafter is None else _TheyKnow(drafter)
        batch = DecodeBatch(model, stop_tokens, drafting, DRAFT_TOKENS)
        _joined(model, batch, prompt, **row)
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


@pytest.mark.parametrize("takes_images", _that_take_images())
def test_a_drafted_sequence_after_images_gets_its_own_tokens(
    takes_images: Architecture, tmp_path: Path
) -> None:
    """The model checks drafts at the positions the sequence has after its images, which
    are not its cache's."""
    assert takes_images.media is not None
    directory = tmp_path / "checkpoint"
    write_tiny_checkpoint(takes_images, directory)
    loaded: nn.Module = load_model_checked(directory)
    mx.eval(loaded.parameters())
    run_post_load(loaded, directory)
    model = cast(Model, loaded)
    media = takes_images.media.load(loaded, directory, None, None)
    assert media is not None
    for seed, (segments, max_tokens) in enumerate(IMAGE_REQUESTS):
        prompt = _image_prompt(takes_images, media, segments, seed)
        assert prompt.position_gap
        tokens = list(prompt.tokens)
        expected = _alone(model, tokens, max_tokens, prompt)
        for wrong in WRONG.values():
            drafter = _KnowsTheAnswer(tokens, expected, wrong)
            batch = DecodeBatch(model, frozenset(), _TheyKnow(drafter), DRAFT_TOKENS)
            cache = make_kv_cache(model)
            media_prefill(model, prompt, 0, len(tokens) - 2, cache, None, None, None)
            batch.add(
                tokens[-2:],
                cache,
                _greedy,
                [],
                max_tokens,
                None,
                DraftPrompt(0, tokens[:-2], None),
                prompt.position_gap,
            )
            generated: list[int] = []
            while len(batch):
                generated += [step.token for step in batch.step(want_top_k=False)]
            assert generated == expected
            assert drafter.drafted > 0
