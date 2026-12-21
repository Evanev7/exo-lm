"""exo's decode batch on the models whose caches are their own: requests that join and
leave a running batch get the tokens they get alone."""

from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx
import pytest

from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.types import Model
from tests import test_deepseek_v41_batch, test_qwen4_exp_batch
from tests.batching import random_rows

MODELS: dict[str, tuple[Callable[[], Any], int]] = {
    "qwen4_exp": (test_qwen4_exp_batch._model, test_qwen4_exp_batch.VOCAB),
    "deepseek_v41": (
        lambda: test_deepseek_v41_batch._model("host", (0, 4, 4, 4, 4)),
        test_deepseek_v41_batch.VOCAB,
    ),
}


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def _alone(model: Any, prompt: list[int], max_tokens: int) -> list[int]:
    cache = model.make_cache()
    logits = model(mx.array([prompt]), cache=cache)
    tokens: list[int] = []
    for _ in range(max_tokens):
        tokens.append(int(mx.argmax(logits[0, -1]).item()))
        logits = model(mx.array([tokens[-1:]]), cache=cache)
    return tokens


@pytest.mark.parametrize("name", list(MODELS))
def test_requests_join_and_leave_a_running_batch(name: str) -> None:
    make_model, vocab = MODELS[name]
    model = make_model()
    # (prompt length, tokens to generate, the step of the batch the request joins at)
    requests = [(30, 40, 0), (9, 12, 0), (47, 25, 6), (3, 30, 15), (21, 8, 15)]
    prompts = [
        row.tokens for row in random_rows(vocab, [(n, 0, 0) for n, _, _ in requests])
    ]
    expected = [
        _alone(model, prompt, max_tokens)
        for prompt, (_, max_tokens, _) in zip(prompts, requests, strict=True)
    ]

    batch = DecodeBatch(cast(Model, model), frozenset())
    generated: dict[int, list[int]] = {}
    uids: dict[int, int] = {}
    most_rows = 0
    step = 0
    while len(batch) or step <= max(at for _, _, at in requests):
        for i, (_, max_tokens, at) in enumerate(requests):
            if at != step:
                continue
            # As exo.engine.generator.batch_generate: the request's own cache takes its
            # prompt but for the last two tokens
            cache = model.make_cache()
            mx.eval(model(mx.array([prompts[i][:-2]]), cache=cache))
            uids[i] = batch.add(prompts[i][-2:], cache, _greedy, [], max_tokens, None)
            generated[uids[i]] = []
        most_rows = max(most_rows, len(batch))
        for token in batch.step(want_top_k=False):
            generated[token.uid].append(token.token)
        step += 1

    assert most_rows >= 3
    for i, tokens in enumerate(expected):
        assert generated[uids[i]] == tokens, f"request {i}"
