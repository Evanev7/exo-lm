"""Qwen3.8-Flash-Next (qwen4_exp): its caches in a batch of sequences of different lengths."""

from typing import Any

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from exo.engine.models.qwen3.qwen4_exp import (
    BatchQSAKVCache,
    Model,
    ModelArgs,
    QSAKVCache,
)
from tests.batching import Row, assert_batch_matches_alone, random_rows

VOCAB = 64
# The indexer picks 2 blocks of 4 keys: sparse from the 12th token on
BUDGET, RATIO = 8, 4


class _FakeTable:
    """An n-gram table whose rows are a function of their ids."""

    def __init__(self, width: int):
        self.width = width

    def __call__(self, ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        columns = np.arange(1, self.width + 1, dtype=np.float64)
        return np.sin(ids[:, None].astype(np.float64) * columns).astype(np.float32)


def _model(ple: bool = True) -> Model:
    mx.random.seed(0)
    model = Model(
        ModelArgs.from_dict(
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": VOCAB,
                    "full_attention_interval": 2,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 16,
                    "shared_expert_intermediate_size": 16,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                    "hc_count": 2,
                    "hc_lowrank": 8,
                    "indexer_n_heads": 2,
                    "indexer_head_dim": 8,
                    "indexer_budget": BUDGET,
                    "indexer_compress_ratio": RATIO,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 1000,
                    "make_ngram_vocab_size_divisible_by": 8,
                    "ple_layer_ids": [1] if ple else [],
                    "eos_token_id": 3,
                    "partial_rotary_factor": 0.5,
                },
            }
        )
    )
    # Weights large enough that the indexer's choice and the n-gram rows change the logits
    weights = [
        (name, mx.random.normal(value.shape) * 0.3)
        for name, value in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(weights))
    for layer in model.layers:
        if layer.ple is not None:
            embedding = layer.ple.ple_embedding
            embedding._table = _FakeTable(embedding.width)  # type: ignore[assignment]
    mx.eval(model.parameters())
    return model


def _forward(model: Model) -> Any:
    return lambda inputs, cache: model(inputs, cache=cache)


@pytest.fixture(scope="module")
def model() -> Model:
    return _model()


def test_sparse_attention_is_reached(model: Model) -> None:
    """The lengths below are past the indexer's budget: it picks blocks, and what it picks
    changes the logits."""
    tokens = mx.array([random_rows(VOCAB, [(40, 0, 0)])[0].tokens])
    sparse = model(tokens, cache=model.make_cache())
    for layer in model.layers:
        if not layer.is_linear:
            layer.self_attn.indexer.block_topk = 1000
    dense = model(tokens, cache=model.make_cache())
    for layer in model.layers:
        if not layer.is_linear:
            layer.self_attn.indexer.block_topk = BUDGET // RATIO
    assert mx.abs(sparse - dense)[0, :11].max().item() < 1e-4
    assert mx.abs(sparse - dense)[0, 12:].max().item() > 1e-2


@pytest.mark.parametrize(
    ("shapes", "ragged"),
    [
        # (length, tokens its own cache takes first, the step it joins the batch at)
        pytest.param([(40, 21, 0)], False, id="one row"),
        pytest.param([(40, 20, 0), (40, 20, 0)], False, id="the same position"),
        pytest.param([(50, 30, 0), (33, 5, 0), (41, 18, 0)], True, id="different"),
        pytest.param(
            [(60, 30, 0), (30, 3, 4), (45, 14, 9), (70, 37, 16)],
            True,
            id="joining and leaving",
        ),
        pytest.param([(30, 0, 0), (40, 25, 0)], True, id="a row with an empty cache"),
        pytest.param([(40, 25, 0), (30, 0, 3)], True, id="an empty cache joins"),
        pytest.param([(12, 1, 0), (48, 2, 0)], True, id="short rows pass the budget"),
        pytest.param([(20, 13, 0), (60, 50, 10)], False, id="empties, then refills"),
    ],
)
def test_batch_matches_each_row_alone(
    model: Model, shapes: list[tuple[int, int, int]], ragged: bool
) -> None:
    rows = random_rows(VOCAB, shapes)
    steps = assert_batch_matches_alone(_forward(model), model.make_cache, rows)
    # Rows at different positions in one step, where the case has them
    assert (steps > 0) == ragged


def test_eos_resets_the_ngram_context_in_a_batch(model: Model) -> None:
    eos = model.language_model.args.eos_id
    rows = [
        Row([5, 9, eos, 7, 11, 2, eos, eos, 4, 8, 15, 16, 23, 42, 1, 6], 3, 0),
        Row([eos, 1, 2, eos, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19], 6, 0),
    ]
    assert assert_batch_matches_alone(_forward(model), model.make_cache, rows) > 0


@pytest.mark.parametrize("stride", [2, 5, 7])
def test_batch_of_several_tokens_a_step(model: Model, stride: int) -> None:
    """Rows at different positions fed several tokens in one call: in each row, groups
    close at different tokens of the call."""
    rows = random_rows(VOCAB, [(64, 30, 0), (47, 5, 0), (58, 19, 1), (33, 0, 2)])
    forward = _forward(model)
    assert (
        assert_batch_matches_alone(forward, model.make_cache, rows, stride=stride) > 0
    )


def test_extract_gives_the_row_back(model: Model) -> None:
    rows = random_rows(VOCAB, [(30, 30, 0), (17, 17, 0)])
    singles = []
    for row in rows:
        cache = model.make_cache()
        mx.eval(model(mx.array([row.tokens]), cache=cache))
        singles.append(next(c for c in cache if isinstance(c, QSAKVCache)))
    # As after a prefill: the last tokens are taken back, their keys left behind
    singles[1].trim(2)
    batch = QSAKVCache.merge([singles[0]])
    batch.extend(QSAKVCache.merge([singles[1]]))
    assert isinstance(batch, BatchQSAKVCache)
    for at, single in enumerate(singles):
        back = batch.extract(at)
        assert back.offset == single.offset
        assert single.index_keys is not None and back.index_keys is not None
        assert single.keys is not None and back.keys is not None
        assert mx.array_equal(back.index_keys, single.index_keys[:, : single.offset])
        assert mx.array_equal(back.keys, single.keys[:, :, : single.offset])
