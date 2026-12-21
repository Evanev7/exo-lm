"""Qwen3.8-Flash-Next (qwen4_exp): what its caches do in a batch that tests/test_batching.py
does not ask of every architecture. Run as its tiny checkpoint (tests/tiny.py), n-gram
tables and all."""

from pathlib import Path

import mlx.core as mx
import pytest

from exo.engine.models.qwen3.family import FAMILY
from exo.engine.models.qwen3.qwen4_exp import BatchQSAKVCache, Model, QSAKVCache
from exo.engine.utils_mlx import load_model_checked, run_post_load
from tests.batching import Row, assert_batch_matches_alone, random_rows
from tests.tiny import MODEL_VOCABULARY_SIZE, write_tiny_checkpoint


def _load(directory: Path) -> Model:
    architecture = next(
        architecture
        for architecture in FAMILY.architectures
        if architecture.model_type == "qwen4_exp"
    )
    write_tiny_checkpoint(architecture, directory)
    loaded = load_model_checked(directory)
    mx.eval(loaded.parameters())
    run_post_load(loaded, directory)
    assert isinstance(loaded, Model)
    return loaded


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Model:
    return _load(tmp_path_factory.mktemp("qwen4_exp") / "checkpoint")


def test_eos_resets_the_ngram_context_in_a_batch(model: Model) -> None:
    """Rows whose n-gram contexts start again at different steps: an EOS in the prefill
    and in the batch, two in a row, one first."""
    eos = model.language_model.args.eos_id
    assert eos < MODEL_VOCABULARY_SIZE
    rows = [
        Row([5, 9, eos, 7, 11, 2, eos, eos, 4, 8, 15, 16, 23, 42, 1, 6], 3, 0),
        Row([eos, 1, 2, eos, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19], 6, 0),
    ]
    steps = assert_batch_matches_alone(
        lambda inputs, cache: model(inputs, cache=cache), model.make_cache, rows
    )
    assert steps > 0


def test_extract_gives_the_row_back(model: Model) -> None:
    """mlx-lm's batch cache API, which exo's decode batch does not use: a row taken out of
    a batch of QSA caches is the cache it went in as, indexer keys and all."""
    rows = random_rows(MODEL_VOCABULARY_SIZE, [(30, 30, 0), (17, 17, 0)])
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
