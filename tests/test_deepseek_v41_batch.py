"""DeepSeek V4.1: its layer caches in a batch of sequences at different positions."""

from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from exo.engine.models.deepseek_v41.model import (
    BatchLayerCache,
    EngramLayout,
    HostEngramTable,
    LayerCache,
    Model,
    ModelArgs,
    NgramHasher,
    PipelineStage,
)
from tests.batching import assert_batch_matches_alone, random_rows

VOCAB = 96
WINDOW = 8


def _args(engram_tables: str, ratios: tuple[int, ...]) -> ModelArgs:
    return ModelArgs(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=len(ratios),
        num_attention_heads=4,
        head_dim=32,
        q_lora_rank=16,
        qk_rope_head_dim=8,
        o_groups=2,
        o_lora_rank=8,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        sliding_window=WINDOW,
        compress_ratios=ratios,
        # Layer 1 compresses, indexes and picks the candidate blocks for the layers after
        # it; layer 3 selects again from layer 1's index keys
        kv_source_layer_ids=(1,),
        index_source_layer_ids=(1, 3),
        candidate_source_layer_id=1,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=3,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        engram_layer_ids=(0, 2),
        engram_num_embeddings=(256, 256),
        engram_max_ngram_size=3,
        engram_vocab_size=20,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=VOCAB // 2,
        engram_tables=engram_tables,
    )


def _model(engram_tables: str, ratios: tuple[int, ...]) -> Model:
    mx.random.seed(0)
    rng = np.random.default_rng(0)
    args = _args(engram_tables, ratios)
    model = Model(args)

    def fp8(shape: tuple[int, ...]) -> Any:
        # Finite E4M3 values of either sign
        return (rng.integers(0, 0x70, shape) | (rng.integers(0, 2, shape) << 7)).astype(
            np.uint8
        )

    def scales(shape: tuple[int, ...]) -> Any:
        return rng.integers(125, 129, shape).astype(np.uint8)

    weights: list[tuple[str, mx.array]] = []
    for name, value in tree_flatten(model.parameters()):
        if value.dtype == mx.uint8:
            make = scales if name.endswith(".scale") else fp8
            weights.append((name, mx.array(make(tuple(value.shape)))))
        else:
            weights.append((name, mx.random.normal(value.shape) * 0.3))
    model.update(tree_unflatten(weights))

    layout = EngramLayout.from_args(args)
    token_map = [token // 2 for token in range(VOCAB)]
    for layer in model.layers:
        engram = layer.engram
        if engram is None:
            continue
        hasher = NgramHasher(
            layout, engram.layer_index, token_map, VOCAB // 2, args.engram_pad_token_id
        )
        table = None
        if engram_tables == "host":
            rows = args.engram_num_embeddings[engram.layer_index]
            table = HostEngramTable(fp8((rows, 32)), scales((rows, 1)))
        engram.attach(hasher, table)
    mx.eval(model.parameters())
    return model


RATIOS = {
    # tokens to a compressed entry, by layer (0: a window-only layer)
    "ratio 4": (0, 4, 4, 4, 4),
    "ratio 3": (0, 3, 3, 3, 3),
    "ratio 1": (0, 1, 1, 1, 1),
}


@pytest.fixture(scope="module", params=list(RATIOS))
def ratios(request: pytest.FixtureRequest) -> tuple[int, ...]:
    return RATIOS[request.param]


@pytest.fixture(
    scope="module",
    # The engram tables read on the host at every ratio, and once on the device
    params=[*(("host", name) for name in RATIOS), ("device", "ratio 4")],
    ids=" ".join,
)
def model(request: pytest.FixtureRequest) -> Model:
    engram_tables, name = request.param
    return _model(engram_tables, RATIOS[name])


def _forward(model: Model) -> Any:
    return lambda inputs, cache: model(inputs, cache=cache)


def test_chunks_match_one_call(model: Model) -> None:
    """The sequence fed in pieces gives what it gives in one call: the reference the batch
    is checked against is the model's own."""
    tokens = random_rows(VOCAB, [(45, 0, 0)])[0].tokens
    whole = model(mx.array([tokens]), cache=model.make_cache())
    cache = model.make_cache()
    pieces = [
        model(mx.array([tokens[start : start + 7]]), cache=cache)
        for start in range(0, len(tokens), 7)
    ]
    assert mx.abs(mx.concatenate(pieces, axis=1) - whole).max().item() < 2e-4


@pytest.mark.parametrize(
    ("shapes", "ragged"),
    [
        # (length, tokens its own cache takes first, the step it joins the batch at)
        pytest.param([(40, 21, 0)], False, id="one row"),
        pytest.param([(40, 20, 0), (40, 20, 0)], False, id="the same position"),
        pytest.param([(50, 30, 0), (33, 5, 0), (41, 18, 0)], True, id="different"),
        pytest.param(
            [(60, 30, 0), (30, 3, 4), (45, 14, 9), (70, 37, 16), (25, 1, 16)],
            True,
            id="joining and leaving",
        ),
        pytest.param([(30, 0, 0), (40, 25, 0)], True, id="a row with an empty cache"),
        pytest.param([(40, 25, 0), (30, 0, 3)], True, id="an empty cache joins"),
        pytest.param([(12, 1, 0), (48, 2, 0)], True, id="short rows"),
        pytest.param([(20, 13, 0), (60, 50, 10)], False, id="empties, then refills"),
        pytest.param(
            [(44, 16, 0), (44, 17, 0), (44, 18, 0), (44, 19, 0), (30, 20, 5)],
            True,
            id="every phase of a group",
        ),
    ],
)
def test_batch_matches_each_row_alone(
    model: Model, shapes: list[tuple[int, int, int]], ragged: bool
) -> None:
    rows = random_rows(VOCAB, shapes)
    steps = assert_batch_matches_alone(_forward(model), model.make_cache, rows)
    assert (steps > 0) == ragged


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
    rows = random_rows(VOCAB, [(30, 30, 0), (17, 17, 0), (5, 5, 0)])
    singles: list[list[LayerCache]] = []
    for row in rows:
        cache = model.make_cache()
        mx.eval(model(mx.array([row.tokens]), cache=cache))
        singles.append(cache)
    for layer in range(len(singles[0])):
        batch = LayerCache.merge([single[layer] for single in singles])
        assert isinstance(batch, BatchLayerCache)
        batch.filter([2, 0, 1])
        for at, kept in enumerate([2, 0, 1]):
            back, single = batch.extract(at), singles[kept][layer]
            assert back.offset == single.offset
            for ours, theirs in zip(back._arrays(), single._arrays(), strict=True):
                if theirs is None or theirs.size == 0:
                    assert ours is None or ours.size == 0
                else:
                    assert ours is not None and mx.array_equal(ours, theirs)


def test_batch_arrays_are_no_wider_than_their_longest_row(model: Model) -> None:
    rows = random_rows(VOCAB, [(40, 40, 0), (9, 9, 0)])
    singles = []
    for row in rows:
        cache = model.make_cache()
        mx.eval(model(mx.array([row.tokens]), cache=cache))
        singles.append(cache)
    for long, short in zip(*singles, strict=True):
        batch = LayerCache.merge([long, short])
        batch.filter([1])
        for ours, theirs in zip(batch._arrays(), short._arrays(), strict=True):
            if theirs is not None:
                assert ours is not None and ours.shape == theirs.shape


class _Group:
    """Two ranks, for a pipeline run in one process."""

    def size(self) -> int:
        return 2


class _Pipeline:
    """The model as two pipeline stages in one process: what the first stage sends is
    what the second receives."""

    def __init__(self, engram_tables: str, ratios: tuple[int, ...], boundary: int):
        self.stages = [_model(engram_tables, ratios) for _ in range(2)]
        group: Any = _Group()
        layers = len(ratios)
        for rank, (start, end) in enumerate([(0, boundary), (boundary, layers)]):
            self.stages[rank].model.set_pipeline_stage(
                PipelineStage(
                    group=group,
                    start=start,
                    end=end,
                    previous_rank=None if rank == 0 else 0,
                    next_rank=1 if rank == 0 else None,
                    last_rank=1,
                )
            )
        self.boundary = boundary
        self.sent: list[mx.array] = []

    def patch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def send(packed: mx.array, _rank: int, **_: Any) -> mx.array:
            self.sent.append(packed)
            return packed

        def recv(shape: tuple[int, ...], dtype: mx.Dtype, _rank: int, **_: Any) -> Any:
            packed = self.sent.pop()
            # The receiver computed the size the sender packed
            assert tuple(packed.shape) == tuple(shape) and packed.dtype == dtype
            return packed

        def all_gather(out: mx.array, **_: Any) -> mx.array:
            # The last rank's output is the second part
            return mx.concatenate([mx.zeros_like(out), out])

        monkeypatch.setattr(mx.distributed, "send", send)
        monkeypatch.setattr(mx.distributed, "recv", recv)
        monkeypatch.setattr(mx.distributed, "all_gather", all_gather)

    def make_cache(self) -> list[Any]:
        return [*self.stages[0].make_cache(), *self.stages[1].make_cache()]

    def __call__(self, inputs: mx.array, cache: list[Any]) -> mx.array:
        self.stages[0](inputs, cache=cache[: self.boundary])
        out = self.stages[1](inputs, cache=cache[self.boundary :])
        assert not self.sent
        return out


@pytest.mark.parametrize("boundary", [1, 2, 3])
@pytest.mark.parametrize("stride", [1, 3])
def test_pipeline_stages_pass_each_rows_state(
    monkeypatch: pytest.MonkeyPatch, ratios: tuple[int, ...], boundary: int, stride: int
) -> None:
    """With rows at different positions, a stage sends the next the compressed entries
    and index keys each row closed, and the selection made over rows of different
    lengths."""
    pipeline = _Pipeline("host", ratios, boundary)
    pipeline.patch(monkeypatch)
    whole = _model("host", ratios)
    tokens = random_rows(VOCAB, [(45, 0, 0)])[0].tokens
    split = pipeline(mx.array([tokens]), pipeline.make_cache())
    alone = whole(mx.array([tokens]), cache=whole.make_cache())
    assert mx.abs(split - alone).max().item() < 2e-4

    rows = random_rows(VOCAB, [(60, 30, 0), (31, 3, 2), (45, 14, 5), (27, 0, 5)])
    assert (
        assert_batch_matches_alone(pipeline, pipeline.make_cache, rows, stride=stride)
        > 0
    )
