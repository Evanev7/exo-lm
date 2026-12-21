"""Hy4-flash (hy_v4_flash): the host side of the Engram memory. Its caches in a batch are
tests/test_batching.py's."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from exo.engine.models.hy_v4.engram import EngramHasher, EngramTable, fp8_round_trip
from exo.engine.models.hy_v4.model import Model, ModelArgs

VOCAB = 64
# The indexer keeps 2 groups of 4 tokens and the query's own: sparse from the 12th token on
TOPK, KPOOL = 12, 4
WINDOW = 6
PAD = 3


class _FakeTable:
    """An Engram table whose rows are a function of their ids."""

    def __init__(self, width: int):
        self.width = width

    def __call__(self, ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        columns = np.arange(1, self.width + 1, dtype=np.float64)
        return np.sin(ids[:, None].astype(np.float64) * columns).astype(np.float32)


def _config(**changes: object) -> dict[str, object]:
    text: dict[str, object] = {
        "vocab_size": VOCAB,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 5,
        "layer_types": [
            "deepseek_sparse_attention",
            "sliding_attention",
            "deepseek_sparse_attention",
            "sliding_attention",
            "sliding_attention",
        ],
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse", "sparse"],
        "num_attention_heads": 2,
        "swa_num_attention_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "sliding_window": WINDOW,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": TOPK,
        "compressed_indexer_compress_ratio": KPOOL,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "routed_expert_hidden_size": 16,
        "swiglu_limit": 1.0,
        "hc_mult": 2,
        # One Engram memory on an indexed layer, one on a sliding layer
        "engram_layer_ids": [1, 4],
        "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 8,
        "engram_layer_head_vocab_sizes": {
            "1": [[101, 103], [107, 109]],
            "4": [[113, 127], [131, 137]],
        },
        "engram_pad_id": PAD,
        "engram_lookup_table_size": VOCAB - 4,
        **changes,
    }
    return {"model_type": "hy_v4_flash", "text_config": text}


def _model(**changes: object) -> Model:
    mx.random.seed(0)
    model = Model(ModelArgs.from_dict(_config(**changes)))
    # Weights large enough that the indexer's choice and the Engram rows change the logits
    weights = [
        (name, mx.random.normal(value.shape) * 0.3)
        if mx.issubdtype(value.dtype, mx.floating)
        else (name, value)
        for name, value in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(weights))
    for layer in model.layers:
        if layer.engram_layer is not None:
            layer.engram_layer.attach_table(_FakeTable(layer.engram_layer.width))
    mx.eval(model.parameters())
    return model


@pytest.fixture(scope="module")
def model() -> Model:
    return _model()


def test_padding_tokens_get_no_engram_rows(model: Model) -> None:
    """A pad id in the prompt adds nothing at its own position (ple_mask)."""
    engram = next(layer.engram_layer for layer in model.layers if layer.engram_layer)
    streams = mx.random.normal((1, 4, 2, 32))
    ids = np.array([[5, PAD, 7, 9]], dtype=np.int64)
    out = engram(streams, ids, None)
    assert mx.abs(out[0, 1]).max().item() == 0.0
    assert mx.abs(out[0, 0]).max().item() > 0.0


def test_the_ngram_hash_is_the_references() -> None:
    """transformers' hash_ngrams on a small case, written out: odd multipliers from
    numpy's default generator seeded with seed + 10007 * layer id and drawn for the
    map's size, XOR of the products, a floor modulo per head, offsets order-major."""
    sizes = [[11, 13], [17, 19]]
    hasher = EngramHasher(sizes, 2, 3, pad_id=0, seed=5, layer_id=2)
    hasher.set_lookup_table(np.arange(30, dtype=np.int64) % 25)
    bound = np.iinfo(np.int64).max // 25 // 2
    drawn = np.random.default_rng(5 + 10007 * 2).integers(0, bound, 3, dtype=np.int64)
    multipliers = drawn * 2 + 1
    assert hasher.multipliers is not None
    assert hasher.multipliers.tolist() == multipliers.tolist()

    ngrams = np.array([[[29, 4, 0], [40, 29, 4]]], dtype=np.int64)
    compressed = np.where(ngrams < 30, (np.minimum(ngrams, 29) % 25), 0)
    with np.errstate(over="ignore"):
        mixed = compressed * multipliers
    bigram = mixed[..., 0] ^ mixed[..., 1]
    trigram = bigram ^ mixed[..., 2]
    expected = np.concatenate(
        [
            bigram[..., None] % np.array([11, 13]),
            trigram[..., None] % np.array([17, 19]),
        ],
        axis=-1,
    ) + np.array([0, 11, 24, 41])
    assert hasher(ngrams).tolist() == expected.tolist()


def _positive_e4m3() -> npt.NDArray[np.float32]:
    """The positive float8 e4m3fn values, by code (1 to 126; 127 is NaN)."""
    codes = np.arange(1, 127)
    exponent, mantissa = codes >> 3, codes & 7
    magnitude = np.where(
        exponent == 0,
        mantissa * 2.0**-9,
        (1 + mantissa / 8) * 2.0 ** (exponent - 7),
    )
    return magnitude.astype(np.float32)


def test_the_fp8_round_trip_rounds_to_e4m3_nearest_even() -> None:
    positive = _positive_e4m3()
    values = np.concatenate([-positive[::-1], [0.0], positive]).astype(np.float32)
    # Each e4m3 value at scale 1 (the row's maximum is 448) comes back as itself
    assert positive[-1] == 448.0
    assert np.array_equal(fp8_round_trip(values[None], bfloat16=False)[0], values)
    # A midpoint goes to the neighbour with the even mantissa (code 1 + index here)
    low, high = positive[:-1], positive[1:]
    middle = ((low + high) / 2).astype(np.float32)
    rows = np.concatenate([middle, [448.0]]).astype(np.float32)[None]
    out = fp8_round_trip(rows, bfloat16=False)[0, :-1]
    low_is_even = (np.arange(1, 126) % 2) == 0
    assert np.array_equal(out, np.where(low_is_even, low, high))


@pytest.mark.parametrize("bits", [0, 4, 8])
def test_the_table_reads_rows_from_the_files(tmp_path: Path, bits: int) -> None:
    """Rows read through the memory map are the table's (quantised ones dequantised as MLX
    does, in float32)."""
    prefix = "model.layers.1.engram_layer.multi_head_embedding.embedding"
    table = mx.random.normal((50, 96)).astype(mx.bfloat16)
    tensors = {f"{prefix}.weight": table}
    expected = table.astype(mx.float32)
    if bits:
        weight, scales, biases = mx.quantize(table, group_size=32, bits=bits)
        tensors = {
            f"{prefix}.weight": weight,
            f"{prefix}.scales": scales,
            f"{prefix}.biases": biases,
        }
        # In float32: the reader does not round the dequantised rows
        expected = mx.dequantize(
            weight,
            scales.astype(mx.float32),
            biases.astype(mx.float32),
            group_size=32,
            bits=bits,
        )
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    ids = np.array([7, 0, 49, 7, 12], dtype=np.int64)
    rows = EngramTable(tmp_path, prefix, rows=50, width=96)(ids)
    assert np.allclose(rows, np.array(expected.astype(mx.float32))[ids], atol=1e-6)
