"""Kimi K3.1 (kimi/kimi_k3.py): its DSA indexer and sparse attention against a dense
reference. Its caches in a batch are tests/test_batching.py's."""

import json
import re
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_causal_mask

from exo.engine.models.kimi.family import FAMILY
from exo.engine.models.kimi.kimi_k3 import KimiK3Model
from exo.engine.models.registry import get_model_classes
from exo.engine.utils_mlx import MissingWeightsError, load_model_checked
from tests.tiny import write_tiny_checkpoint

VOCAB = 64
# The tiny K3.1's indexer keeps 16 keys: sparse from the 17th token on
TOPK = 16


def _model(model_type: str) -> KimiK3Model:
    architecture = next(a for a in FAMILY.architectures if a.model_type == model_type)
    config: dict[str, Any] = {"model_type": model_type, **architecture.tiny_config}
    config["text_config"] = {"vocab_size": VOCAB, **config["text_config"]}
    model_class, model_args_class = get_model_classes(config)
    mx.random.seed(0)
    model = model_class(model_args_class.from_dict(config))  # type: ignore[call-arg]
    # Weights large enough that the indexer's choice changes the logits
    weights = [
        (name, value + mx.random.normal(value.shape) * 0.3)
        for name, value in tree_flatten(model.parameters())
        if mx.issubdtype(value.dtype, mx.floating)
    ]
    model.update(tree_unflatten(weights))
    mx.eval(model.parameters())
    assert isinstance(model, KimiK3Model)
    return model


@pytest.fixture(scope="module")
def k31() -> KimiK3Model:
    return _model("kimi_k31")


def _dsa_attention(model: KimiK3Model) -> Any:
    return next(layer.self_attn for layer in model.layers if layer.is_dsa)


def test_the_indexer_keeps_each_querys_best_keys(k31: KimiK3Model) -> None:
    """The top-k of sum_h relu(q_h . k) * w_h over the keys a query sees, all of them while
    it sees no more than index_topk."""
    attention = _dsa_attention(k31)
    indexer = attention.indexer
    length = 40
    x = mx.random.normal((1, length, 32))
    mask = create_causal_mask(length)
    qr = attention.q_a_layernorm(attention.q_a_proj(x))
    topk = indexer(x, qr, mask)

    keys = indexer.k_norm(indexer.wk(x))[0]
    queries = indexer.wq_b(qr)[0].reshape(length, indexer.n_heads, indexer.head_dim)
    weights = indexer.weights_proj(x)[0] * indexer.weight_scale
    scores = (mx.maximum(queries @ keys.T, 0) * weights[..., None]).sum(axis=1)
    for i in range(length):
        chosen = {int(k) for k in topk[0, i].tolist() if k >= 0}
        best = cast(list[int], mx.argsort(-scores[i, : i + 1])[:TOPK].tolist())
        assert chosen == set(best), i


def test_sparse_attention_is_dense_attention_over_the_chosen_keys(
    k31: KimiK3Model,
) -> None:
    attention = _dsa_attention(k31)
    length = 40
    x = mx.random.normal((1, length, 32))
    mask = create_causal_mask(length)
    sparse = attention(x, mask=mask)

    qr = attention.q_a_layernorm(attention.q_a_proj(x))
    topk = attention.indexer(x, qr, mask)[0]
    chosen = mx.zeros((length, length + 1), dtype=mx.bool_)
    chosen = mx.put_along_axis(
        chosen, mx.where(topk >= 0, topk, length), mx.array(True), axis=-1
    )[:, :length]
    # The same layer, attending densely with the chosen keys as its mask
    q = attention.q_b_proj(qr).reshape(1, length, attention.num_heads, -1)
    q_nope, q_pe = mx.split(
        q.transpose(0, 2, 1, 3), [attention.qk_nope_head_dim], axis=-1
    )
    latent, k_pe = mx.split(
        attention.kv_a_proj_with_mqa(x), [attention.kv_lora_rank], axis=-1
    )
    latent = attention.kv_a_layernorm(latent)[:, None]
    out = attention._dense(q_nope, q_pe, latent, k_pe[:, None], chosen & mask)
    out = out.transpose(0, 2, 1, 3).reshape(1, length, -1)
    dense = attention.o_proj(out * mx.sigmoid(attention.g_proj(x)))
    assert mx.abs(sparse - dense).max().item() < 1e-5


def _keep_layers(directory: Path, layers: range) -> None:
    """Leave the checkpoint the weights of these layers alone, and what belongs to no layer:
    what a pipeline rank's disk holds of a checkpoint too big for it."""
    weights_path = directory / "model.safetensors"
    weights = cast(dict[str, mx.array], mx.load(str(weights_path)))
    layer_of = re.compile(r"\.layers\.(\d+)\.")
    kept = {
        name: weight
        for name, weight in weights.items()
        if (match := layer_of.search(name)) is None or int(match.group(1)) in layers
    }
    assert len(kept) < len(weights)
    mx.save_safetensors(str(weights_path), kept, metadata={"format": "mlx"})


def test_a_pipeline_rank_loads_from_its_own_layers_weights(tmp_path: Path) -> None:
    """K3.1 Pro is bigger than a disk: each rank holds its own layers' files. The loader
    takes that for the rank's layers, and still refuses it for any others."""
    architecture = next(a for a in FAMILY.architectures if a.model_type == "kimi_k31")
    directory = tmp_path / "checkpoint"
    write_tiny_checkpoint(architecture, directory)
    n_layers = len(load_model_checked(directory).layers)
    half = range(n_layers // 2)
    _keep_layers(directory, half)

    model = load_model_checked(directory, layers=half)
    mx.eval([model.layers[i].parameters() for i in half])
    with pytest.raises(MissingWeightsError):
        load_model_checked(directory)
    with pytest.raises(MissingWeightsError):
        load_model_checked(directory, layers=range(n_layers // 2, n_layers))
    with pytest.raises(MissingWeightsError):
        load_model_checked(directory, layers=range(n_layers // 2 + 1))


def test_a_checkpoint_loads_in_its_configs_dtype(tmp_path: Path) -> None:
    """K3.1 Pro as Moonshot published it: bfloat16, but for the KDA layers' convolution, in
    float32. Loaded so, the convolution's output and every activation after it were float32,
    and each bfloat16 Linear made a float32 copy of its weight at every call. The loader
    casts it as mlx_lm.convert would have, and leaves what the model keeps in float32."""
    architecture = next(a for a in FAMILY.architectures if a.model_type == "kimi_k31")
    directory = tmp_path / "checkpoint"
    write_tiny_checkpoint(architecture, directory)
    kept_float32 = ("conv.weight", "A_log", "dt_bias", "e_score_correction_bias")
    weights_path = directory / "model.safetensors"
    weights = cast(dict[str, mx.array], mx.load(str(weights_path)))
    stored = {
        name: weight
        if name.endswith(kept_float32) or not mx.issubdtype(weight.dtype, mx.floating)
        else weight.astype(mx.bfloat16)
        for name, weight in weights.items()
    }
    assert any(name.endswith("conv.weight") for name in stored)
    mx.save_safetensors(str(weights_path), stored, metadata={"format": "mlx"})
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps({**config, "dtype": "bfloat16"}))

    model = load_model_checked(directory)
    dtypes = {name: p.dtype for name, p in tree_flatten(model.parameters())}
    for name, dtype in dtypes.items():
        if name.endswith(("A_log", "dt_bias", "e_score_correction_bias")):
            assert dtype == mx.float32, name
        elif mx.issubdtype(dtype, mx.floating):
            assert dtype == mx.bfloat16, name
    hidden = model.language_model.model(mx.array([[1, 2, 3, 4]]))
    assert hidden.dtype == mx.bfloat16
