"""Qwen4-35B-A3B (qwen4_moe): the checkpoint layouts of its conversions, its reasoning
efforts and where its tokenizer is read from.

The layouts are those of the Hugging Face release (Qwen/Qwen4-35B-A3B), of mlx-vlm / oMLX
(mlx-community/Qwen4-35B-A3B-oQ*e-mtp) and of mlx-lm's own port (ml-explore/mlx-lm#2141,
mlx-community/Qwen4-35B-A3B-{3,4,6,8}bit[-text]), written here at a tiny size: each must
load as the same model, and read the same n-gram rows.
"""

import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from exo.engine.models.qwen3 import reasoning, tokenizer
from exo.engine.models.qwen3.qwen4_exp import NGramEmbedding
from exo.engine.models.qwen3.qwen4_moe import Model, ModelArgs
from exo.types.common import ModelId
from exo.types.text_generation import (
    InputMessage,
    InputMessageContent,
    ReasoningEffort,
    TextGenerationTaskParams,
)
from tests.tiny import _write_tokenizer

# 4 n-gram heads (2 per n-gram, bigrams and trigrams) of 32 columns, at the second layer
TEXT_CONFIG: dict[str, object] = {
    "hidden_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "vocab_size": 64,
    "full_attention_interval": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 8,
    "shared_expert_intermediate_size": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "hc_count": 4,
    "hc_lowrank": 8,
    "indexer_n_heads": 4,
    "indexer_head_dim": 4,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "heads_per_ngram": 2,
    "ple_embed_dim": 128,
    "ngram_vocab_size_base": 40,
    "make_ngram_vocab_size_divisible_by": 16,
    "ple_layer_ids": [2],
    "eos_token_id": 3,
}
PLE_LAYER = 1
_GAINS = (
    "hc_norm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "q_layernorm.weight",
    "k_layernorm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
_MIX_DOWN = re.compile(
    r"^(.*_hyper_connection)\.input_mix_weight_down\.(weight|scales|biases)$"
)


def _model(text_config: dict[str, object] = TEXT_CONFIG) -> Model:
    mx.random.seed(0)
    return Model(
        ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": text_config})
    )


def _noisy(parameter: object) -> object:
    if isinstance(parameter, mx.array) and mx.issubdtype(parameter.dtype, mx.floating):
        return parameter + 0.1 * mx.random.normal(parameter.shape)
    return parameter


@pytest.fixture(scope="module")
def reference() -> dict[str, mx.array]:
    """The model's parameters, the hyper-connection projections quantised as a
    conversion's are: as the reference's checkpoint names them, after `_rename`."""
    model = _model()
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, _module: path.endswith(
            ("input_mix_weight_down", "block_inject_weight")
        ),
    )
    model.update(tree_map(_noisy, model.parameters()))
    mx.eval(model.parameters())
    return dict(tree_flatten(model.parameters()))


def _mlx_lm_layout(reference: dict[str, mx.array]) -> dict[str, mx.array]:
    """The parameters as mlx-lm's port saves them: `model.` / `lm_head.` prefixes, the
    zero-centred gains as 1 + w, the injection rows after the mix-down's own."""
    out: dict[str, mx.array] = {}
    for name, parameter in reference.items():
        if "block_inject_weight" in name:
            continue
        value = parameter + 1.0 if name.endswith(_GAINS) else parameter
        mix_down = _MIX_DOWN.match(name)
        if mix_down is not None:
            inject = reference[f"{mix_down[1]}.block_inject_weight.{mix_down[2]}"]
            value = mx.concatenate([value, inject])
        out[name.removeprefix("language_model.")] = value
    return out


def _loaded(reference: dict[str, mx.array]) -> dict[str, mx.array]:
    """The reference's parameters that are loaded: not the n-gram table, which is read
    from the files, nor the hash buffers beside it, which are only checked."""
    return {
        name: value
        for name, value in reference.items()
        if ".ple.ple_embedding." not in name
    }


def test_reference_layout_loads_as_it_is(reference: dict[str, mx.array]) -> None:
    sanitized = _model().sanitize(dict(reference))
    assert sorted(sanitized) == sorted(_loaded(reference))
    for name, value in _loaded(reference).items():
        assert mx.array_equal(sanitized[name], value), name


def test_mlx_lm_layout_loads_as_the_reference(reference: dict[str, mx.array]) -> None:
    checkpoint = _mlx_lm_layout(reference)
    assert not any("block_inject_weight" in name for name in checkpoint)
    sanitized = _model().sanitize(checkpoint)
    assert sorted(sanitized) == sorted(_loaded(reference))
    for name, value in _loaded(reference).items():
        got = sanitized[name]
        assert got.shape == value.shape, name
        assert mx.allclose(got.astype(mx.float32), value.astype(mx.float32), atol=1e-6)


def test_fp8_checkpoints_are_refused(reference: dict[str, mx.array]) -> None:
    checkpoint = {
        **reference,
        "model.language_model.layers.0.mlp.gate.weight_scale_inv": mx.ones((1, 1)),
    }
    with pytest.raises(ValueError, match="FP8"):
        _model().sanitize(checkpoint)


# ------------------------------------------------------------------- n-gram tables


def _write_checkpoint(directory: Path, tensors: dict[str, mx.array]) -> Path:
    directory.mkdir()
    file_name = "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(directory / file_name), tensors)
    index = {"weight_map": dict.fromkeys(tensors, file_name)}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return directory


def _quantised(rows: mx.array) -> dict[str, mx.array]:
    weight, scales, biases = mx.quantize(rows, group_size=32, bits=4)
    return {"weight": weight, "scales": scales, "biases": biases}


def _dequantised(rows: mx.array) -> np.ndarray:
    weight, scales, biases = mx.quantize(rows, group_size=32, bits=4)
    return np.array(
        mx.dequantize(
            weight,
            scales.astype(mx.float32),
            biases.astype(mx.float32),
            group_size=32,
            bits=4,
        )
    )


@pytest.fixture(scope="module")
def table() -> mx.array:
    """The whole n-gram table, padding included, in bfloat16."""
    hasher = _model().layers[PLE_LAYER].ple
    assert hasher is not None
    embedding = hasher.ple_embedding
    mx.random.seed(1)
    return mx.random.normal((embedding.hasher.rows, embedding.width)).astype(
        mx.bfloat16
    )


def _embedding(model: Model) -> NGramEmbedding:
    ple = model.layers[PLE_LAYER].ple
    assert ple is not None
    return ple.ple_embedding


def _used_rows(embedding: NGramEmbedding) -> np.ndarray:
    hasher = embedding.hasher
    return np.arange(int(hasher.offsets[-1] + hasher.sizes[-1]), dtype=np.int64)


def test_official_row_shards(tmp_path: Path, table: mx.array) -> None:
    prefix = (
        f"model.language_model.layers.{PLE_LAYER}.ple.ple_embedding.ngram_embedding"
    )
    shards = mx.split(table, 4)
    path = _write_checkpoint(
        tmp_path / "official",
        {f"{prefix}.shard_{i}.weight": shard for i, shard in enumerate(shards)},
    )
    model = _model()
    model.attach_ngram_table(path)
    embedding = _embedding(model)
    assert embedding.table is not None and not embedding.table.per_head
    ids = _used_rows(embedding)
    expected = np.array(table.astype(mx.float32))[ids]
    assert np.array_equal(embedding.table(ids), expected)


def test_mlx_vlm_quantised_shards_with_a_weight_scale(
    tmp_path: Path, table: mx.array
) -> None:
    prefix = (
        f"language_model.model.layers.{PLE_LAYER}.ple.ple_embedding.ngram_embedding"
    )
    tensors: dict[str, mx.array] = {
        f"{prefix}.weight_scale": mx.array([2.0], dtype=mx.bfloat16)
    }
    for i, shard in enumerate(mx.split(table, 4)):
        for part, value in _quantised(shard).items():
            tensors[f"{prefix}.shards.{i}.{part}"] = value
    model = _model()
    model.attach_ngram_table(_write_checkpoint(tmp_path / "mlx_vlm", tensors))
    embedding = _embedding(model)
    assert embedding.table is not None
    ids = _used_rows(embedding)
    expected = 2.0 * _dequantised(table)[ids]
    assert np.allclose(embedding.table(ids), expected, atol=1e-5)


def _per_head_tensors(
    table: mx.array, embedding: NGramEmbedding
) -> dict[str, mx.array]:
    prefix = f"model.layers.{PLE_LAYER}.ple.ple_embedding.ngram_embedding"
    hasher = embedding.hasher
    tensors: dict[str, mx.array] = {}
    for head, (offset, size) in enumerate(
        zip(hasher.offsets.tolist(), hasher.sizes.tolist(), strict=True)
    ):
        for part, value in _quantised(table[offset : offset + size]).items():
            tensors[f"{prefix}.{head}.{part}"] = value
    return tensors


def test_mlx_lm_tables_per_head(tmp_path: Path, table: mx.array) -> None:
    model = _model()
    embedding = _embedding(model)
    tensors = _per_head_tensors(table, embedding)
    model.attach_ngram_table(_write_checkpoint(tmp_path / "mlx_lm", tensors))
    assert embedding.table is not None and embedding.table.per_head
    ids = _used_rows(embedding)
    # Quantised row by row: a head's table quantises as the whole table's rows do
    expected = _dequantised(table)[ids]
    assert np.allclose(embedding.table(ids), expected, atol=1e-5)


def test_tables_per_head_of_other_sizes_are_refused(
    tmp_path: Path, table: mx.array
) -> None:
    tensors = _per_head_tensors(table, _embedding(_model()))
    path = _write_checkpoint(tmp_path / "mlx_lm", tensors)
    # Other primes, the same total width
    other = _model({**TEXT_CONFIG, "ngram_vocab_size_base": 30})
    with pytest.raises(ValueError, match="per head"):
        other.attach_ngram_table(path)


# ------------------------------------------------------------- reasoning, tokenizer


def _task(
    model: str, effort: ReasoningEffort | None, thinking: bool | None
) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId(model),
        input=[InputMessage(role="user", content=InputMessageContent("hi"))],
        reasoning_effort=effort,
        enable_thinking=thinking,
    )


@pytest.mark.parametrize(
    ("effort", "thinking", "template_effort"),
    [
        (None, None, None),
        (None, True, None),
        # The template turns thinking off itself, and refuses an effort with it
        ("none", False, None),
        ("none", True, "low"),
        ("minimal", True, "low"),
        ("low", True, "low"),
        ("medium", True, "high"),
        ("high", True, "high"),
        ("xhigh", True, "xhigh"),
    ],
)
def test_qwen4_reasoning_efforts(
    effort: ReasoningEffort | None, thinking: bool | None, template_effort: str | None
) -> None:
    task = _task("mlx-community/Qwen4-35B-A3B-4bit", effort, thinking)
    assert reasoning.applies_to(task)
    assert reasoning.template_effort(task) == template_effort
    assert reasoning.thinking_off_suffix(task) is None


def test_qwen3_8_reasoning_efforts_are_unchanged() -> None:
    task = _task("Qwen/Qwen3.8-Flash-Next", "medium", True)
    assert reasoning.template_effort(task) == "medium"
    assert reasoning.template_effort(_task("Qwen/Qwen3.8-27B", "high", True)) == "xhigh"


def test_tokenizer_from_the_checkpoint_or_tokenizer_compat(tmp_path: Path) -> None:
    official = tmp_path / "official"
    (official / tokenizer.COMPAT_DIRECTORY).mkdir(parents=True)
    # The remote-code tokenizer's files, which are not read
    (official / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen4"}')
    _write_tokenizer(official / tokenizer.COMPAT_DIRECTORY)
    assert tokenizer.tokenizer_directory(official) == (
        official / tokenizer.COMPAT_DIRECTORY
    )
    wrapper = tokenizer.load_tokenizer(official, None)
    assert wrapper.decode(wrapper.encode("hi", add_special_tokens=False)) == "hi"

    converted = tmp_path / "converted"
    converted.mkdir()
    _write_tokenizer(converted)
    assert tokenizer.tokenizer_directory(converted) == converted

    remote_only = tmp_path / "remote_only"
    remote_only.mkdir()
    with pytest.raises(ValueError, match="tokenizer-compat"):
        tokenizer.tokenizer_directory(remote_only)
    assert tokenizer.applies_to(ModelId("Qwen/Qwen4-35B-A3B"))
    assert not tokenizer.applies_to(ModelId("Qwen/Qwen3.8-Flash-Next"))
