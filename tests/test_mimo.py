"""MiMo-V2: the official checkpoint's weights read as the model's, the sliding-window cache
against the whole sequence, and the tool-call format."""

from typing import Any, cast

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map

from exo.engine.models.mimo.family import FAMILY
from exo.engine.models.mimo.model import Model, ModelArgs

_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _tiny_args(**changes: object) -> ModelArgs:
    config: dict[str, Any] = {
        "model_type": "mimo_v2",
        "vocab_size": 64,
        **FAMILY.architectures[0].tiny_config,
        **changes,
    }
    return cast(ModelArgs, ModelArgs.from_dict(config))


def _randomised(model: Model) -> Model:
    mx.random.seed(0)

    def noisy(parameter: object) -> object:
        if not isinstance(parameter, mx.array) or not mx.issubdtype(
            parameter.dtype, mx.floating
        ):
            return parameter
        scale = 0.1 if parameter.ndim < 2 else parameter.shape[-1] ** -0.5
        return parameter + scale * mx.random.normal(parameter.shape)

    model.update(tree_map(noisy, model.parameters()))
    return model


def test_a_v2_flash_config_reads_its_top_level_rope() -> None:
    """MiMo-V2-Flash's config has no rope_parameters and no projection layout."""
    args = _tiny_args(
        model_type="mimo_v2_flash",
        rope_parameters=None,
        rope_theta=5000000.0,
        attention_projection_layout=None,
    )
    assert args.attention_shape(False).rope_theta == 5000000.0
    assert args.attention_shape(True).rope_theta == 10000.0
    model = Model(args)
    assert model.layers[0].self_attn.rope.dims == 4  # int(12 * 0.334)


def _fp8_shards(
    rng: np.random.Generator, shard_rows: int, shards: int, columns: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fp8 bytes of ``shards`` shards of ``shard_rows`` rows, each shard's 128x128 block
    scales padded to whole blocks on its own, and the bfloat16-exact values they stand
    for."""
    row_blocks = -(-shard_rows // 128)
    column_blocks = -(-columns // 128)
    # Small integers: exact in E4M3 and, times powers of two, in bfloat16
    values = rng.integers(-8, 9, size=(shards * shard_rows, columns)).astype(np.float32)
    scales = 2.0 ** rng.integers(-6, 3, size=(shards * row_blocks, column_blocks))
    scales = scales.astype(np.float32)
    fp8 = np.array(mx.to_fp8(mx.array(values)))
    dequantized = np.empty_like(values)
    for shard in range(shards):
        for row in range(shard_rows):
            block_row = shard * row_blocks + row // 128
            for block_column in range(column_blocks):
                columns_of_block = slice(block_column * 128, (block_column + 1) * 128)
                dequantized[shard * shard_rows + row, columns_of_block] = (
                    values[shard * shard_rows + row, columns_of_block]
                    * scales[block_row, block_column]
                )
    return fp8, scales, dequantized


def test_sanitize_reads_the_fused_qkv_as_interleaved_shards() -> None:
    """The official V2.6 checkpoint's qkv_proj: num_key_value_heads (here 2) shards, each
    [q; k; v] with its own padded block scales. A full layer of 4 heads (2 KV) of 96, values
    of 64: shards of 352 rows, whose second starts in the third block of scales, not the
    second; a sliding-window layer of 4 KV heads."""
    args = _tiny_args(
        hidden_size=256,
        head_dim=96,
        v_head_dim=64,
        swa_head_dim=96,
        swa_v_head_dim=64,
    )
    model = Model(args)
    rng = np.random.default_rng(0)
    weights: dict[str, mx.array] = {}
    expected: dict[str, np.ndarray] = {}
    for layer in range(args.num_hidden_layers):
        shape = args.attention_shape(args.hybrid_layer_pattern[layer] == 1)
        shards = args.num_key_value_heads
        q_rows = shape.heads // shards * shape.head_dim
        k_rows = shape.kv_heads // shards * shape.head_dim
        v_rows = shape.kv_heads // shards * shape.v_head_dim
        shard_rows = q_rows + k_rows + v_rows
        fp8, scales, dequantized = _fp8_shards(rng, shard_rows, shards, 256)
        prefix = f"model.layers.{layer}.self_attn"
        weights[f"{prefix}.qkv_proj.weight"] = mx.array(fp8)
        weights[f"{prefix}.qkv_proj.weight_scale_inv"] = mx.array(scales)
        by_shard = dequantized.reshape(shards, shard_rows, 256)
        expected[f"{prefix}.q_proj.weight"] = by_shard[:, :q_rows].reshape(-1, 256)
        expected[f"{prefix}.k_proj.weight"] = by_shard[
            :, q_rows : q_rows + k_rows
        ].reshape(-1, 256)
        expected[f"{prefix}.v_proj.weight"] = by_shard[:, q_rows + k_rows :].reshape(
            -1, 256
        )
    weights["model.mtp.layers.0.self_attn.qkv_proj.weight"] = mx.zeros((8, 8))
    weights["visual.blocks.0.attn.qkv.weight"] = mx.zeros((8, 8))

    sanitized = model.sanitize(weights)

    assert set(sanitized) == set(expected)
    parameters = dict(tree_flatten(model.parameters()))
    for name, value in expected.items():
        assert sanitized[name].shape == cast(mx.array, parameters[name]).shape, name
        assert np.array_equal(np.array(sanitized[name].astype(mx.float32)), value), name


def test_sanitize_keeps_the_mxfp4_experts_packed() -> None:
    """The official V2.6 checkpoint's experts: E2M1 pairs (low nibble first) and E8M0
    scales per 32, stacked into the mxfp4 switch_mlp they are bit for bit."""
    args = _tiny_args(
        quantization_config={"quant_method": "fp8", "store_dtype": "mxfp4"},
        moe_intermediate_size=32,
    )
    model = Model(args)
    rng = np.random.default_rng(0)
    weights: dict[str, mx.array] = {}
    expected: dict[tuple[int, str], np.ndarray] = {}
    n_experts = cast(int, args.n_routed_experts)
    for projection, (rows, columns) in {
        "gate_proj": (32, 32),
        "up_proj": (32, 32),
        "down_proj": (32, 32),
    }.items():
        values = []
        for expert in range(n_experts):
            packed = rng.integers(0, 256, size=(rows, columns // 2), dtype=np.uint8)
            scales = rng.integers(124, 130, size=(rows, columns // 32), dtype=np.uint8)
            prefix = f"model.layers.1.mlp.experts.{expert}.{projection}"
            weights[f"{prefix}.weight"] = mx.array(packed)
            weights[f"{prefix}.weight_scale"] = mx.array(scales)
            low, high = packed & 15, packed >> 4
            nibbles = np.stack([low, high], axis=-1).reshape(rows, columns)
            decoded = np.where(nibbles & 8, -1.0, 1.0) * _E2M1[nibbles & 7]
            values.append(decoded * np.repeat(2.0 ** (scales - 127.0), 32, axis=1))
        expected[(1, projection)] = np.stack(values)

    sanitized = model.sanitize(weights)

    for (layer, projection), value in expected.items():
        prefix = f"model.layers.{layer}.mlp.switch_mlp.{projection}"
        linear = getattr(model.layers[layer].mlp.switch_mlp, projection)
        assert sanitized[f"{prefix}.weight"].shape == linear.weight.shape
        assert sanitized[f"{prefix}.scales"].shape == linear.scales.shape
        dequantized = mx.dequantize(
            sanitized[f"{prefix}.weight"],
            sanitized[f"{prefix}.scales"],
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        assert np.array_equal(np.array(dequantized.astype(mx.float32)), value)


def test_mxfp4_experts_without_their_config_are_refused() -> None:
    model = Model(_tiny_args())
    weights = {
        f"model.layers.1.mlp.experts.{e}.gate_proj.{part}": mx.zeros((16, 16), mx.uint8)
        for e in range(8)
        for part in ("weight", "weight_scale")
    }
    with pytest.raises(ValueError, match="mxfp4"):
        model.sanitize(weights)
