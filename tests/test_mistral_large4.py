"""Mistral Large 4: the official checkpoint's names and FP8 weights load as the model they
were made from, and a pipeline split passes on what the released layer pattern needs."""

from typing import Any, cast

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from exo.engine.models.mistral_large4.model import (
    MLP,
    Model,
    ModelArgs,
    MoE,
    PipelineStage,
    TextArgs,
)

# Wide enough for several 128x128 FP8 blocks, and a last block cut short (160, 192)
_TEXT_CONFIG: dict[str, Any] = {
    "vocab_size": 64,
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "intermediate_size": 192,
    "moe_intermediate_size": 160,
    "num_attention_heads": 4,
    "kv_lora_rank": 32,
    "qk_rope_head_dim": 8,
    "qk_nope_head_dim": 8,
    "v_head_dim": 8,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "index_topk": 4,
    "index_head_dim": 16,
    "index_n_heads": 2,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "indexer_types": ["full", "full", "shared", "full"],
    "no_rope_layers": [1, 0, 1, 0],
    "kv_source_layers": [0, 1, 2, 1],
}
# Projections the official checkpoint ships in FP8 (the rest are bfloat16:
# quantization_config.modules_to_not_convert)
_FP8 = ("wq", "wo", "wq_b", "w1", "w2", "w3")
_E4M3_MAX = 448.0


def _noisy(p: object) -> object:
    """Away from its initialisation, so that no path contributes nothing."""
    if isinstance(p, mx.array) and mx.issubdtype(p.dtype, mx.floating):
        scale = 0.1 if p.ndim < 2 else p.shape[-1] ** -0.5
        return p + scale * mx.random.normal(p.shape)
    return p


def _random_model(quantization_config: dict[str, Any] | None = None) -> Model:
    mx.random.seed(0)
    config: dict[str, Any] = {
        "model_type": "mistral_large4",
        "text_config": _TEXT_CONFIG,
    }
    if quantization_config is not None:
        config["quantization_config"] = quantization_config
    model = Model(cast(ModelArgs, ModelArgs.from_dict(config)))
    model.update(cast(dict[str, Any], tree_map(_noisy, model.parameters())))
    return model


def _fp8(weight: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """e4m3 bytes and power-of-two scales over 128x128 blocks, as the checkpoint has them,
    and the weight they stand for."""
    rows, columns = weight.shape
    block_rows, block_columns = -(-rows // 128), -(-columns // 128)
    padded = mx.pad(
        weight, [(0, block_rows * 128 - rows), (0, block_columns * 128 - columns)]
    )
    blocks = padded.reshape(block_rows, 128, block_columns, 128)
    largest = mx.abs(blocks).max(axis=(1, 3))
    scale = mx.power(2.0, mx.ceil(mx.log2(largest / _E4M3_MAX)))
    expanded = mx.repeat(mx.repeat(scale, 128, axis=0), 128, axis=1)[:rows, :columns]
    quantized = mx.to_fp8(weight / expanded)
    return quantized, scale, mx.from_fp8(quantized, dtype=mx.float32) * expanded


def _native(model: Model) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """The model's weights under the official checkpoint's names (with FP8 where it has
    FP8), plus what it also ships and the text model drops; and the weights under the MLX
    names with the FP8 rounding the official ones carry."""
    text = model.args.text
    native: dict[str, mx.array] = {
        "tok_embeddings.weight": model.model.embed_tokens.weight,
        "norm.weight": model.model.norm.weight,
        "output.weight": model.lm_head.weight,
        "lerope.alpha": model.model.rope.alpha,
        "vision_encoder.patch_conv.weight": mx.zeros((4, 4)),
        "patch_merger.merging_layer.weight": mx.zeros((4, 4)),
        "mtp_dspark.backbone.final_norm.weight": mx.zeros((4,)),
    }
    rounded = dict(cast(list[tuple[str, mx.array]], tree_flatten(model.parameters())))

    def put(name: str, mlx_name: str, weight: mx.array) -> None:
        if name.rsplit(".", 1)[-1] in _FP8:
            quantized, scale, dequantized = _fp8(weight)
            native[f"{name}.weight"] = quantized
            native[f"{name}.qscale_weight"] = scale
            rounded[mlx_name] = dequantized
        else:
            native[f"{name}.weight"] = weight

    for i, layer in enumerate(model.layers):
        prefix, mlx_prefix = f"layers.{i}", f"model.layers.{i}"
        attention = layer.self_attn
        native[f"{prefix}.attention_norm.weight"] = layer.input_layernorm.weight
        native[f"{prefix}.ffn_norm.weight"] = layer.post_attention_layernorm.weight
        put(
            f"{prefix}.attention.wq",
            f"{mlx_prefix}.self_attn.q_proj.weight",
            attention.q_proj.weight,
        )
        put(
            f"{prefix}.attention.wo",
            f"{mlx_prefix}.self_attn.o_proj.weight",
            attention.o_proj.weight,
        )
        native[f"{prefix}.attention.ssmax_scaling.s"] = attention.softmax_scaling.scale
        native[f"{prefix}.attention.ssmax_scaling.b"] = attention.softmax_scaling.bias
        if attention.owns_kv:
            native[f"{prefix}.attention.wkv_a_with_mqa.weight"] = (
                attention.kv_a_proj_with_mqa.weight
            )
            native[f"{prefix}.attention.kv_a_norm.weight"] = (
                attention.kv_a_layernorm.weight
            )
        # kv_b_proj, [heads * (nope + v), latent], from the absorbed halves
        embed_q = attention.embed_q.weight.swapaxes(-1, -2)  # [heads, nope, latent]
        native[f"{prefix}.attention.wkv_b.weight"] = mx.concatenate(
            [embed_q, attention.unembed_out.weight], axis=1
        ).reshape(-1, text.kv_lora_rank)
        if attention.indexer is not None:
            indexer = attention.indexer
            index = f"{prefix}.attention.indexer"
            put(
                f"{index}.wq_b",
                f"{mlx_prefix}.self_attn.indexer.wq_b.weight",
                indexer.wq_b.weight,
            )
            native[f"{index}.wk.weight"] = indexer.wk.weight
            native[f"{index}.weights_proj.weight"] = indexer.weights_proj.weight
            native[f"{index}.k_norm.weight"] = indexer.k_norm.weight
            native[f"{index}.k_norm.bias"] = indexer.k_norm.bias
            native[f"{index}.q_input_norm.weight"] = indexer.q_input_norm.weight
            native[f"{index}.q_input_norm.bias"] = indexer.q_input_norm.bias
            native[f"{index}.ssmax_scaling.s"] = indexer.softmax_scaling.scale
            native[f"{index}.ssmax_scaling.b"] = indexer.softmax_scaling.bias
        mlp = layer.mlp
        projections = (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj"))
        if isinstance(mlp, MoE):
            native[f"{prefix}.gate.weight"] = mlp.gate.weight
            for w, projection in projections:
                put(
                    f"{prefix}.shared_experts.{w}",
                    f"{mlx_prefix}.mlp.shared_experts.{projection}.weight",
                    getattr(mlp.shared_experts, projection).weight,
                )
                stacked = getattr(mlp.switch_mlp, projection).weight
                experts = []
                for e in range(text.n_routed_experts):
                    put(f"{prefix}.experts.{e}.{w}", "unused", stacked[e])
                    experts.append(rounded.pop("unused"))
                rounded[f"{mlx_prefix}.mlp.switch_mlp.{projection}.weight"] = mx.stack(
                    experts
                )
        else:
            assert isinstance(mlp, MLP)
            for w, projection in projections:
                put(
                    f"{prefix}.feed_forward.{w}",
                    f"{mlx_prefix}.mlp.{projection}.weight",
                    getattr(mlp, projection).weight,
                )
    return native, rounded


def test_the_official_checkpoint_loads_as_the_model_it_was_made_from() -> None:
    source = _random_model()
    native, rounded = _native(source)

    official = _random_model({"quant_method": "fp8", "weight_block_size": [128, 128]})
    weights = official.sanitize(native)
    official.load_weights(list(weights.items()), strict=True)
    # As if its weights were those the FP8 ones stand for
    source.load_weights(list(rounded.items()), strict=True)

    tokens = mx.array([[(7 * i) % 64 for i in range(12)]])
    expected = source(tokens)
    got = official(tokens)
    assert mx.allclose(got, expected, atol=1e-3).item(), mx.abs(got - expected).max()


def test_mlx_conversion_names_are_kept() -> None:
    model = _random_model()
    weights = dict(cast(list[tuple[str, mx.array]], tree_flatten(model.parameters())))
    assert set(model.sanitize(dict(weights))) == set(weights)


def _released_text_args() -> TextArgs:
    """The layer pattern of mistralai/Mistral-Large-4-1T-A52B's config.json."""
    n = 72
    indexer_types = ["full"] * 17 + [
        ("shared", "shared", "full", "full")[(i - 17) % 4] for i in range(17, n)
    ]
    kv_source_layers = [35 if i > 35 and (i - 35) % 4 == 0 else i for i in range(n)]
    return cast(
        TextArgs,
        TextArgs.from_dict(
            {
                "num_hidden_layers": n,
                "indexer_types": indexer_types,
                "kv_source_layers": kv_source_layers,
                "no_rope_layer_interval": 4,
            }
        ),
    )


def test_released_pattern() -> None:
    args = _released_text_args()
    assert args.kv_source_layers is not None and args.indexer_types is not None
    assert [i for i in range(72) if args.kv_source(i) != i] == list(range(39, 72, 4))
    assert args.indexer_types.count("shared") == 28
    # The layers that share 35's cache are NoPE, as 35 is, and run their own indexer
    assert not args.uses_rope(35)
    assert all(not args.uses_rope(i) and args.has_indexer(i) for i in range(39, 72, 4))


def _stages(size: int) -> list[PipelineStage]:
    args = _released_text_args()
    group = cast(mx.distributed.Group, None)
    return [
        PipelineStage.plan(args, group, r * 72 // size, (r + 1) * 72 // size, r, size)
        for r in range(size)
    ]


def test_a_pipeline_split_passes_on_layer_35s_cache_and_shared_top_k() -> None:
    first, second = _stages(2)
    assert (first.start, first.end, second.start) == (0, 36, 36)
    assert first.sent == (35,) and not first.sends_topk
    assert second.received == second.replicated == (35,) and not second.receives_topk

    stages = _stages(4)
    assert [(s.start, s.end) for s in stages] == [(0, 18), (18, 36), (36, 54), (54, 72)]
    # Layers 18 and 54 reuse the top-k of the layer before them
    assert [s.receives_topk for s in stages] == [False, True, False, True]
    assert [s.sends_topk for s in stages] == [True, False, True, False]
    # Layer 35's rows go from the second stage to the third, which reads them (39 ... 51)
    # and passes them on to the fourth (55 ... 71)
    assert [s.sent for s in stages] == [(), (35,), (35,), ()]
    assert [s.received for s in stages] == [(), (), (35,), (35,)]
    assert [s.replicated for s in stages] == [(), (), (35,), (35,)]


def test_a_stage_between_a_source_and_its_readers_passes_the_rows_on() -> None:
    args = _released_text_args()
    group = cast(mx.distributed.Group, None)
    # 36 to 38 read nothing of 35, but 39 on the next stage does
    middle = PipelineStage.plan(args, group, 36, 39, 1, 3)
    assert middle.received == (35,) and middle.replicated == () and middle.sent == (35,)
