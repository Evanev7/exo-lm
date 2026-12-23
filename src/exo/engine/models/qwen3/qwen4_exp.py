"""Qwen3.8-Flash-Next (config model_type ``qwen4_exp``): MLX definition of its text model.

Provenance:
- Ported from ``mlx_lm/models/qwen4_exp.py`` in rltakashige/mlx-lm at commit
  ca64b72634fe4862a041878a6a16d353bf86f7cf
  (https://github.com/rltakashige/mlx-lm/blob/ca64b72634fe4862a041878a6a16d353bf86f7cf/mlx_lm/models/qwen4_exp.py),
  MIT licence, Copyright (c) 2026 Apple Inc. Copied 2026-10-30. Upstream ml-explore/mlx-lm has
  no qwen4_exp model.
- The arithmetic follows Hugging Face transformers' ``qwen4_exp`` model
  (src/transformers/models/qwen4_exp/modeling_qwen4_exp.py at v5.22.0, Apache-2.0,
  Copyright 2026 The Qwen Team and The HuggingFace Inc. team), the reference this port is
  checked against.

What the model adds to Qwen3.5 / Qwen3-Next:
- Four residual streams mixed by gated hyper-connections; no layer norms and no final norm
  (a final mixer takes its place).
- A hashed n-gram embedding (PLE) at one linear-attention layer. Its table (51B parameters)
  stays in the checkpoint files: rows are read through memory maps on the host.
- Qwen Sparse Attention on the full-attention layers: an indexer picks 512 blocks of 4 keys
  per query, applied as a boolean mask on dense attention. While a query sees no more than
  512 complete blocks (2048 tokens) every key is picked and attention is plain causal.
- A sigmoid (not SiLU) output gate in the Gated DeltaNet layers.
- Zero-centred norm gains, applied as ``norm(x) * (1 + w)`` (in float32, as the reference).

Local changes against the fork's file:
- Plain MLX ops instead of the fork's Metal kernels and fusions (fused_ops, hc_small,
  qmv_small, moe_small, the atomic MoE sum, fused q/k/v, z/b/a and gate/up projections,
  hyper-connection injection rows fused into the mix projection, the deferred block
  combine). Projections keep the checkpoint's names and shapes, so tensor parallelism shards
  them like Qwen3.5's.
- The Gated DeltaNet, MoE experts and shared expert are upstream mlx-lm's qwen3_5 / qwen3_next
  modules. The router takes its softmax and top-k in float32, as the reference.
- Norm gains, the group norms and the indexer pooling are computed in float32 as the
  reference does, then cast back.
- The n-gram table reader handles 2/4/8-bit affine tables and unquantised ones, in equal
  row shards (the official layout, ``ngram_embedding.shard_N``, and mlx-vlm's / oMLX's,
  ``ngram_embedding.shards.N``, with or without a scalar ``weight_scale``) or one table per
  head (mlx-lm's, ``ngram_embedding.N``). The table is attached after loading
  (``Model.attach_ngram_table``) instead of through a model_path config field.
- Some conversions store the zero-centred norm gains as ``1 + w`` (mlx-lm's own qwen4_exp
  port, ml-explore/mlx-lm#2141, and others: see ``_gains_are_folded``), and mlx-lm's port
  stores the hyper-connections' ``block_inject_weight`` as the last ``hc_count`` rows of
  ``input_mix_weight_down``. The two are independent; ``sanitize`` takes each back to the
  reference's layout.
- The hash multipliers, prime table sizes and offsets are checked against the buffers the
  checkpoint stores.
- No speculative (MTP) rows, no row cache: the page cache keeps the table warm.
- Caches are mlx-lm's ArraysCache (the PLE layer's has four entries: the Gated DeltaNet's
  two, the PLE conv state and the n-gram context) and a KVCache that also keeps the
  indexer's keys.
- Sequences of different lengths decode in one batch: QSAKVCache merges into
  BatchQSAKVCache, and the indexer takes each row's own position. The n-gram context is
  cached relative to the EOS id, so that the zeros ArraysCache gives a row with no state
  are an empty context.
- ``positions`` and ``position_gap``, two arguments of the model's call, as qwen3_5.py's: the
  rotary positions of a prompt with an image, and how far the positions of the tokens after
  it are behind the cache's. They reach the attention and its indexer. The indexer rotates
  its blocks of keys again at every call, each to the position of its first token, so the
  caches keep the tokens' positions beside the indexer's keys once a row has had an image.
  The n-gram embedding hashes an image's tokens as the placeholder id they are, as the
  reference does.
- Strict typing.
"""

import json
import math
import re
import struct
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
from loguru import logger
from mlx import nn
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache, QuantizedKVCache
from mlx_lm.models.qwen3_5 import GatedDeltaNet as Qwen3_5GatedDeltaNet
from mlx_lm.models.qwen3_5 import TextModelArgs as Qwen3_5TextModelArgs
from mlx_lm.models.qwen3_next import Qwen3NextMLP, Qwen3NextRMSNormGated
from mlx_lm.models.switch_layers import SwitchGLU

from exo.engine.models.qwen3.positions import rotate

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float32]
AttentionMask = mx.array | Literal["causal"] | None
# What a row's rotary positions are ahead of its cache's by (behind: negative), for every
# row or each its own ([rows]); None where they are the cache's
PositionGap = int | mx.array | None


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "qwen4_exp_text"
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    layer_types: list[str] = field(default_factory=list[str])
    full_attention_interval: int = 4
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 262144
    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
    # Gated DeltaNet
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    # Hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 320
    # Qwen Sparse Attention
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    # Hashed n-gram embedding (PLE). ple_layer_ids are one-indexed.
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    ple_embed_dim: int | None = None
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_conv_kernel_size: int = 4
    # Not in the released config.json: the reference's default
    seed: int = 1234
    eos_token_id: int | list[int] = 248044
    # RoPE
    rope_parameters: dict[str, object] | None = None
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25

    def __post_init__(self) -> None:
        rope = self.rope_parameters or {}
        theta = rope.get("rope_theta", self.rope_theta)
        partial = rope.get("partial_rotary_factor", self.partial_rotary_factor)
        assert isinstance(theta, (int, float)) and isinstance(partial, (int, float))
        self.rope_theta = float(theta)
        self.partial_rotary_factor = float(partial)
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"qwen4_exp: unsupported rope_type {rope_type!r}")
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size
        if not self.layer_types:
            interval = self.full_attention_interval
            self.layer_types = [
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        # A truncated config keeps the first num_hidden_layers entries
        self.layer_types = self.layer_types[: self.num_hidden_layers]
        self.ple_layer_ids = sorted(set(self.ple_layer_ids))
        for layer_id in self.ple_layer_ids:
            if layer_id <= self.num_hidden_layers and (
                self.layer_types[layer_id - 1] != "linear_attention"
            ):
                raise ValueError(
                    "qwen4_exp: PLE layers must be linear-attention layers"
                )

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> Self:
        return cast(Self, super().from_dict(params))

    @property
    def eos_id(self) -> int:
        eos = self.eos_token_id
        return eos[0] if isinstance(eos, list) else eos

    @property
    def mrope_section(self) -> list[int]:
        """How many frequencies turn with a token's frame, its row and its column."""
        sections = (self.rope_parameters or {}).get("mrope_section", [11, 11, 10])
        return cast(list[int], sections)

    @property
    def ple_dim(self) -> int:
        assert self.ple_embed_dim is not None
        return self.ple_embed_dim

    def gated_delta_net_args(self) -> Qwen3_5TextModelArgs:
        """The fields mlx-lm's Qwen3.5 GatedDeltaNet reads."""
        return Qwen3_5TextModelArgs.from_dict(
            {
                "model_type": "qwen3_5_text",
                "hidden_size": self.hidden_size,
                "intermediate_size": 0,
                "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "rms_norm_eps": self.rms_norm_eps,
                "vocab_size": self.vocab_size,
                "num_key_value_heads": self.num_key_value_heads,
                "max_position_embeddings": self.max_position_embeddings,
                "linear_num_value_heads": self.linear_num_value_heads,
                "linear_num_key_heads": self.linear_num_key_heads,
                "linear_key_head_dim": self.linear_key_head_dim,
                "linear_value_head_dim": self.linear_value_head_dim,
                "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
                "head_dim": self.head_dim,
            }
        )


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict[str, object]

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> Self:
        if "text_config" not in params:
            params = {**params, "text_config": params}
        return cast(Self, super().from_dict(params))


# ----------------------------------------------------------------------------- norms


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm with a zero-centred gain: ``norm(x) * (1 + weight)``, in float32.

    With ``group_size`` the statistic is taken over each group of the last axis (one per
    hyper-connection stream); the gain spans the whole axis.
    """

    def __init__(self, dims: int, eps: float, group_size: int | None = None):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        y = x.astype(mx.float32)
        if self.group_size is not None:
            y = y.reshape(*x.shape[:-1], -1, self.group_size)
        y = mx.fast.rms_norm(y, None, self.eps).reshape(*x.shape)
        return (y * (1.0 + self.weight.astype(mx.float32))).astype(x.dtype)


class SigmoidGatedRMSNorm(Qwen3NextRMSNormGated):
    """The Gated DeltaNet output norm with a sigmoid gate (Qwen3.5's is SiLU):
    ``norm(x) * weight * sigmoid(gate)``. The gain is conventional (not zero-centred)."""

    def __call__(
        self, hidden_states: mx.array, gate: mx.array | None = None
    ) -> mx.array:
        y = mx.fast.rms_norm(hidden_states, self.weight, self.eps)
        if gate is None:
            return y
        gated = mx.sigmoid(gate.astype(mx.float32)) * y.astype(mx.float32)
        return gated.astype(hidden_states.dtype)


# ------------------------------------------------------------------ hyper-connections


class GatedResidual(nn.Module):
    """Mixes the ``hc_count`` residual streams into one block input and, with
    ``use_combine``, gives the weights that add the block's output back to each stream."""

    def __init__(self, args: TextArgs, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        hc_dims = self.hc_count * self.hidden_size
        self.hc_norm = ZeroCenteredRMSNorm(
            hc_dims, args.rms_norm_eps, group_size=self.hidden_size
        )
        self.input_mix_weight_down = nn.Linear(hc_dims, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_dims, bias=False)
        self.block_inject_weight: nn.Linear | None = (
            nn.Linear(hc_dims, self.hc_count, bias=False) if use_combine else None
        )

    def mix(self, hyper: mx.array) -> tuple[mx.array, mx.array | None]:
        """(block input, injection weights or None) for the streams ``hyper``."""
        normed = self.hc_norm(hyper)
        weights = nn.silu(self.input_mix_weight_down(normed) / self.hc_count)
        weights = mx.sigmoid(self.input_mix_weight_up(weights))
        streams_shape = (*hyper.shape[:-1], self.hc_count, self.hidden_size)
        mixed = (weights.reshape(*streams_shape) * normed.reshape(*streams_shape)).mean(
            axis=-2
        )
        if self.block_inject_weight is None:
            return mixed, None
        inject = 2 * mx.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, inject


def add_to_streams(hyper: mx.array, block_out: mx.array, inject: mx.array) -> mx.array:
    """streams + block output scaled per stream by the injection weights."""
    injection = block_out[..., None, :] * inject[..., None]
    return hyper + injection.reshape(*hyper.shape)


# -------------------------------------------------------------- hashed n-gram (PLE)

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def layer_multipliers(
    vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    """The odd hash multipliers of one PLE layer, derived as the reference does."""
    half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    return [
        2
        * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound)
        + 1
        for i in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class NGramHasher:
    """Row ids of the n-gram table for a token history, computed on the host as the
    reference computes them (int64 arithmetic that wraps, history reset at EOS)."""

    def __init__(self, args: TextArgs, ple_layer_index: int):
        self.ngram_size = args.ngram_size
        self.context_len = args.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = self.context_len * args.heads_per_ngram
        self.eos = args.eos_id
        sizes: list[int] = []
        offsets: list[int] = []
        total = 0
        for head in range(self.ngram_heads):
            global_head = ple_layer_index * self.ngram_heads + head
            size = _nth_prime_after(args.ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        divisor = args.make_ngram_vocab_size_divisible_by
        self.rows = -(-total // divisor) * divisor
        self.sizes: IntArray = np.array(sizes, dtype=np.int64)
        self.offsets: IntArray = np.array(offsets, dtype=np.int64)
        self.multipliers = layer_multipliers(
            args.vocab_size, args.ngram_size, ple_layer_index, args.seed
        )

    def check_buffers(
        self,
        multipliers: Sequence[int],
        vocab_sizes: Sequence[int],
        offsets: Sequence[int],
    ) -> None:
        """Raise if the checkpoint's stored hash buffers differ from the derived ones (a
        wrong seed or table layout gives plausible but wrong embeddings)."""
        if (
            list(multipliers) != self.multipliers
            or list(vocab_sizes) != self.sizes.tolist()
            or list(offsets) != self.offsets.tolist()
        ):
            raise ValueError(
                "qwen4_exp: the checkpoint's n-gram hash buffers do not match the ones "
                "derived from the config (seed, vocabulary sizes)"
            )

    def _shift(self, ids: IntArray, shift: int) -> IntArray:
        """Shift right by ``shift`` without reaching back past an EOS."""
        if shift == 0:
            return ids
        batch, length = np.size(ids, 0), np.size(ids, 1)
        positions = np.arange(length, dtype=np.int64)
        eos_positions = np.where(np.equal(ids, self.eos), positions[None], -1)
        previous_eos = np.concatenate(
            [
                np.full((batch, 1), -1, dtype=np.int64),
                np.maximum.accumulate(eos_positions, axis=1)[:, :-1],
            ],
            axis=1,
        )
        in_segment = positions[None] - (previous_eos + 1)
        source = positions - shift
        gather = np.broadcast_to(np.maximum(source, 0)[None], (batch, length))
        shifted = np.take_along_axis(ids, gather, axis=1)
        valid = (in_segment >= shift) & (source[None] >= 0)
        return np.where(valid, shifted, np.int64(self.eos))

    def __call__(self, history: IntArray) -> IntArray:
        """(B, T) token history -> (B, T, ngram_heads) row ids."""
        shifted = [self._shift(history, s) for s in range(self.ngram_size)]
        blocks: list[IntArray] = []
        with np.errstate(over="ignore"):
            for ngram in range(2, self.ngram_size + 1):
                lo = (ngram - 2) * self.heads_per_ngram
                hi = lo + self.heads_per_ngram
                mixed: IntArray = shifted[0] * np.int64(self.multipliers[0])
                for position in range(1, ngram):
                    term: IntArray = shifted[position] * np.int64(
                        self.multipliers[position]
                    )
                    mixed = np.bitwise_xor(mixed, term)
                row_ids: IntArray = (
                    np.expand_dims(mixed, -1) % self.sizes[lo:hi] + self.offsets[lo:hi]
                )
                blocks.append(row_ids)
        return np.concatenate(blocks, axis=-1)


# Equal row shards (`shard_N` official, `shards.N` mlx-vlm / oMLX) or, with no marker, one
# table per head (`N`, mlx-lm)
_SHARD_KEY = re.compile(
    r"^(?P<prefix>.*\.ple\.ple_embedding\.ngram_embedding)\.(?P<marker>shards\.|shard_)?"
    r"(?P<shard>\d+)\.(?P<name>weight|scales|biases)$"
)
_FLOAT_DTYPES: dict[str, np.dtype[np.generic]] = {
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
}


def _to_float32(raw: npt.NDArray[np.generic], dtype: str) -> FloatArray:
    if dtype == "BF16":
        bits = raw.astype(np.uint32) << np.uint32(16)
        return bits.view(np.float32)
    return raw.astype(np.float32)


@dataclass(frozen=True)
class _TableShard:
    weight: npt.NDArray[np.generic]
    weight_dtype: str
    scales: npt.NDArray[np.generic] | None
    biases: npt.NDArray[np.generic] | None
    scale_dtype: str


class NGramTable:
    """The n-gram table, left in the checkpoint's safetensors files and read row by row
    through memory maps. Takes 2/4/8-bit affine shards (with scales and biases) or
    unquantised BF16/F16/F32 shards, as equal row shards of the whole table or as one
    table per head (``per_head``; together they are the whole table, less its padding).
    A scalar ``weight_scale`` next to the shards scales every row."""

    def __init__(self, model_path: Path, prefix: str, width: int):
        self.width = width
        index = cast(
            dict[str, object],
            json.loads((model_path / "model.safetensors.index.json").read_text()),
        )
        weight_map = cast(dict[str, str], index["weight_map"])
        found: dict[int, dict[str, str]] = {}
        markers: set[str | None] = set()
        for key in weight_map:
            match = _SHARD_KEY.match(key)
            if match is not None and match["prefix"] == prefix:
                found.setdefault(int(match["shard"]), {})[match["name"]] = key
                markers.add(match["marker"])
        if not found or sorted(found) != list(range(len(found))):
            raise ValueError(f"qwen4_exp: no complete n-gram table under {prefix}")
        if len(markers) != 1:
            raise ValueError(f"qwen4_exp: mixed n-gram table layouts under {prefix}")
        self.per_head = markers == {None}
        headers: dict[str, tuple[int, dict[str, dict[str, object]]]] = {}

        def memmap(key: str) -> tuple[npt.NDArray[np.generic], str]:
            file_name = weight_map[key]
            if file_name not in headers:
                with (model_path / file_name).open("rb") as fh:
                    length = cast(int, struct.unpack("<Q", fh.read(8))[0])
                    header = cast(
                        dict[str, dict[str, object]], json.loads(fh.read(length))
                    )
                headers[file_name] = (8 + length, header)
            base, header = headers[file_name]
            info = header[key]
            dtype_name = cast(str, info["dtype"])
            dtype: np.dtype[np.generic]
            if dtype_name == "U32":
                dtype = np.dtype("<u4")
            elif dtype_name in _FLOAT_DTYPES:
                dtype = _FLOAT_DTYPES[dtype_name]
            else:
                raise ValueError(
                    f"qwen4_exp: n-gram tensor {key} has dtype {dtype_name}"
                )
            start = cast(list[int], info["data_offsets"])[0]
            shape = tuple(cast(list[int], info["shape"]))
            array = cast(
                npt.NDArray[np.generic],
                np.memmap(
                    model_path / file_name,
                    dtype=dtype,
                    mode="r",
                    offset=base + start,
                    shape=shape,
                ),
            )
            return array, dtype_name

        self.shards: list[_TableShard] = []
        starts = [0]
        for shard in range(len(found)):
            names = found[shard]
            weight, weight_dtype = memmap(names["weight"])
            scales = biases = None
            scale_dtype = ""
            if weight_dtype == "U32":
                if "scales" not in names or "biases" not in names:
                    raise ValueError("qwen4_exp: quantised n-gram shards need biases")
                scales, scale_dtype = memmap(names["scales"])
                biases, _ = memmap(names["biases"])
            self.shards.append(
                _TableShard(weight, weight_dtype, scales, biases, scale_dtype)
            )
            starts.append(starts[-1] + int(np.size(weight, 0)))
        self.starts: IntArray = np.array(starts, dtype=np.int64)
        self.rows = starts[-1]
        first = self.shards[0]
        if first.weight_dtype == "U32":
            assert first.scales is not None
            self.bits = int(np.size(first.weight, 1)) * 32 // width
            self.group_size = width // int(np.size(first.scales, 1))
            if self.bits not in (2, 4, 8) or width % self.group_size:
                raise ValueError(
                    f"qwen4_exp: unsupported n-gram quantisation ({self.bits} bits)"
                )
        else:
            self.bits = 0
            self.group_size = 0
            if np.size(first.weight, 1) != width:
                raise ValueError("qwen4_exp: the n-gram table width does not match")
        # oMLX writes one (of 1.0 in its Qwen4-35B-A3B conversions); the official FP8
        # checkpoint scales its FP8 table by it, which this reader does not take.
        self.scale = 1.0
        scale_key = f"{prefix}.weight_scale"
        if scale_key in weight_map:
            raw_scale, scale_dtype_name = memmap(scale_key)
            if np.size(raw_scale) != 1:
                raise ValueError(f"qwen4_exp: {scale_key} is not a scalar")
            self.scale = float(
                _to_float32(np.asarray(raw_scale), scale_dtype_name).reshape(-1)[0]
            )
        self.files = sorted(
            {
                model_path / weight_map[key]
                for names in found.values()
                for key in names.values()
            }
        )

    def prewarm(self) -> None:
        """Read the table's files once so that row reads hit the page cache (a cold row
        is a random disk read)."""
        buffer = bytearray(64 << 20)
        for file in self.files:
            with file.open("rb", buffering=0) as fh:
                while fh.readinto(buffer):
                    pass

    def _dequantize(self, shard: _TableShard, rows: IntArray) -> FloatArray:
        weight = np.asarray(shard.weight[rows])
        if shard.weight_dtype != "U32":
            return _to_float32(weight, shard.weight_dtype)
        assert shard.scales is not None and shard.biases is not None
        per_word = 32 // self.bits
        shifts = (self.bits * np.arange(per_word, dtype=np.uint32))[None, None]
        mask = np.uint32((1 << self.bits) - 1)
        packed = (weight.astype(np.uint32)[..., None] >> shifts) & mask
        values = packed.reshape(len(rows), -1, self.group_size).astype(np.float32)
        scales = _to_float32(np.asarray(shard.scales[rows]), shard.scale_dtype)
        biases = _to_float32(np.asarray(shard.biases[rows]), shard.scale_dtype)
        return (values * scales[..., None] + biases[..., None]).reshape(len(rows), -1)

    def __call__(self, ids: IntArray) -> FloatArray:
        """Rows (n, width) in float32 of the row ids ``ids`` (n,)."""
        unique, inverse = np.unique(ids, return_inverse=True)
        out = np.empty((len(unique), self.width), dtype=np.float32)
        shard_of = np.searchsorted(self.starts, unique, side="right") - 1
        starts = cast(list[int], self.starts.tolist())
        for shard in cast(list[int], np.unique(shard_of).tolist()):
            selected = np.flatnonzero(np.equal(shard_of, shard))
            local: IntArray = np.take(unique, selected) - np.int64(starts[shard])
            out[selected] = self._dequantize(self.shards[shard], local)
        if self.scale != 1.0:
            out *= np.float32(self.scale)
        return out[inverse]

    @property
    def part_rows(self) -> list[int]:
        """The rows of each shard (of each head's table, when ``per_head``)."""
        return cast(list[int], np.diff(self.starts).tolist())


class _NGramTableShard(nn.Module):
    def __init__(self, rows: int, width: int):
        super().__init__()
        self.weight = mx.zeros((rows, width))


class _NGramTableHolder(nn.Module):
    """Holds the whole table, as one shard under mlx-vlm's and oMLX's name
    (``ngram_embedding.shards.0``), until ``sanitize`` drops it: a tiny checkpoint saves it
    from there (tests/tiny.py), and every checkpoint's is read from its files
    (``Model.attach_ngram_table``). Not the official ``shard_N``: under this model's own
    ``language_model.`` prefix, that name marks norm gains stored as ``1 + w``
    (``_gains_are_folded``)."""

    def __init__(self, rows: int, width: int):
        super().__init__()
        self.shards = [_NGramTableShard(rows, width)]


class NGramEmbedding(nn.Module):
    """The hashed n-gram embedding: row ids from the hasher, rows from the table."""

    def __init__(self, args: TextArgs, ple_layer_index: int):
        super().__init__()
        self.ple_layer_index = ple_layer_index
        self.hasher = NGramHasher(args, ple_layer_index)
        self.width = args.ple_dim // self.hasher.ngram_heads
        self._table: NGramTable | None = None
        # The table and the hash buffers stored beside it, under the checkpoint's names,
        # until sanitize checks the buffers and drops both (drop_checkpoint_tensors). Never
        # evaluated: the whole table would be 51B parameters.
        self.ngram_embedding: nn.Module = _NGramTableHolder(
            self.hasher.rows, self.width
        )
        self.layer_multipliers = mx.array(self.hasher.multipliers, dtype=mx.int64)
        self.ngram_heads_vocab_sizes = mx.array(self.hasher.sizes)
        self.ngram_heads_offsets = mx.array(self.hasher.offsets)

    def drop_checkpoint_tensors(self) -> None:
        """Take the table and the hash buffers out of the parameters: the table is read
        from the files instead, and the buffers are only checked."""
        for name in ("ngram_embedding", *_HASH_BUFFERS):
            self.pop(name, None)

    @property
    def table(self) -> NGramTable | None:
        return self._table

    def attach(self, table: NGramTable) -> None:
        sizes = cast(list[int], self.hasher.sizes.tolist())
        if table.per_head:
            # One table per head, in head order: the whole table without its padding
            if table.part_rows != sizes or table.width != self.width:
                raise ValueError(
                    f"qwen4_exp: the n-gram tables per head have {table.part_rows} rows "
                    f"of width {table.width}, the config gives {sizes} of {self.width}"
                )
        elif table.rows != self.hasher.rows or table.width != self.width:
            raise ValueError(
                f"qwen4_exp: the n-gram table has {table.rows} rows of width "
                f"{table.width}, the config gives {self.hasher.rows} of {self.width}"
            )
        self._table = table

    def rows(self, ids: IntArray, dtype: mx.Dtype) -> mx.array:
        """Embeddings (..., ple_embed_dim) of row ids (..., ngram_heads)."""
        if self._table is None:
            raise RuntimeError(
                "qwen4_exp: the n-gram table is not attached "
                "(Model.attach_ngram_table after loading)"
            )
        rows = self._table(ids.reshape(-1))
        shape = [np.size(ids, axis) for axis in range(ids.ndim)]
        shape[-1] *= self.width
        return mx.array(rows).reshape(*shape).astype(dtype)


# The PLE layer's cache entries, after the Gated DeltaNet's (0: conv state, 1: state)
_PLE_CONV = 2
_PLE_CONTEXT = 3


class PLELayer(nn.Module):
    """Adds the hashed n-gram features of each token to the residual streams."""

    def __init__(self, args: TextArgs, ple_layer_index: int):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_dims = self.hidden_size * self.hc_count
        self.ple_embedding = NGramEmbedding(args, ple_layer_index)
        self.state_len = (args.ple_conv_kernel_size - 1) * args.ngram_size
        self.key_proj = nn.Linear(args.ple_dim, hc_dims, bias=False)
        self.value_proj = nn.Linear(args.ple_dim, self.hidden_size, bias=False)
        eps = args.rms_norm_eps
        self.norm_key = ZeroCenteredRMSNorm(hc_dims, eps, group_size=self.hidden_size)
        self.norm_query = ZeroCenteredRMSNorm(hc_dims, eps, group_size=self.hidden_size)
        self.norm_conv = ZeroCenteredRMSNorm(hc_dims, eps, group_size=self.hidden_size)
        self.conv1d = nn.Conv1d(
            hc_dims,
            hc_dims,
            kernel_size=args.ple_conv_kernel_size,
            dilation=args.ngram_size,
            groups=hc_dims,
            bias=False,
        )

    def _ngram_ids(self, ids: IntArray, cache: ArraysCache | None) -> IntArray:
        """Row ids (B, L, heads) of the tokens ``ids`` (B, L), after the cached context."""
        hasher = self.ple_embedding.hasher
        batch = int(np.size(ids, 0))
        context = (
            cast(mx.array | None, cache[_PLE_CONTEXT]) if cache is not None else None
        )
        # Cached as the distance to EOS, what an empty context is filled with: a batch
        # gives a row that joins without state zeros (ArraysCache.extend)
        if context is not None:
            previous = np.array(context, dtype=np.int64) + hasher.eos
        else:
            previous = np.full((batch, hasher.context_len), hasher.eos, dtype=np.int64)
        history = np.concatenate([previous, ids], axis=1)
        if cache is not None:
            cache[_PLE_CONTEXT] = mx.array(
                history[:, -hasher.context_len :] - hasher.eos
            )
        return hasher(history)[:, -ids.shape[1] :]

    def _short_conv(self, x: mx.array, cache: ArraysCache | None) -> mx.array:
        state = cast(mx.array | None, cache[_PLE_CONV]) if cache is not None else None
        if state is None:
            state = mx.zeros((x.shape[0], self.state_len, x.shape[-1]), dtype=x.dtype)
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[_PLE_CONV] = mx.contiguous(conv_input[:, -self.state_len :])
        return nn.silu(self.conv1d(conv_input))

    def __call__(
        self, hyper: mx.array, ids: IntArray, cache: ArraysCache | None
    ) -> mx.array:
        batch, length, _ = hyper.shape
        streams = (batch, length, self.hc_count, self.hidden_size)
        embedding = self.ple_embedding.rows(self._ngram_ids(ids, cache), hyper.dtype)
        key = self.norm_key(self.key_proj(embedding)).reshape(*streams)
        value = self.value_proj(embedding)
        query = self.norm_query(hyper).reshape(*streams)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(*hyper.shape)
        return gated + self._short_conv(self.norm_conv(gated), cache)


# -------------------------------------------------------------------------- attention


def _counted_positions(
    offset: int | mx.array, length: int, gap: PositionGap = None
) -> mx.array:
    """The three positions, all the same, of each of ``length`` tokens of text from
    ``offset`` on: (B, length, 3), or (1, length, 3) for one offset."""
    first = offset if gap is None else offset + gap
    starts = first[:, None] if isinstance(first, mx.array) else mx.array([[first]])
    counted = (starts + mx.arange(length)[None]).astype(mx.int32)
    return mx.broadcast_to(counted[..., None], (*counted.shape, 3))


class QSAKVCache(KVCache):
    """A KVCache that also keeps the indexer's raw keys (B, L, index_head_dim) and, once the
    sequence has had an image, its tokens' rotary positions (B, L, 3). Without them a
    token's position is its place in the cache."""

    def __init__(self) -> None:
        super().__init__()
        self.index_keys: mx.array | None = None
        self.index_positions: mx.array | None = None

    def update_index(self, keys: mx.array) -> mx.array:
        """Store ``keys`` (B, S, D) at the current offset (the attention keys of the same
        tokens are stored after) and return the keys of every token so far."""
        previous, length = self.offset, keys.shape[1]
        step = self.step
        if self.index_keys is None or previous + length > self.index_keys.shape[1]:
            batch, _, dims = keys.shape
            grow = ((step + length - 1) // step) * step
            new = mx.zeros((batch, grow, dims), keys.dtype)
            if self.index_keys is not None:
                kept = self.index_keys[:, :previous]
                new = mx.concatenate([kept, new], axis=1)
            self.index_keys = new
        self.index_keys[:, previous : previous + length] = keys
        return self.index_keys[:, : previous + length]

    def update_positions(
        self, batch: int, length: int, positions: mx.array | None, gap: PositionGap
    ) -> mx.array | None:
        """Store the positions of the next ``length`` tokens, which are ``positions``
        (B, S, 3) or else the cache's and ``gap``, and return every token's so far; None
        while they are all the cache's. Before the attention keys are, as update_index."""
        previous = self.offset
        kept = self.index_positions
        if kept is None:
            if positions is None and gap is None:
                return None
            kept = _counted_positions(0, previous)
        if positions is None:
            positions = _counted_positions(previous, length, gap)
        shape = (batch, length, 3)
        # Grown by what is added: 12 bytes a token
        self.index_positions = mx.concatenate(
            [
                mx.broadcast_to(kept[:, :previous], (batch, previous, 3)),
                mx.broadcast_to(positions.astype(mx.int32), shape),
            ],
            axis=1,
        )
        return self.index_positions

    @property
    def nbytes(self) -> int:
        kept = (self.index_keys, self.index_positions)
        return super().nbytes + sum(a.nbytes for a in kept if a is not None)

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        # A quantized cache would drop the indexer's keys and silently attend densely
        raise ValueError("Qwen Sparse Attention does not support a quantized KV cache")

    @classmethod
    def merge(cls, caches: "list[QSAKVCache]") -> "BatchQSAKVCache":
        return BatchQSAKVCache.merge(caches)


class BatchQSAKVCache(BatchKVCache):
    """Sequences of different lengths decoding together, one row each. The attention keys
    and values are left-padded, as BatchKVCache keeps them. The indexer's keys (B, L,
    index_head_dim) are left-aligned instead (a row's token i is at column i, whatever
    follows its last token is unused), so that every row's blocks start at the same
    columns; `to_key_columns` takes a selection made there to the attention keys. So are the
    tokens' positions (B, L, 3), kept for every row once one has had an image."""

    def __init__(self, left_padding: list[int]) -> None:
        super().__init__(left_padding)
        self.index_keys: mx.array | None = None
        self.index_positions: mx.array | None = None

    def update_index(self, keys: mx.array) -> mx.array:
        """Store ``keys`` (B, S, D) after each row's last token (the attention keys of the
        same tokens are stored after) and return the keys so far, as wide as the longest
        row."""
        batch, length, dims = keys.shape
        end = self._idx + length
        if self.index_keys is None or end > self.index_keys.shape[1]:
            # Its own array: the update below is in place
            grown = mx.zeros((batch, end + self.step, dims), keys.dtype)
            if self.index_keys is not None:
                grown[:, : self.index_keys.shape[1]] = self.index_keys
            self.index_keys = grown
        rows = mx.arange(batch)[:, None]
        columns = self.offset[:, None] + mx.arange(length)[None]
        self.index_keys[rows, columns] = keys
        return self.index_keys[:, :end]

    def update_positions(
        self, batch: int, length: int, positions: mx.array | None, gap: PositionGap
    ) -> mx.array | None:
        """As QSAKVCache's, each row's after its own last token."""
        end = self._idx + length
        kept = self.index_positions
        if kept is None:
            if positions is None and gap is None:
                return None
            kept = mx.broadcast_to(_counted_positions(0, end), (batch, end, 3))
        if positions is None:
            positions = _counted_positions(self.offset, length, gap)
        if end > kept.shape[1]:
            kept = mx.pad(kept, [(0, 0), (0, end + self.step - kept.shape[1]), (0, 0)])
        rows = mx.arange(batch)[:, None]
        columns = self.offset[:, None] + mx.arange(length)[None]
        kept[rows, columns] = positions.astype(mx.int32)
        self.index_positions = kept
        return kept[:, :end]

    def to_key_columns(self, selected: mx.array) -> mx.array:
        """``selected`` (B, S, L), a flag for each of a row's tokens, as flags for the
        columns of the attention keys: shifted right by the row's padding, which is not
        selected."""
        source = mx.arange(selected.shape[-1])[None] - self.left_padding[:, None]
        shifted = mx.take_along_axis(
            selected,
            mx.broadcast_to(mx.maximum(source, 0)[:, None], selected.shape),
            axis=-1,
        )
        return shifted & (source >= 0)[:, None]

    @property
    def nbytes(self) -> int:
        kept = (self.index_keys, self.index_positions)
        return int(super().nbytes) + sum(a.nbytes for a in kept if a is not None)

    def filter(self, batch_indices: list[int]) -> None:
        index_keys, positions = self.index_keys, self.index_positions
        super().filter(batch_indices)
        rows = mx.array(batch_indices)
        # No wider than the longest row left
        if index_keys is not None:
            self.index_keys = index_keys[rows, : self._idx]
        if positions is not None:
            self.index_positions = positions[rows, : self._idx]

    def extend(self, other: "BatchQSAKVCache") -> None:
        ours, theirs = self._index_keys_and_rows(), other._index_keys_and_rows()
        positions = [
            (cache.index_positions, cache._idx, cache.offset.shape[0])
            for cache in (self, other)
        ]
        super().extend(other)
        self.index_positions = self._joined_positions(positions)
        like = next((keys for keys, _ in (ours, theirs) if keys is not None), None)
        if like is None:
            return
        padded: list[mx.array] = []
        for keys, rows in (ours, theirs):
            part = (
                mx.zeros((rows, 0, like.shape[2]), like.dtype) if keys is None else keys
            )
            part = part[:, : self._idx]
            padded.append(
                mx.pad(part, [(0, 0), (0, self._idx - part.shape[1]), (0, 0)])
            )
        self.index_keys = mx.concatenate(padded)

    def _joined_positions(
        self, parts: list[tuple[mx.array | None, int, int]]
    ) -> mx.array | None:
        """The positions of batches of rows (each its positions, its longest row's length
        and how many rows it has) as one batch's, as wide as its longest row; None when no
        batch has any. A batch without has its rows' places."""
        if all(positions is None for positions, _, _ in parts):
            return None
        joined: list[mx.array] = []
        for positions, longest, rows in parts:
            kept = (
                mx.broadcast_to(_counted_positions(0, longest), (rows, longest, 3))
                if positions is None
                else positions[:, :longest]
            )
            joined.append(
                mx.pad(kept, [(0, 0), (0, self._idx - kept.shape[1]), (0, 0)])
            )
        return mx.concatenate(joined)

    def _index_keys_and_rows(self) -> tuple[mx.array | None, int]:
        index_keys = self.index_keys
        if index_keys is not None:
            # The longest row's length: the rest is unused
            index_keys = index_keys[:, : self._idx]
        return index_keys, self.offset.shape[0]

    def extract(self, idx: int) -> QSAKVCache:
        plain = super().extract(idx)
        cache = QSAKVCache()
        cache.keys, cache.values, cache.offset = plain.keys, plain.values, plain.offset
        if self.index_keys is not None:
            cache.index_keys = mx.contiguous(
                self.index_keys[idx : idx + 1, : cache.offset]
            )
        if self.index_positions is not None:
            cache.index_positions = mx.contiguous(
                self.index_positions[idx : idx + 1, : cache.offset]
            )
        return cache

    @classmethod
    def merge(cls, caches: list[QSAKVCache]) -> "BatchQSAKVCache":  # type: ignore[override]
        lengths = [c.offset for c in caches]
        longest = max(lengths)
        if longest == 0:
            return cls([0] * len(caches))
        merged = super().merge(caches)
        assert isinstance(merged, cls)
        like = next(c.index_keys for c in caches if c.index_keys is not None)
        index_keys = mx.zeros((len(caches), longest, like.shape[2]), like.dtype)
        for row, (length, cache) in enumerate(zip(lengths, caches, strict=True)):
            if length:
                assert cache.index_keys is not None
                index_keys[row : row + 1, :length] = cache.index_keys[:, :length]
        merged.index_keys = index_keys
        merged.index_positions = merged._joined_positions(
            [(cache.index_positions, cache.offset, 1) for cache in caches]
        )
        return merged


# A layer's cache: for one sequence, or for the rows of a batch
LayerCache = ArraysCache | QSAKVCache | BatchQSAKVCache


class QSAIndexer(nn.Module):
    """Picks, per query, ``indexer_budget / compress_ratio`` blocks of
    ``compress_ratio`` keys. Returns the boolean mask of the keys each query attends to,
    or None while every query sees no more complete blocks than that (dense causal
    attention is then exact)."""

    def __init__(self, args: TextArgs, rotary_dims: int):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.head_dim = args.indexer_head_dim
        self.ratio = args.indexer_compress_ratio
        self.block_topk = args.indexer_budget // self.ratio
        self.rotary_dims = rotary_dims
        self.rope_theta = args.rope_theta
        self.mrope_section = args.mrope_section
        self.index_qk_proj = nn.Linear(
            args.hidden_size,
            (self.n_heads + args.indexer_kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)
        self.k_layernorm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)

    def _rope(
        self, x: mx.array, offset: int | mx.array = 0, scale: float = 1.0
    ) -> mx.array:
        return mx.fast.rope(
            x,
            self.rotary_dims,
            traditional=False,
            base=self.rope_theta,
            scale=scale,
            offset=offset,
        )

    def _rotate(self, x: mx.array, positions: mx.array) -> mx.array:
        """``x`` (B, heads, S, D) rotated to ``positions`` (B, 3, S)."""
        return rotate(
            x, positions, self.rotary_dims, self.rope_theta, self.mrope_section
        )

    def select(
        self,
        x: mx.array,
        cache: QSAKVCache | BatchQSAKVCache | None,
        positions: mx.array | None = None,
        position_gap: PositionGap = None,
    ) -> mx.array | None:
        """``positions`` (B, 3, S) or ``position_gap`` as the attention's. They say only
        what queries and blocks are rotated by: which tokens a block has, and which blocks
        a query can see, go by the tokens' places in the cache."""
        batch, length, _ = x.shape
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.head_dim
        queries = qk[..., :split].reshape(batch, length, self.n_heads, self.head_dim)
        raw_keys = qk[..., split:].reshape(batch, length, self.head_dim)
        # Where the rows are: one position for all of them, or (in a batch) one each
        offset: int | mx.array = 0
        given = None if positions is None else positions.swapaxes(1, 2)
        # Every token's position, (B, L, 3); None while they are all their places
        all_positions: mx.array | None
        if cache is not None:
            offset = cache.offset
            raw_keys = cache.update_index(raw_keys)
            all_positions = cache.update_positions(batch, length, given, position_gap)
        elif given is None and position_gap is not None:
            all_positions = _counted_positions(0, length, position_gap)
        else:
            all_positions = given
        # In a batch, the longest row's: a shorter row's keys end before
        kv_len = raw_keys.shape[1]
        n_blocks = kv_len // self.ratio
        if n_blocks <= self.block_topk:
            return None

        # Blocks of `ratio` keys, mean-pooled in float32, normed, and rotated to the
        # position of their first token: i * ratio for block i, unless an image came before
        pooled = raw_keys[:, : n_blocks * self.ratio].reshape(
            batch, n_blocks, self.ratio, self.head_dim
        )
        pooled = pooled.astype(mx.float32).mean(axis=2).astype(raw_keys.dtype)
        pooled = self.k_layernorm(pooled)[:, None]
        if all_positions is None:
            pooled = self._rope(pooled, scale=float(self.ratio))
        else:
            firsts = all_positions[:, : n_blocks * self.ratio : self.ratio]
            pooled = self._rotate(pooled, firsts.swapaxes(1, 2))
        queries = self.q_layernorm(queries).transpose(0, 2, 1, 3)
        if positions is not None:
            queries = self._rotate(queries, positions)
        else:
            gap = 0 if position_gap is None else position_gap
            queries = self._rope(queries, offset=offset + gap)
        scores = queries.astype(mx.float32) @ pooled.astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)

        # A query can pick the complete blocks that end at or before it. (B or 1, S):
        starts = (
            offset[:, None] if isinstance(offset, mx.array) else mx.array([[offset]])
        )
        positions = starts + mx.arange(length)[None]
        complete = (positions + 1) // self.ratio
        visible = mx.arange(n_blocks)[None, None] < complete[..., None]
        visible = mx.broadcast_to(visible, scores.shape)
        scores = mx.where(visible, scores, -mx.inf)
        top = mx.argpartition(-scores, self.block_topk - 1, axis=-1)[
            ..., : self.block_topk
        ]
        picked = mx.take_along_axis(visible, top, axis=-1)
        # Unpicked slots scatter to an extra column that is dropped
        keep = mx.put_along_axis(
            mx.zeros((batch, length, n_blocks + 1), dtype=mx.bool_),
            mx.where(picked, top, n_blocks),
            mx.array(True),
            axis=-1,
        )[..., :n_blocks]
        keep = mx.repeat(keep, self.ratio, axis=-1)
        rest = kv_len - n_blocks * self.ratio
        if rest:
            keep = mx.concatenate(
                [keep, mx.zeros((batch, length, rest), dtype=mx.bool_)], axis=-1
            )
        # The query's own incomplete block (up to and including itself) is always kept
        tokens = mx.arange(kv_len)[None, None]
        own = (tokens >= (complete * self.ratio)[..., None]) & (
            tokens <= positions[..., None]
        )
        keep = keep | own
        if isinstance(cache, BatchQSAKVCache):
            keep = cache.to_key_columns(keep)
        return keep[:, None]


class Attention(nn.Module):
    """Gated full attention (as Qwen3.5's) with the Qwen Sparse Attention indexer."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rotary_dims = int(self.head_dim * args.partial_rotary_factor)
        self.rope_theta = args.rope_theta
        self.mrope_section = args.mrope_section
        dims = args.hidden_size
        # The query projection carries each head's output gate after its query
        self.q_proj = nn.Linear(dims, 2 * self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dims, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dims, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dims, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)
        self.indexer = QSAIndexer(args, self.rotary_dims)

    def _rope(self, x: mx.array, offset: int | mx.array) -> mx.array:
        return mx.fast.rope(
            x,
            self.rotary_dims,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )

    def __call__(
        self,
        x: mx.array,
        mask: AttentionMask,
        cache: QSAKVCache | BatchQSAKVCache | None,
        positions: mx.array | None = None,
        position_gap: PositionGap = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        selected = self.indexer.select(x, cache, positions, position_gap)
        # One position for every row, or (in a batch) each row's own
        offset: int | mx.array = cache.offset if cache is not None else 0

        queries, gate = mx.split(
            self.q_proj(x).reshape(batch, length, self.n_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(batch, length, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(
            self.k_proj(x).reshape(batch, length, self.n_kv_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = (
            self.v_proj(x)
            .reshape(batch, length, self.n_kv_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        if positions is not None:
            # Every token's own positions, in place of the cache's
            rope = (self.rotary_dims, self.rope_theta, self.mrope_section)
            queries = rotate(queries, positions, *rope)
            keys = rotate(keys, positions, *rope)
        else:
            if position_gap is not None:
                offset = offset + position_gap
            queries = self._rope(queries, offset)
            keys = self._rope(keys, offset)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        attention_mask: mx.array | None
        if selected is not None:
            # The selection is causal by construction
            attention_mask = (
                selected if not isinstance(mask, mx.array) else mask & selected
            )
        elif isinstance(mask, str):
            attention_mask = cast(mx.array, cast(object, mask))
        else:
            attention_mask = mask
        out = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=attention_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out * mx.sigmoid(gate))


# ------------------------------------------------------------------- Gated DeltaNet


class GatedDeltaNet(Qwen3_5GatedDeltaNet):
    """mlx-lm's Qwen3.5 Gated DeltaNet with a sigmoid output gate."""

    def __init__(self, args: TextArgs):
        super().__init__(args.gated_delta_net_args())
        if args.output_gate_type != "sigmoid":
            raise ValueError(
                f"qwen4_exp: unsupported output_gate_type {args.output_gate_type!r}"
            )
        self.norm = SigmoidGatedRMSNorm(self.head_v_dim, args.rms_norm_eps)


# --------------------------------------------------------------------------------- MoE


class SparseMoeBlock(nn.Module):
    """Top-k routed experts plus a sigmoid-gated shared expert (Qwen3-Next's), with the
    router's softmax, top-k and renormalisation in float32 as the reference."""

    def __init__(self, args: TextArgs):
        super().__init__()
        dims = args.hidden_size
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.gate = nn.Linear(dims, args.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(dims, args.moe_intermediate_size, args.num_experts)
        self.shared_expert = Qwen3NextMLP(dims, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(dims, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        logits = self.gate(x)
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        k = self.top_k
        indices = mx.stop_gradient(mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k])
        scores = mx.take_along_axis(probs, indices, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        scores = scores.astype(logits.dtype)
        routed = self.switch_mlp(x, indices)
        routed = (routed * scores[..., None]).sum(axis=-2)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return routed + shared


# ----------------------------------------------------------------------------- layers


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        self.is_linear = args.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp: nn.Module = SparseMoeBlock(args)
        # ple_layer_ids are one-indexed
        self.ple: PLELayer | None = (
            PLELayer(args, args.ple_layer_ids.index(layer_idx + 1))
            if layer_idx + 1 in args.ple_layer_ids
            else None
        )
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)

    def __call__(
        self,
        h: mx.array,
        mask: AttentionMask = None,
        cache: LayerCache | None = None,
        ids: IntArray | None = None,
        positions: mx.array | None = None,
        position_gap: PositionGap = None,
    ) -> mx.array:
        if self.ple is not None:
            if ids is None:
                raise ValueError("qwen4_exp: the PLE layer needs the token ids")
            assert cache is None or isinstance(cache, ArraysCache)
            h = h + self.ple(h, ids, cache)

        x, inject = self.attn_hyper_connection.mix(h)
        assert inject is not None
        if self.is_linear:
            assert cache is None or isinstance(cache, ArraysCache)
            linear_mask = mask if isinstance(mask, mx.array) else None
            x = self.linear_attn(x, linear_mask, cache)
        else:
            assert cache is None or isinstance(cache, (QSAKVCache, BatchQSAKVCache))
            x = self.self_attn(x, mask, cache, positions, position_gap)
        h = add_to_streams(h, x, inject)

        x, inject = self.mlp_hyper_connection.mix(h)
        assert inject is not None
        return add_to_streams(h, self.mlp(x), inject)


class Qwen4ExpModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        # The final mixer stands in for a final norm
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.fa_idx: int | None = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), None
        )
        self.ssm_idx: int | None = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), None
        )
        # Set by tensor parallelism: the ranks meet after their host n-gram reads
        self.tensor_group: mx.distributed.Group | None = None

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
        positions: mx.array | None = None,
        position_gap: PositionGap = None,
    ) -> mx.array:
        """``input_embeddings`` (B, L, hidden) are read in place of the embeddings of
        ``inputs``, which the n-gram embedding still hashes. ``positions`` (B, 3, L) are the
        tokens' rotary positions, for a call that takes an image's tokens; ``position_gap``
        ([B], or one number) is added to the cache's, for every call after it."""
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        layer_caches: Sequence[LayerCache | None] = (
            cache if cache is not None else [None] * len(self.layers)
        )
        fa_mask: AttentionMask = None
        ssm_mask: AttentionMask = None
        if self.fa_idx is not None:
            fa_mask = create_attention_mask(h, layer_caches[self.fa_idx])
        if self.ssm_idx is not None:
            ssm_mask = create_ssm_mask(h, layer_caches[self.ssm_idx])
        # The n-gram hash runs on the host: it needs the token ids there
        ids: IntArray | None = None
        if any(layer.ple is not None for layer in self.layers):
            ids = np.array(inputs, dtype=np.int64).reshape(inputs.shape[0], -1)

        h = mx.tile(h, (1, 1, self.args.hc_count))
        for layer, layer_cache in zip(self.layers, layer_caches, strict=True):
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask, layer_cache, ids, positions, position_gap)
        if self.tensor_group is not None and ids is not None:
            # The n-gram rows are read on the host while the graph is built, which can
            # take one rank much longer than the other (a cold page cache). Let every rank
            # finish before any starts the graph: a rank that starts early waits in the
            # first all-reduce on the GPU, where a long wait fails the command buffer.
            mx.eval(
                mx.distributed.all_sum(
                    mx.array(1.0),
                    group=self.tensor_group,
                    stream=mx.default_stream(mx.Device(mx.cpu)),
                )
            )
        mixed, _ = self.hyper_connection_mixer.mix(h)
        return mixed


class TextModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
        positions: mx.array | None = None,
        position_gap: PositionGap = None,
    ) -> mx.array:
        out = self.model(inputs, cache, input_embeddings, positions, position_gap)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)


def _rename(key: str) -> str:
    if key.startswith("model.language_model."):
        return "language_model.model." + key.removeprefix("model.language_model.")
    if key.startswith("lm_head."):
        return "language_model." + key
    if key.startswith("language_model."):
        return key
    return "language_model.model." + key.removeprefix("model.")


_DROPPED_PREFIXES = (
    "vision_tower.",
    "model.vision_tower.",
    "model.visual.",
    "visual.",
    "mtp.",
    "model.mtp.",
)
_PER_EXPERT_KEY = re.compile(
    r"^(?P<mlp>.*\.mlp)\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)
_HASH_BUFFERS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
# The zero-centred norm gains (ZeroCenteredRMSNorm), which mlx-lm's port stores as 1 + w
_ZERO_CENTERED_GAINS = (
    "hc_norm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "q_layernorm.weight",
    "k_layernorm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
# A hyper-connection's mix-down projection: with use_combine, mlx-lm's port stores the
# block_inject_weight rows after the hc_lowrank rows of its own
_FUSED_MIX_DOWN = re.compile(
    r"^(?P<hc>.*_hyper_connection)\.input_mix_weight_down\.(?P<part>weight|scales|biases)$"
)


def _is_dropped(key: str) -> bool:
    """Vision and MTP tensors, which the text model does not load (images.py loads the
    vision tower)."""
    return key.startswith(_DROPPED_PREFIXES) or ".mtp." in key


def _gains_are_folded(keys: Iterable[str]) -> bool:
    """Whether the checkpoint stores its zero-centred norm gains as 1 + w rather than w,
    decided from its raw key names (before `_rename`).

    The rule is mlx-lm's (`fold` in mlx_lm/models/qwen4_exp/checkpoint.py): `w` under
    `model.language_model.` (official, transformers) and under `language_model.` with
    `shards.N` n-gram tables (mlx-vlm, oMLX); `1 + w` otherwise. Checked against the
    bytes of q_norm and hc_norm next to the official checkpoints':
    - `w`: Qwen/Qwen3.8-Flash-Next, Qwen/Qwen4-35B-A3B, mlx-community/Qwen4-35B-A3B-
      affine8-mtp (`model.language_model.`); mlx-community's Qwen3.8-Flash-Next-4bit and
      oQ*-mtp, Qwen4-35B-A3B-8bit and oQ*, Jundot's oQ*, unsloth's and lmstudio-community's
      Qwen4-35B-A3B-MLX-4bit (`language_model.`, `shards.N`).
    - `1 + w`: mlx-community/Qwen4-35B-A3B-{3,4,6}bit and -{3,4}bit-text (mlx-lm's port;
      `model.`, tables per head) and Qwen3.8-Flash-Next-OptiQ-2bit (`model.`, `shards.N`);
      TensorFold/Qwen3.8-Flash-Next-MLX-* (`language_model.`, `shard_N`).
    One departure from mlx-lm: `language_model.` keys with no `shard_N` table at all are
    taken as `w`, since that is how this model's own parameters are named and saved
    (tiny checkpoints, `save_model`; mlx-lm would fold them). None is published.

    The known gap: a text-only transformers `save_pretrained` checkpoint (`model.layers.`
    keys, gains as `w`) would be read as folded. None is published either."""
    keys = list(keys)
    if any(key.startswith("model.language_model.") for key in keys):
        return False
    language_model = [key for key in keys if key.startswith("language_model.")]
    if not language_model:
        return True
    return any(".ngram_embedding.shard_" in key for key in language_model)


def _has_fused_injection(weights: dict[str, mx.array], args: TextArgs) -> bool:
    """Whether the layers' mix-down projections carry the block injection rows, as
    mlx-lm's own qwen4_exp port (ml-explore/mlx-lm#2141) saves them. Independent of how
    the gains are stored: OptiQ keeps the injection separate and folds the gains."""
    fused = unfused = False
    for key, value in weights.items():
        match = _FUSED_MIX_DOWN.match(key)
        if match is None or match["part"] != "weight" or _is_dropped(key):
            continue
        rows = value.shape[0]
        if rows == args.hc_lowrank + args.hc_count:
            fused = True
        elif rows == args.hc_lowrank:
            unfused = True
    if fused and (unfused or any("block_inject_weight" in key for key in weights)):
        raise ValueError(
            "qwen4_exp: the checkpoint mixes fused and separate hyper-connection "
            "injection weights"
        )
    return fused


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = TextModel(TextArgs.from_dict(args.text_config))

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[LayerCache | None] | None = None,
        input_embeddings: mx.array | None = None,
        positions: mx.array | None = None,
        position_gap: PositionGap = None,
    ) -> mx.array:
        return self.language_model(
            inputs, cache, input_embeddings, positions, position_gap
        )

    @property
    def model(self) -> Qwen4ExpModel:
        return self.language_model.model

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.language_model.model.layers

    def make_cache(self) -> list[ArraysCache | QSAKVCache]:
        caches: list[ArraysCache | QSAKVCache] = []
        for layer in self.layers:
            if layer.ple is not None:
                caches.append(ArraysCache(size=4))
            elif layer.is_linear:
                caches.append(ArraysCache(size=2))
            else:
                caches.append(QSAKVCache())
        return caches

    def attach_ngram_table(self, model_path: Path) -> None:
        """Memory-map the n-gram tables in the checkpoint at ``model_path`` (both the
        mlx-community and the official key layouts) for this model's PLE layers. The
        tables' files are read once in the background so that row reads come from the
        page cache."""
        text_args = self.language_model.args
        index = cast(
            dict[str, object],
            json.loads((model_path / "model.safetensors.index.json").read_text()),
        )
        prefixes = {
            match["prefix"]
            for key in cast(dict[str, str], index["weight_map"])
            if (match := _SHARD_KEY.match(key)) is not None
            and not key.startswith("mtp.")
        }
        for layer in self.layers:
            if layer.ple is None:
                continue
            embedding = layer.ple.ple_embedding
            layer_id = text_args.ple_layer_ids[embedding.ple_layer_index] - 1
            # language_model.model.layers.N (mlx-vlm, oMLX), model.language_model.layers.N
            # (official) or model.layers.N (mlx-lm, or a text-only transformers checkpoint)
            suffix = f"layers.{layer_id}.ple.ple_embedding.ngram_embedding"
            matching = sorted(p for p in prefixes if p.endswith("." + suffix))
            if len(matching) != 1:
                raise ValueError(
                    f"qwen4_exp: no single n-gram table for layer {layer_id} in "
                    f"{model_path} (found {matching})"
                )
            table = NGramTable(model_path, matching[0], embedding.width)
            embedding.attach(table)
            threading.Thread(target=table.prewarm, daemon=True).start()

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Map the official (Hugging Face; fused or per-expert experts), mlx-vlm / oMLX or
        mlx-lm keys onto this model. Drops vision, MTP and the n-gram tables (read from the
        files, see attach_ngram_table) and checks the stored n-gram hash buffers. Unfolds
        norm gains stored as 1 + w (`_gains_are_folded`) and splits injection rows fused
        into the mix-down (`_has_fused_injection`)."""
        text_args = self.language_model.args
        n_layers = text_args.num_hidden_layers
        if any(key.endswith(".weight_scale_inv") for key in weights):
            # Read as they are, FP8 weights would run as integers
            raise ValueError(
                "qwen4_exp: FP8 checkpoints (block-scaled, weight_scale_inv) are not "
                "supported; use the BF16 checkpoint or an MLX quantisation"
            )
        fused_injection = _has_fused_injection(weights, text_args)
        folded_gains = _gains_are_folded(weights)
        out: dict[str, mx.array] = {}
        hash_buffers: dict[tuple[int, str], list[int]] = {}
        per_expert: dict[tuple[str, str], dict[int, mx.array]] = {}
        for key, tensor in weights.items():
            value = tensor
            if _is_dropped(key):
                continue
            name = _rename(key)
            layer_match = re.match(r"language_model\.model\.layers\.(\d+)\.", name)
            if layer_match is not None and int(layer_match[1]) >= n_layers:
                continue
            fused = _FUSED_MIX_DOWN.match(name) if fused_injection else None
            if fused is not None:
                # The hc_lowrank rows of the mix-down, then hc_count of injection
                rows = text_args.hc_lowrank
                out[name] = value[:rows]
                out[f"{fused['hc']}.block_inject_weight.{fused['part']}"] = value[rows:]
                continue
            if folded_gains and name.endswith(_ZERO_CENTERED_GAINS):
                # Stored as 1 + w. Kept in float32, where w is exact (the norm computes
                # 1 + w in float32, which gives the stored value back)
                value = value.astype(mx.float32) - 1.0
            if ".ple.ple_embedding." in name:
                buffer = name.rsplit(".", 1)[-1]
                if buffer in _HASH_BUFFERS and layer_match is not None:
                    hash_buffers[(int(layer_match[1]), buffer)] = cast(
                        list[int], value.tolist()
                    )
                continue
            if name.endswith("mlp.experts.gate_up_proj"):
                base = name.removesuffix("experts.gate_up_proj")
                gate, up = mx.split(value, 2, axis=-2)
                out[base + "switch_mlp.gate_proj.weight"] = gate
                out[base + "switch_mlp.up_proj.weight"] = up
                continue
            if name.endswith("mlp.experts.down_proj"):
                out[
                    name.removesuffix("experts.down_proj")
                    + "switch_mlp.down_proj.weight"
                ] = value
                continue
            expert = _PER_EXPERT_KEY.match(name)
            if expert is not None:
                # Per-expert tensors (what transformers' save_pretrained writes)
                per_expert.setdefault((expert["mlp"], expert["proj"]), {})[
                    int(expert["expert"])
                ] = value
                continue
            if (
                name.endswith("conv1d.weight")
                and value.ndim == 3
                and value.shape[1] == 1
            ):
                value = value.swapaxes(1, 2)
            out[name] = value
        for (mlp, proj), experts in per_expert.items():
            stacked = [experts[index] for index in sorted(experts)]
            if sorted(experts) != list(range(text_args.num_experts)):
                raise ValueError(f"qwen4_exp: {mlp} has {len(experts)} experts' {proj}")
            out[f"{mlp}.switch_mlp.{proj}.weight"] = mx.stack(stacked)
        if text_args.tie_word_embeddings:
            out.pop("language_model.lm_head.weight", None)
        for index, layer in enumerate(self.layers):
            if layer.ple is None:
                continue
            layer.ple.ple_embedding.drop_checkpoint_tensors()
            stored = [hash_buffers.get((index, name)) for name in _HASH_BUFFERS]
            if all(buffer is not None for buffer in stored):
                multipliers, vocab_sizes, offsets = cast(list[list[int]], stored)
                layer.ple.ple_embedding.hasher.check_buffers(
                    multipliers, vocab_sizes, offsets
                )
            else:
                # mlx-lm's port drops them on conversion
                logger.debug(
                    f"qwen4_exp: layer {index} has no stored n-gram hash buffers; "
                    "skipping their check"
                )
        return out

    @property
    def cast_predicate(self) -> Callable[[str], bool]:
        def predicate(path: str) -> bool:
            return not path.endswith("A_log")

        return predicate
