"""Hy4-flash's Engram (PLE) memory, the part that runs on the host: the n-gram hash, the
tables (left in the checkpoint's safetensors files and read through memory maps) and the
per-vector fp8 round trip of the looked-up rows.

Each of the four tables holds 165M rows of 96 values (about 32 GB in bf16, 127 GB for the
four), more than is worth loading for 16 rows per token per layer. See model.py for the
provenance of the arithmetic (transformers' ``HYV4FlashEngramLayer``).
"""

import json
import struct
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float32]

# transformers' draw_hash_multipliers: a per-layer NumPy generator seeded with
# seed + 10007 * (one-based) layer id
_LAYER_SEED_STRIDE = 10007
_E4M3_MAX = 448.0
# The smallest normal e4m3 magnitude, and the spacing of its subnormals
_E4M3_MIN_NORMAL = 2.0**-6
_E4M3_SUBNORMAL_STEP = 2.0**-9

_FLOAT_DTYPES: dict[str, np.dtype[np.generic]] = {
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
}


def round_to_bfloat16(x: FloatArray) -> FloatArray:
    """Float32 values rounded to the nearest bfloat16 (ties to even), as float32."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _round_to_e4m3(v: FloatArray) -> FloatArray:
    """Values (within +-448) rounded to the nearest float8 e4m3fn (ties to even), as
    float32: 3 mantissa bits, subnormals below 2**-6 spaced 2**-9 apart."""
    magnitude = np.abs(v)
    _, exponent = np.frexp(magnitude)
    # frexp gives magnitude = m * 2**exponent with m in [0.5, 1): the spacing of 3
    # mantissa bits is 2**(exponent - 4)
    step = np.where(
        magnitude >= _E4M3_MIN_NORMAL,
        np.ldexp(np.float32(1.0), exponent - 4).astype(np.float32),
        np.float32(_E4M3_SUBNORMAL_STEP),
    )
    rounded = np.minimum(np.rint(magnitude / step) * step, np.float32(_E4M3_MAX))
    return np.copysign(rounded, v).astype(np.float32)


def fp8_round_trip(rows: FloatArray, bfloat16: bool) -> FloatArray:
    """transformers' ``_fp8_round_trip``: each vector (last axis) scaled by its absolute
    maximum / 448, rounded to e4m3fn and scaled back, then ``x + (q - x)``. With
    ``bfloat16`` every step is rounded to bfloat16 as torch's bfloat16 arithmetic does
    (the model's activations are bfloat16); otherwise it is float32 throughout."""

    def rounded(x: FloatArray) -> FloatArray:
        return round_to_bfloat16(x) if bfloat16 else x.astype(np.float32)

    x = rounded(rows)
    floor = rounded(np.full((1,), 1e-12, dtype=np.float32))
    amax = np.maximum(np.abs(x).max(axis=-1, keepdims=True), floor)
    scale = rounded((amax / np.float32(_E4M3_MAX)).astype(np.float32))
    normalized = np.clip(rounded(x / scale), -_E4M3_MAX, _E4M3_MAX)
    quantized = rounded(_round_to_e4m3(normalized) * scale)
    # The straight-through estimator, as the forward pass computes it
    return rounded(x + rounded(quantized - x))


class EngramHasher:
    """Row ids of one Engram layer's table for the n-grams ending at each token, computed
    as transformers' ``hash_ngrams`` (int64 arithmetic that wraps)."""

    def __init__(
        self,
        head_vocab_sizes: Sequence[Sequence[int]],
        heads_per_ngram: int,
        ngram_size: int,
        pad_id: int,
        seed: int,
        layer_id: int,
    ):
        if len(head_vocab_sizes) != ngram_size - 1 or any(
            len(order) != heads_per_ngram for order in head_vocab_sizes
        ):
            raise ValueError(
                f"hy_v4_flash: Engram layer {layer_id} needs {ngram_size - 1} lists of "
                f"{heads_per_ngram} hash-head sizes, got {head_vocab_sizes}"
            )
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.pad_id = pad_id
        self.seed = seed
        self.layer_id = layer_id
        # Order-major, as the hash ids are produced
        sizes = [size for order in head_vocab_sizes for size in order]
        self.sizes: IntArray = np.array(sizes, dtype=np.int64)
        self.offsets: IntArray = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum(self.sizes)[:-1]]
        )
        self.rows = int(self.sizes.sum())
        self._lookup: IntArray | None = None
        self._multipliers: IntArray | None = None
        # What the lookup table was set from (EngramLayer: the loaded parameter)
        self.source: object | None = None

    @property
    def heads(self) -> int:
        return int(self.sizes.size)

    def set_lookup_table(self, lookup_table: IntArray) -> None:
        """The checkpoint's frozen normalized-vocabulary map. The hash multipliers are drawn
        for its size (its largest id + 1), as transformers' ``_init_weights`` redraws them
        once the map is loaded."""
        self._lookup = lookup_table.astype(np.int64)
        compressed_vocab_size = int(self._lookup.max()) + 1
        half_bound = max(1, int(np.iinfo(np.int64).max) // compressed_vocab_size // 2)
        generator = np.random.default_rng(
            self.seed + _LAYER_SEED_STRIDE * self.layer_id
        )
        drawn = generator.integers(0, half_bound, size=self.ngram_size, dtype=np.int64)
        self._multipliers = drawn * 2 + 1

    @property
    def multipliers(self) -> IntArray | None:
        return self._multipliers

    def __call__(self, ngrams: IntArray) -> IntArray:
        """(..., ngram_size) token ids, the token first and then the ones before it, to
        (..., heads) rows of the table (each head's offset added)."""
        lookup, multipliers = self._lookup, self._multipliers
        if lookup is None or multipliers is None:
            raise RuntimeError("hy_v4_flash: the Engram lookup table is not set")
        size = int(lookup.size)
        compressed = lookup[np.minimum(ngrams, size - 1)]
        # Ids past the map read as padding
        compressed = np.where(ngrams < size, compressed, lookup[self.pad_id])
        with np.errstate(over="ignore"):
            mixed: IntArray = compressed * multipliers
        hash_ids: list[IntArray] = []
        for order in range(2, self.ngram_size + 1):
            mix = mixed[..., 0]
            for offset in range(1, order):
                mix = np.bitwise_xor(mix, mixed[..., offset])
            start = (order - 2) * self.heads_per_ngram
            moduli = self.sizes[start : start + self.heads_per_ngram]
            # Floor modulo, as torch's % on int64: non-negative for positive moduli
            hash_ids.append(np.expand_dims(mix, -1) % moduli)
        return np.concatenate(hash_ids, axis=-1) + self.offsets


@dataclass(frozen=True)
class _MappedTensor:
    array: npt.NDArray[np.generic]
    dtype: str
    file: Path
    start: int
    length: int


def _weight_map(model_path: Path) -> dict[str, str]:
    """Tensor name to file name, from the index or (a single-file checkpoint) the headers."""
    index = model_path / "model.safetensors.index.json"
    if index.exists():
        content = cast(dict[str, object], json.loads(index.read_text()))
        return cast(dict[str, str], content["weight_map"])
    names: dict[str, str] = {}
    for file in sorted(model_path.glob("model*.safetensors")):
        for name in _header(file)[1]:
            if name != "__metadata__":
                names[name] = file.name
    return names


def _header(file: Path) -> tuple[int, dict[str, dict[str, object]]]:
    with file.open("rb") as handle:
        length = cast(int, struct.unpack("<Q", handle.read(8))[0])
        header = cast(dict[str, dict[str, object]], json.loads(handle.read(length)))
    return 8 + length, header


class EngramTable:
    """One Engram layer's table, read row by row from the checkpoint's files. Takes
    unquantised BF16/F16/F32 tables (the official checkpoint) and MLX affine-quantised ones
    (``weight`` packed in U32, with ``scales`` and ``biases``)."""

    def __init__(self, model_path: Path, prefix: str, rows: int, width: int):
        weight_map = _weight_map(model_path)
        headers: dict[str, tuple[int, dict[str, dict[str, object]]]] = {}

        def mapped(name: str) -> _MappedTensor:
            file_name = weight_map[name]
            if file_name not in headers:
                headers[file_name] = _header(model_path / file_name)
            base, header = headers[file_name]
            info = header[name]
            dtype_name = cast(str, info["dtype"])
            dtype: np.dtype[np.generic]
            if dtype_name == "U32":
                dtype = np.dtype("<u4")
            elif dtype_name in _FLOAT_DTYPES:
                dtype = _FLOAT_DTYPES[dtype_name]
            else:
                raise ValueError(f"hy_v4_flash: Engram tensor {name} is {dtype_name}")
            start, end = cast(list[int], info["data_offsets"])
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
            return _MappedTensor(
                array, dtype_name, model_path / file_name, base + start, end - start
            )

        if f"{prefix}.weight" not in weight_map:
            raise ValueError(f"hy_v4_flash: no Engram table {prefix} in {model_path}")
        self.width = width
        self.weight = mapped(f"{prefix}.weight")
        self.scales: _MappedTensor | None = None
        self.biases: _MappedTensor | None = None
        self.bits = 0
        self.group_size = 0
        if self.weight.dtype == "U32":
            if (
                f"{prefix}.scales" not in weight_map
                or f"{prefix}.biases" not in weight_map
            ):
                raise ValueError(
                    f"hy_v4_flash: the quantised Engram table {prefix} needs scales and "
                    "biases (affine quantisation)"
                )
            self.scales = mapped(f"{prefix}.scales")
            self.biases = mapped(f"{prefix}.biases")
            self.bits = int(np.size(self.weight.array, 1)) * 32 // width
            self.group_size = width // int(np.size(self.scales.array, 1))
            if self.bits not in (2, 4, 8) or width % self.group_size:
                raise ValueError(
                    f"hy_v4_flash: unsupported Engram table quantisation ({self.bits} bits)"
                )
        elif int(np.size(self.weight.array, 1)) != width:
            raise ValueError(
                f"hy_v4_flash: the Engram table {prefix} is "
                f"{np.size(self.weight.array, 1)} wide, the config gives {width}"
            )
        if int(np.size(self.weight.array, 0)) != rows:
            raise ValueError(
                f"hy_v4_flash: the Engram table {prefix} has "
                f"{np.size(self.weight.array, 0)} rows, the config's hash heads {rows}"
            )

    @staticmethod
    def _to_float32(raw: npt.NDArray[np.generic], dtype: str) -> FloatArray:
        if dtype == "BF16":
            return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return raw.astype(np.float32)

    def __call__(self, ids: IntArray) -> FloatArray:
        """Rows (n, width) of the row ids (n,), in float32."""
        unique, inverse = np.unique(ids, return_inverse=True)
        weight = np.asarray(self.weight.array[unique])
        if self.scales is None or self.biases is None:
            rows = self._to_float32(weight, self.weight.dtype)
        else:
            per_word = 32 // self.bits
            shifts = (self.bits * np.arange(per_word, dtype=np.uint32))[None, None]
            mask = np.uint32((1 << self.bits) - 1)
            packed = (weight.astype(np.uint32)[..., None] >> shifts) & mask
            values = packed.reshape(len(unique), -1, self.group_size).astype(np.float32)
            scales = self._to_float32(
                np.asarray(self.scales.array[unique]), self.scales.dtype
            )
            biases = self._to_float32(
                np.asarray(self.biases.array[unique]), self.biases.dtype
            )
            rows = (values * scales[..., None] + biases[..., None]).reshape(
                len(unique), -1
            )
        return rows[inverse.reshape(-1)]

    def prewarm(self) -> None:
        """Read the table once so that row reads hit the page cache (a cold row is a
        random disk read)."""
        chunk = 64 << 20
        for tensor in (self.weight, self.scales, self.biases):
            if tensor is None:
                continue
            with tensor.file.open("rb", buffering=0) as handle:
                handle.seek(tensor.start)
                left = tensor.length
                while left > 0:
                    data = handle.read(min(chunk, left))
                    if not data:
                        break
                    left -= len(data)

    def prewarm_in_background(self) -> None:
        threading.Thread(target=self.prewarm, daemon=True).start()
