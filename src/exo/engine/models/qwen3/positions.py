"""Qwen3.5's rotary embedding with positions of its own: what its attention layers rotate
by once a prompt has an image (exo.engine.models.qwen3.vision.rope_positions says which
positions those are).

The text model has three positions a token (a frame, a row, a column) and rotates each
frequency by one of them: of the first `3 * mrope_section[1]` frequencies every third from
the second by the row, of the first `3 * mrope_section[2]` every third from the third by
the column, and all the others by the frame. A text token's three are the same, which is
the plain rotary embedding, which the model (qwen3_5.py) uses whenever its call gives no
positions of its own.

Provenance: Qwen3_5TextRotaryEmbedding and apply_rotary_pos_emb of transformers 5.27.1,
models/qwen3_5/modeling_qwen3_5.py (Apache-2.0), which tests/test_qwen_positions.py holds
this against.
"""

from collections.abc import Sequence

import mlx.core as mx
import numpy as np


def frequency_axes(n_frequencies: int, sections: Sequence[int]) -> list[int]:
    """Which of a token's three positions each frequency turns with: 0 the frame's, 1 the
    row's, 2 the column's."""
    axes = [0] * n_frequencies
    for axis in (1, 2):
        for index in range(axis, min(sections[axis] * 3, n_frequencies), 3):
            axes[index] = axis
    return axes


def rotate(
    x: mx.array,
    positions: mx.array,
    dims: int,
    base: float,
    sections: Sequence[int],
) -> mx.array:
    """`x` (`[rows, heads, tokens, head_dim]`) with its first `dims` features rotated by
    `positions` (`[rows, 3, tokens]`); the rest are left as they are."""
    n = dims // 2
    inv_freq = 1.0 / (base ** (np.arange(0, dims, 2, dtype=np.float32) / dims))
    axes = mx.array(frequency_axes(n, sections))
    # [rows, tokens, n]: each frequency's own axis of each token's position
    chosen = positions[:, axes, :].transpose(0, 2, 1).astype(mx.float32)
    angles = (chosen * mx.array(inv_freq))[:, None]
    cos, sin = mx.cos(angles), mx.sin(angles)
    wide = x.astype(mx.float32)
    x1, x2, rest = wide[..., :n], wide[..., n:dims], x[..., dims:]
    turned = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return mx.concatenate([turned.astype(x.dtype), rest], axis=-1)
