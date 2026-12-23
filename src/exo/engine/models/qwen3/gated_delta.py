"""Qwen3.5's Gated DeltaNet layer with a pass that can be cut short afterwards.

Provenance:
- GatedDeltaNet.__call__ is mlx-lm's, `mlx_lm/models/qwen3_5.py` at 6b572ab1, MIT licence,
  Copyright (c) 2023-2026 Apple Inc. Copied 2026-12-23. The class is this folder's copy of
  the same file (qwen3_5.py), which is what the loaded model's layers are.

Why. The layer keeps no key or value for a token: it keeps one state, which every token
decays and writes into, and the last few inputs of its convolution. A cache of it cannot be
trimmed, so when a drafter's tokens went through the model and some were refused
(exo.engine.generator.decode_batch), the state has taken tokens that are not the
sequence's. What the recurrence was fed for each token of the pass is still right for the
tokens that stood, though: it depends on nothing after them. So the pass leaves what it fed
the recurrence beside the cache (`last_pass`), and the state after the first n of its tokens
is the state before the pass taken through those n again: the recurrence alone, not the
model.

Local changes against mlx-lm's method: `last_pass` is set on the cache, and nothing else.
"""

import copy
from dataclasses import dataclass
from typing import Any, cast, final

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import sum_gradients
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from exo.engine.models.qwen3.qwen3_5 import GatedDeltaNet


@final
@dataclass(frozen=True)
class GatedDeltaPass:
    """What a Gated DeltaNet's last pass fed its recurrence, and where its cache was before
    it."""

    q: mx.array
    k: mx.array
    v: mx.array
    a: mx.array
    b: mx.array
    a_log: mx.array
    dt_bias: mx.array
    mask: mx.array | None
    # The recurrent state before the pass; None for an empty cache
    state: mx.array | None
    # The convolution's state before the pass, then the pass's inputs to it
    conv_input: mx.array
    left_padding: mx.array | None
    lengths: mx.array | None

    def keep_first(self, cache: ArraysCache, count: int) -> None:
        """Leave the cache as a pass over the first `count` of the pass's tokens would."""
        _, state = gated_delta_update(
            self.q[:, :count],
            self.k[:, :count],
            self.v[:, :count],
            self.a[:, :count],
            self.b[:, :count],
            self.a_log,
            self.dt_bias,
            self.state,
            None if self.mask is None else self.mask[:, :count],
        )
        kept = self.conv_input.shape[1] - self.q.shape[1]
        cache[0] = mx.contiguous(self.conv_input[:, count : count + kept])
        cache[1] = state
        cache.left_padding = (
            None if self.left_padding is None else self.left_padding - count
        )
        cache.lengths = None if self.lengths is None else self.lengths - count


class RewindableGatedDeltaNet(GatedDeltaNet):
    """Qwen3.5's GatedDeltaNet, leaving a GatedDeltaPass on its cache at every pass"""

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        B, S, _ = inputs.shape

        if self.sharding_group is not None:
            inputs = sum_gradients(self.sharding_group)(inputs)

        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim),
                dtype=inputs.dtype,
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        # Copies: `advance` changes the cache's own arrays in place
        left_padding = None if cache is None else copy.copy(cache.left_padding)
        lengths = None if cache is None else copy.copy(cache.lengths)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                strict=True,
            )
        ]

        state = before = cache[1] if cache else None
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)

        out, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            mask,
            use_kernel=not self.training,
        )

        if cache is not None:
            cache[1] = state
            cache.advance(S)
            cache.last_pass = GatedDeltaPass(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                a_log=self.A_log,
                dt_bias=self.dt_bias,
                mask=mask,
                state=before,
                conv_input=conv_input,
                left_padding=left_padding,
                lengths=lengths,
            )

        out = self.norm(out, z)
        out = self.out_proj(out.reshape(B, S, -1))

        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)

        return out


def make_rewindable(model: nn.Module) -> None:
    """Give every Gated DeltaNet of the loaded model a pass that can be cut short: its
    class becomes RewindableGatedDeltaNet, which is the same layer."""
    for _, module in cast(Any, model).named_modules():
        if type(module) is GatedDeltaNet:
            module.__class__ = RewindableGatedDeltaNet
