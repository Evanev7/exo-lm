"""DFlash, DFlash 2 and DSpark drafters: a few transformer layers that draft a block of tokens
in one pass, from the hidden states of some of the model's layers.

Provenance:
- The model follows z-lab/dflash, dflash/model_mlx.py
  (https://github.com/z-lab/dflash/blob/1a3834c/dflash/model_mlx.py), MIT licence,
  Copyright (c) 2026 Z Lab: DFlashAttention, DFlashDecoderLayer, GroupedDynamicCausalConv,
  DFlash2DecoderLayer, CandidateSelector and the draft models' forward. Read 2026-12-22.

How it drafts. The model's hidden states at `target_layer_ids`, side by side, are projected
to the drafter's width (`fc`, `hidden_norm`): one context vector for each token the model has
taken. Every drafter layer turns the context vectors into keys and values of its own, which
it keeps. A block is the sequence's next token followed by mask tokens, embedded with the
model's embedding; its positions attend to the context and to each other (not causally,
unless the checkpoint says so), and the model's own head reads the masks' outputs as the
logits of the tokens after the next one. DFlash takes each position's likeliest token.
DFlash 2 adds a two-tap convolution along the block around each layer's attention and MLP,
and a selector that takes each position's token among its likeliest few by how well it
follows the token chosen before it. DSpark is DFlash with a Markov head, which biases each
position's logits by the token chosen before it, a first position that drafts too, and a
confidence head; its heads follow vLLM's speculators library,
src/speculators/models/dspark (https://github.com/vllm-project/speculators at af27a74,
Apache-2.0) and DeepSeek's DeepSpec, deepspec/eval/dspark/draft_ops.py
(https://github.com/deepseek-ai/DeepSpec at 005e03b, MIT). Read 2026-12-23.

Local changes against z-lab's file:
- It drafts for several sequences in one pass. The context a layer keeps of them is a batch's
  cache (exo.engine.caches.batch), which keeps of the model's last pass what each row does,
  and is read in the order of the tokens. z-lab's is mlx-lm's RotatingKVCache, a ring once it
  is full, and masks by index in the ring, which is then no longer by age.
- A checkpoint's sliding window is read from either config schema: Inco AI's
  (`layer_types`, `sliding_window`) or mlx-community's (`dflash_config.use_swa`,
  `swa_window_size`).
- Greedy drafting only: the model's sampler decides what stands (exo.engine.drafters), so a
  draft's own probabilities are not needed.
- The embedding and the head are the model's, passed in; they are not the drafter's
  parameters. Where they and the hidden states are in the model is the model's to say
  (exo.engine.models.taps): z-lab's looks for them by attribute name.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
from mlx import nn
from mlx_lm.models.qwen3 import MLP
from mlx_lm.models.rope_utils import initialize_rope

from exo.engine.caches.batch import BatchKV, BatchList, BatchWindow
from exo.engine.drafters.architecture import DrafterArchitecture
from exo.engine.drafters.drafter import Drafter, DraftPrompt
from exo.engine.models.taps import EMBEDDING, EMBEDDING_SCALE, HEAD, LAYERS

Embed = Callable[[mx.array], mx.array]
# A drafter layer's cache: a key and a value for each token the target model has taken, of all
# of them or, for a layer with a window, the last
LayerCache = BatchKV | BatchWindow


@dataclass(frozen=True)
class DFlashArgs:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    rope_scaling: Mapping[str, Any] | None
    # A block's length: the sequence's next token and block_size - 1 drafts
    block_size: int
    # The model's layers whose outputs it reads
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    # For each layer, how far back a position sees (itself included); None for all the way
    windows: tuple[int | None, ...]
    # Whether a block's position sees only the block's positions before it
    causal: tuple[bool, ...]
    final_logit_softcapping: float | None
    input_embedding_scale: float
    output_multiplier: float
    # DFlash 2 (0 for DFlash)
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    # DSpark (False and 0 for the others): whether the block's first position drafts too
    # (the token after the block's first, where the others draft from the masks alone);
    # the rank of the Markov head, which biases each draft by the token before it; and
    # the width of what the confidence head reads (0 for none)
    drafts_from_first: bool = False
    markov_rank: int = 0
    confidence_width: int = 0

    @property
    def is_dflash2(self) -> bool:
        return self.selector_rank > 0

    @property
    def draft_tokens(self) -> int:
        """The most tokens one pass drafts"""
        return self.block_size if self.drafts_from_first else self.block_size - 1

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "DFlashArgs":
        if "transformer_layer_config" in config:
            return cls._from_speculators_config(config)
        dflash: Mapping[str, Any] = config.get("dflash_config") or {}
        layers = int(config["num_hidden_layers"])
        rope: Mapping[str, Any] | None = config.get("rope_parameters") or config.get(
            "rope_scaling"
        )
        # Inco AI's schema names each layer's attention; mlx-community's has one switch
        layer_types = config.get("layer_types")
        if layer_types is not None:
            if len(layer_types) != layers or not set(layer_types) <= {
                "full_attention",
                "sliding_attention",
            }:
                raise ValueError(f"A DFlash drafter of layer_types {layer_types}")
            sliding = [kind == "sliding_attention" for kind in layer_types]
            window = config.get("sliding_window")
        else:
            sliding = [bool(dflash.get("use_swa", False))] * layers
            window = dflash.get("swa_window_size")
        if any(sliding) and window is None:
            raise ValueError("A DFlash drafter with sliding attention and no window")
        is_causal = config.get("is_causal")
        return cls(
            hidden_size=int(config["hidden_size"]),
            num_hidden_layers=layers,
            num_attention_heads=int(config["num_attention_heads"]),
            num_key_value_heads=int(config["num_key_value_heads"]),
            head_dim=int(config["head_dim"]),
            intermediate_size=int(config["intermediate_size"]),
            vocab_size=int(config["vocab_size"]),
            rms_norm_eps=float(config["rms_norm_eps"]),
            rope_theta=float(
                config.get("rope_theta", (rope or {}).get("rope_theta", 10000.0))
            ),
            max_position_embeddings=int(config["max_position_embeddings"]),
            rope_scaling=rope,
            block_size=int(dflash.get("block_size", config.get("block_size", 16))),
            target_layer_ids=tuple(int(i) for i in dflash["target_layer_ids"]),
            mask_token_id=int(dflash["mask_token_id"]),
            windows=tuple(
                int(cast(int, window)) if slides else None for slides in sliding
            ),
            causal=tuple(
                slides if is_causal is None else bool(is_causal) for slides in sliding
            ),
            final_logit_softcapping=dflash.get(
                "final_logit_softcapping", config.get("final_logit_softcapping")
            ),
            input_embedding_scale=float(dflash.get("input_embedding_scale", 1.0)),
            output_multiplier=float(dflash.get("output_multiplier", 1.0)),
            conv_kernel_size=int(dflash.get("conv_kernel_size", 0)),
            conv_group_size=int(dflash.get("conv_group_size", 0)),
            selector_rank=int(dflash.get("selector_rank", 0)),
            selector_top_k=int(dflash.get("selector_top_k", 0)),
        )

    @classmethod
    def _from_speculators_config(cls, config: Mapping[str, Any]) -> "DFlashArgs":
        """A checkpoint of vLLM's speculators library (DFlash, DSpark): the layers'
        config is nested, and the model's layers are counted from one (0 is the embedding's
        output, which no tap gives)."""
        layers: Mapping[str, Any] = config["transformer_layer_config"]
        count = int(layers["num_hidden_layers"])
        kinds = layers.get("layer_types") or ["full_attention"] * count
        if len(kinds) != count or not set(kinds) <= {
            "full_attention",
            "sliding_attention",
        }:
            raise ValueError(f"A drafter of layer_types {kinds}")
        sliding = [kind == "sliding_attention" for kind in kinds]
        window = layers.get("sliding_window")
        if any(sliding) and window is None:
            raise ValueError("A drafter with sliding attention and no window")
        ids = [int(i) for i in config["aux_hidden_state_layer_ids"]]
        if min(ids) < 1:
            raise ValueError(
                "The drafter reads the model's embedding output (layer id 0), which exo "
                "has no tap for"
            )
        vocab_size = int(layers["vocab_size"])
        if int(config.get("draft_vocab_size", vocab_size)) != vocab_size:
            raise ValueError("A drafter with a vocabulary of its own is not supported")
        target_hidden = config.get("target_hidden_size")
        if target_hidden is not None and int(target_hidden) != int(
            layers["hidden_size"]
        ):
            raise ValueError("A drafter narrower than its model is not supported")
        markov_rank = int(config.get("markov_rank", 0))
        if markov_rank and config.get("markov_head_type", "vanilla") != "vanilla":
            raise ValueError(
                f"A DSpark drafter with a {config['markov_head_type']} Markov head is "
                "not supported"
            )
        is_causal = layers.get("is_causal")
        # Which layers' block positions see only those before them
        slides_causal = not bool(config.get("sliding_window_non_causal", False))
        full_causal = bool(config.get("full_attention_causal", False))
        rope: Mapping[str, Any] | None = layers.get("rope_parameters") or layers.get(
            "rope_scaling"
        )
        confidence = bool(config.get("enable_confidence_head", False)) and markov_rank
        return cls(
            hidden_size=int(layers["hidden_size"]),
            num_hidden_layers=count,
            num_attention_heads=int(layers["num_attention_heads"]),
            num_key_value_heads=int(layers["num_key_value_heads"]),
            head_dim=int(layers["head_dim"]),
            intermediate_size=int(layers["intermediate_size"]),
            vocab_size=vocab_size,
            rms_norm_eps=float(layers["rms_norm_eps"]),
            rope_theta=float(
                layers.get("rope_theta", (rope or {}).get("rope_theta", 10000.0))
            ),
            max_position_embeddings=int(layers["max_position_embeddings"]),
            rope_scaling=rope,
            block_size=int(config["block_size"]),
            target_layer_ids=tuple(i - 1 for i in ids),
            mask_token_id=int(config["mask_token_id"]),
            windows=tuple(int(cast(int, window)) if s else None for s in sliding),
            causal=tuple(
                (slides_causal if s else full_causal)
                if is_causal is None
                else bool(is_causal)
                for s in sliding
            ),
            final_logit_softcapping=None,
            input_embedding_scale=1.0,
            output_multiplier=1.0,
            conv_kernel_size=0,
            conv_group_size=0,
            selector_rank=0,
            selector_top_k=0,
            drafts_from_first=bool(config.get("sample_from_anchor", False)),
            markov_rank=markov_rank,
            confidence_width=(
                int(layers["hidden_size"])
                + (markov_rank if config.get("confidence_head_with_markov") else 0)
                if confidence
                else 0
            ),
        )


class DFlashAttention(nn.Module):
    def __init__(self, args: DFlashArgs, layer: int):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.scale = args.head_dim**-0.5
        self.window = args.windows[layer]
        self.causal = args.causal[layer]
        self.q_proj = nn.Linear(dim, self.n_heads * args.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * args.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * args.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * args.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)

    def _heads(self, x: mx.array, heads: int) -> mx.array:
        return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(0, 2, 1, 3)

    def prefill(
        self, target_hidden: mx.array, start: int, rope: nn.Module
    ) -> LayerCache:
        """A cache of one row, of a sequence that joins: of the target's hidden states of its
        tokens ([1, tokens, hidden]) from position `start` on."""
        cache: LayerCache = BatchKV([0])
        if self.window is not None:
            cache = BatchWindow(self.window, [0])
            start += max(target_hidden.shape[1] - self.window, 0)
            target_hidden = target_hidden[:, -self.window :]
        if target_hidden.shape[1] > 0:
            self.update_cache(target_hidden, mx.array([start]), rope, cache)
        return cache

    def update_cache(
        self,
        target_hidden: mx.array,
        positions: mx.array,
        rope: nn.Module,
        cache: LayerCache,
    ) -> None:
        """The cache takes the target's hidden states of its last pass ([rows, tokens,
        hidden]), each row's from its position on."""
        rotate = cast(Callable[..., mx.array], rope)
        keys = self.k_norm(self._heads(self.k_proj(target_hidden), self.n_kv_heads))
        cache.update_and_fetch(
            rotate(keys, offset=positions),
            self._heads(self.v_proj(target_hidden), self.n_kv_heads),
        )

    def __call__(
        self, x: mx.array, positions: mx.array, rope: nn.Module, cache: LayerCache
    ) -> mx.array:
        """`x` ([rows, block, hidden]) are the blocks, each row's from its position on, which
        follows the last token of its cache. The cache is read, and does not take them."""
        batch, length, _ = x.shape
        rotate = cast(Callable[..., mx.array], rope)
        queries = rotate(
            self.q_norm(self._heads(self.q_proj(x), self.n_heads)), offset=positions
        )
        keys = rotate(
            self.k_norm(self._heads(self.k_proj(x), self.n_kv_heads)), offset=positions
        )
        values = self._heads(self.v_proj(x), self.n_kv_heads)
        cached = cache.in_order()
        if cached is not None:
            keys = mx.concatenate([cached[0], keys], axis=2)
            values = mx.concatenate([cached[1], values], axis=2)
        output = mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=self.scale,
            mask=self._mask(batch, length, keys.shape[2] - length, cache),
        )
        return self.o_proj(output.transpose(0, 2, 1, 3).reshape(batch, length, -1))

    def _mask(
        self, batch: int, length: int, cached: int, cache: LayerCache
    ) -> mx.array | None:
        """Which of the cache's `cached` columns, then of its block's, each position of a
        block attends to; None for all of them."""
        if self.window is None and not self.causal and batch == 1:
            # A row alone has no padding
            return None
        column = mx.arange(cached)
        visible = (column >= cache.left_padding[:, None])[:, None, None]
        if self.window is not None:
            # The cache ends just before the block: how far back a column is from a
            # position is the difference of the two, whatever the row
            back = cached + mx.arange(length)[:, None] - column
            visible = visible & (back < self.window)
        block = mx.ones((length, length), dtype=mx.bool_)
        if self.causal:
            block = mx.tril(block, 0)
        return mx.concatenate(
            [
                mx.broadcast_to(visible, (batch, 1, length, cached)),
                mx.broadcast_to(block, (batch, 1, length, length)),
            ],
            axis=-1,
        )


def _grouped_dynamic_convolve(
    hidden: mx.array, dynamic: mx.array, base: mx.array, group_size: int
) -> mx.array:
    """Each position's hidden state as a sum over itself and the positions before it (one
    for each of the kernel's taps), each scaled by the kernel's own weight for the channel
    plus a weight the position computed for the channel's group."""
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
    output = mx.zeros_like(blocks)
    for tap in range(base.shape[0]):
        values = (
            blocks
            if tap == 0
            else mx.concatenate(
                [mx.zeros_like(blocks[:, :tap]), blocks[:, :-tap]], axis=1
            )
        )
        kernel = base[tap].reshape(1, 1, groups, group_size).astype(hidden.dtype)
        output = output + kernel * values + dynamic[:, :, tap] * values
    return output.reshape(batch, length, hidden_size)


class GroupedDynamicCausalConv(nn.Module):
    """Two convolutions along the block that share one projection of the hidden state for
    their dynamic weights: one before a sublayer (`prepare`), one after it (`finish`)."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * (hidden_size // group_size), bias=False
        )

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        return (
            _grouped_dynamic_convolve(
                hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size
            ),
            dynamic[..., 1, :, :],
        )

    def finish(self, hidden: mx.array, dynamic: mx.array) -> mx.array:
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size
        )


class DFlashDecoderLayer(nn.Module):
    def __init__(self, args: DFlashArgs, layer: int):
        super().__init__()
        self.self_attn = DFlashAttention(args, layer)
        self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.has_conv = args.conv_kernel_size > 0
        if self.has_conv:
            self.attention_conv = GroupedDynamicCausalConv(
                args.hidden_size, args.conv_kernel_size, args.conv_group_size
            )
            self.mlp_conv = GroupedDynamicCausalConv(
                args.hidden_size, args.conv_kernel_size, args.conv_group_size
            )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        rope: nn.Module,
        cache: LayerCache,
    ) -> mx.array:
        if not self.has_conv:
            h = x + self.self_attn(self.input_layernorm(x), positions, rope, cache)
            return h + self.mlp(self.post_attention_layernorm(h))
        h, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        h = x + self.attention_conv.finish(
            self.self_attn(h, positions, rope, cache), kernel
        )
        m, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(h))
        return h + self.mlp_conv.finish(self.mlp(m), kernel)


class CandidateSelector(nn.Module):
    """DFlash 2's choice among each position's likeliest tokens: a candidate's score is its
    logit plus how well it follows the token chosen at the position before (the block's
    first token, for the first), by a low-rank product of the two tokens' codes and the
    position's hidden state."""

    def __init__(self, args: DFlashArgs):
        super().__init__()
        self.top_k = args.selector_top_k
        self.predecessor_codebook = nn.Embedding(args.vocab_size, args.selector_rank)
        self.successor_codebook = nn.Embedding(args.vocab_size, args.selector_rank)
        self.hidden_projection = nn.Linear(
            args.hidden_size, args.selector_rank, bias=False
        )

    def __call__(self, hidden: mx.array, logits: mx.array, first: mx.array) -> mx.array:
        """The tokens chosen for the positions of `hidden` and `logits` ([rows,
        positions, ...]), which follow each row's token of `first` ([rows])."""
        top_k = min(self.top_k, logits.shape[-1])
        candidates = mx.argpartition(logits, -top_k, axis=-1)[..., -top_k:]
        unary = mx.take_along_axis(logits, candidates, axis=-1)
        projected = self.hidden_projection(hidden)
        previous = first
        path: list[mx.array] = []
        for position in range(hidden.shape[1]):
            edges = mx.sum(
                self.predecessor_codebook(previous)[:, None]
                * projected[:, position, None]
                * self.successor_codebook(candidates[:, position]),
                axis=-1,
            )
            chosen = mx.argmax(unary[:, position] + edges, axis=-1)
            previous = mx.take_along_axis(
                candidates[:, position], chosen[:, None], axis=-1
            )[:, 0]
            path.append(previous)
        return mx.stack(path, axis=1)


class MarkovHead(nn.Module):
    """DSpark's bias on a position's logits by the token before it: a low-rank table from
    the token before to every token (`markov_w2(markov_w1[before])`)."""

    def __init__(self, args: DFlashArgs):
        super().__init__()
        self.markov_w1 = nn.Embedding(args.vocab_size, args.markov_rank)
        self.markov_w2 = nn.Linear(args.markov_rank, args.vocab_size, bias=False)

    def __call__(self, logits: mx.array, first: mx.array) -> mx.array:
        """The tokens for the positions of `logits` ([rows, positions, vocabulary]), each the
        likeliest once its logits are biased by the token before it, the first by the
        row's token of `first` ([rows])."""
        previous = first
        drafts: list[mx.array] = []
        for position in range(logits.shape[1]):
            bias = self.markov_w2(self.markov_w1(previous))
            previous = mx.argmax(logits[:, position] + bias, axis=-1)
            drafts.append(previous)
        return mx.stack(drafts, axis=1)


class ConfidenceHead(nn.Module):
    """DSpark's guess at whether the model will take each draft. exo drafts a whole block
    whatever it says; it is here for the checkpoint's weights."""

    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, 1)


class DFlashDraftModel(nn.Module):
    """The drafter's own parameters. The embedding and the head are the model's."""

    def __init__(self, args: DFlashArgs):
        super().__init__()
        self.args = args
        self.fc = nn.Linear(
            len(args.target_layer_ids) * args.hidden_size, args.hidden_size, bias=False
        )
        self.hidden_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [
            DFlashDecoderLayer(args, layer) for layer in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.rope = initialize_rope(
            dims=args.head_dim,
            base=args.rope_theta,
            traditional=False,
            scaling_config=dict(args.rope_scaling) if args.rope_scaling else None,
            max_position_embeddings=args.max_position_embeddings,
        )
        if args.is_dflash2:
            self.candidate_selector = CandidateSelector(args)
        if args.markov_rank:
            self.markov_head = MarkovHead(args)
        if args.confidence_width:
            self.confidence_head = ConfidenceHead(args.confidence_width)

    def prefill(self, features: mx.array, start: int) -> BatchList:
        """The layers' caches of one row, of a sequence that joins: of the target's hidden
        states of its tokens from position `start` on ([1, tokens, target layers *
        hidden])."""
        target_hidden = self.hidden_norm(self.fc(features))
        return BatchList(
            *(
                layer.self_attn.prefill(target_hidden, start, self.rope)
                for layer in self.layers
            )
        )

    def update_cache(
        self, features: mx.array, positions: mx.array, cache: BatchList
    ) -> None:
        """The layers' caches take the target's hidden states of its last pass ([rows, tokens,
        target layers * hidden]), each row's tokens from its position on."""
        target_hidden = self.hidden_norm(self.fc(features))
        for layer, layer_cache in zip(self.layers, cache.caches, strict=True):
            layer.self_attn.update_cache(
                target_hidden, positions, self.rope, layer_cache
            )

    def __call__(
        self,
        block: mx.array,
        positions: mx.array,
        cache: BatchList,
        embed: Embed,
        head: Embed,
    ) -> mx.array:
        """The drafts: for the positions after the blocks' first ([rows, block - 1]), or,
        for a drafter whose first position drafts too, one for each position ([rows,
        block]).

        A row of `block` ([rows, block]) is a token, at the row's position, and the mask
        tokens after it. The cache has the tokens before it."""
        h = embed(block) * self.args.input_embedding_scale
        for layer, layer_cache in zip(self.layers, cache.caches, strict=True):
            h = layer(h, positions, self.rope, layer_cache)
        hidden = self.norm(h if self.args.drafts_from_first else h[:, 1:])
        logits = head(hidden) * self.args.output_multiplier
        cap = self.args.final_logit_softcapping
        if cap is not None and cap > 0:
            logits = mx.tanh(logits / cap) * cap
        if self.args.is_dflash2:
            return self.candidate_selector(hidden, logits, block[:, 0])
        if self.args.markov_rank:
            return self.markov_head(logits, block[:, 0])
        return mx.argmax(logits, axis=-1)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        # The checkpoints store the selector's codebooks as bare tensors
        for name in ("predecessor_codebook", "successor_codebook"):
            key = f"candidate_selector.{name}"
            if key in weights:
                weights[f"{key}.weight"] = weights.pop(key)
        return weights


def load_dflash_model(path: Path, config: Mapping[str, Any]) -> DFlashDraftModel:
    """The drafter of the checkpoint folder: its config.json's model with the folder's
    weights, every one of them and no others. Weights stored quantized by MLX (with
    `.scales` beside them) stay quantized."""
    model = DFlashDraftModel(DFlashArgs.from_config(config))
    weights: dict[str, mx.array] = {}
    for file in sorted(path.glob("*.safetensors")):
        weights.update(cast(dict[str, mx.array], mx.load(str(file))))
    weights = model.sanitize(weights)
    quantization = cast(Mapping[str, Any] | None, config.get("quantization"))
    if quantization is not None:

        def stored_quantized(name: str, module: nn.Module) -> bool:
            return hasattr(module, "to_quantized") and f"{name}.scales" in weights

        nn.quantize(
            model,
            group_size=int(quantization["group_size"]),
            bits=int(quantization["bits"]),
            mode=str(quantization.get("mode", "affine")),
            class_predicate=stored_quantized,
        )
    model.eval()
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model


class DFlashBatch:
    """The drafting of a decode batch's rows (exo.engine.drafters.drafter.DraftBatch)."""

    def __init__(self, model: DFlashDraftModel, embed: Embed, head: Embed):
        self._model = model
        self._embed = embed
        self._head = head
        # The drafter's layers' caches, of the target's tokens; None while there are no rows
        self._cache: BatchList | None = None
        # The position of each row's next token
        self._positions: list[int] = []

    def add(self, prompt: DraftPrompt) -> None:
        args = self._model.args
        width = len(args.target_layer_ids) * args.hidden_size
        # The hidden states of the layers side by side, as `fc` takes them
        features = (
            mx.zeros((1, 0, width))
            if prompt.hidden is None
            else prompt.hidden.reshape(1, len(prompt.tokens), width)
        )
        joining = self._model.prefill(features, prompt.start)
        if self._cache is None:
            self._cache = joining
        else:
            self._cache.extend(joining)
        self._positions.append(prompt.start + len(prompt.tokens))

    def filter(self, rows: list[int]) -> None:
        self._positions = [self._positions[row] for row in rows]
        if not rows:
            self._cache = None
        if self._cache is not None:
            self._cache.filter(rows)

    def observe(
        self, tokens: list[list[int]], hidden: mx.array | None, counts: list[int]
    ) -> None:
        assert hidden is not None, "it reads the target's layers"
        assert self._cache is not None, "a pass of no rows"
        features = hidden.reshape(*hidden.shape[:2], -1)
        self._model.update_cache(features, mx.array(self._positions), self._cache)
        # keep reads them where the counts differ: evaluated once, for all the layers
        mx.eval(*(layer_cache.offset for layer_cache in self._cache.caches))
        self._cache.keep(counts)
        self._positions = [
            position + count
            for position, count in zip(self._positions, counts, strict=True)
        ]

    def draft(self, next_tokens: list[int], count: int) -> list[list[int]]:
        assert self._cache is not None, "drafts for no rows"
        args = self._model.args
        count = min(count, args.draft_tokens)
        masks = count - 1 if args.drafts_from_first else count
        block = mx.array(
            [[token] + [args.mask_token_id] * masks for token in next_tokens]
        )
        drafts = self._model(
            block, mx.array(self._positions), self._cache, self._embed, self._head
        )
        # The caches too, or each step's would hold on to the graph of the one before
        lazy = [
            array
            for layer_cache in self._cache.caches
            for array in (
                layer_cache.keys,
                layer_cache.values,
                layer_cache.offset,
                layer_cache.left_padding,
            )
            if array is not None
        ]
        mx.eval(drafts, *lazy)
        return cast(list[list[int]], drafts.tolist())


def dflash_drafter(model: DFlashDraftModel, parts: Mapping[str, Any]) -> Drafter:
    """The DFlash or DFlash 2 model as a drafter for the model these are the parts of: it
    shares the model's embedding and head, and reads its hidden states after the layers it
    was trained on."""
    args = model.args
    embedding = cast(Embed, parts[EMBEDDING])
    # Not a weight's shape: a quantized embedding's weight is packed
    hidden_size = int(embedding(mx.array([0])).shape[-1])
    if hidden_size != args.hidden_size:
        raise ValueError(
            f"The drafter's hidden size is {args.hidden_size} and the model's "
            f"{hidden_size}: it was made for another model"
        )
    scale = cast(float | None, parts.get(EMBEDDING_SCALE))
    embed: Embed = embedding if scale is None else lambda ids: embedding(ids) * scale
    head = cast(Embed, parts[HEAD])
    draft_tokens, layers, history = _reads_of(args)

    return Drafter(
        draft_tokens=draft_tokens,
        layers=layers,
        history=history,
        batch=lambda: DFlashBatch(model, embed, head),
    )


def _reads_of(args: DFlashArgs) -> tuple[int, tuple[int, ...], int | None]:
    # A drafter whose layers all slide reads the last tokens alone
    history = (
        None
        if any(window is None for window in args.windows)
        else max(cast(int, window) for window in args.windows) - 1
    )
    return args.draft_tokens, args.target_layer_ids, history


def _reads(config: Mapping[str, Any]) -> tuple[int, tuple[int, ...], int | None]:
    return _reads_of(DFlashArgs.from_config(config))


def _is_dflash2(config: Mapping[str, Any]) -> bool:
    return "DFlash2DraftModel" in (config.get("architectures") or [])


def _load(path: Path, config: Mapping[str, Any], parts: Mapping[str, Any]) -> Drafter:
    return dflash_drafter(load_dflash_model(path, config), parts)


def _build(config: Mapping[str, Any]) -> DFlashDraftModel:
    return DFlashDraftModel(DFlashArgs.from_config(config))


def _tiny(hidden_size: int, layers: int, vocab_size: int) -> dict[str, Any]:
    return {
        "hidden_size": hidden_size,
        "intermediate_size": 2 * hidden_size,
        "num_hidden_layers": 2,
        "vocab_size": vocab_size,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "is_causal": False,
        "dflash_config": {
            "block_size": 5,
            # A token of the model's vocabulary: the tiny tokenizer has no mask token
            "mask_token_id": vocab_size - 1,
            "target_layer_ids": sorted({0, layers // 2, layers - 1}),
        },
    }


def _tiny_dflash(hidden_size: int, layers: int, vocab_size: int) -> dict[str, Any]:
    """Every layer sees all of the sequence, as Z Lab's DFlash drafters do"""
    return {
        "architectures": ["DFlashDraftModel"],
        **_tiny(hidden_size, layers, vocab_size),
    }


def _tiny_dflash2(hidden_size: int, layers: int, vocab_size: int) -> dict[str, Any]:
    """Inco AI's schema: sliding layers, whose window (16) the tests' prompts are longer
    than, the convolutions and the selector"""
    config = _tiny(hidden_size, layers, vocab_size)
    config["dflash_config"] |= {
        "conv_kernel_size": 2,
        "conv_group_size": 4,
        "selector_rank": 8,
        "selector_top_k": 4,
    }
    return {
        "architectures": ["DFlash2DraftModel"],
        **config,
        "layer_types": ["sliding_attention"] * 2,
        "sliding_window": 16,
    }


def _is_speculators(config: Mapping[str, Any], kind: str) -> bool:
    """Whether the config.json is of vLLM's speculators library, of this kind"""
    return (
        "transformer_layer_config" in config
        and config.get("speculators_model_type") == kind
    )


def _tiny_dspark(hidden_size: int, layers: int, vocab_size: int) -> dict[str, Any]:
    """The speculators library's schema, as Kimi K3.1 Pro's DSpark has it: sliding layers
    that are causal in the block, a first position that drafts, the two heads, and the
    model's layers counted from one"""
    return {
        "architectures": ["DSparkDraftModel"],
        "speculators_model_type": "dspark",
        "aux_hidden_state_layer_ids": sorted({1, layers // 2 + 1, layers}),
        "block_size": 5,
        "mask_token_id": vocab_size - 1,
        "draft_vocab_size": vocab_size,
        "sample_from_anchor": True,
        "sliding_window_non_causal": False,
        "full_attention_causal": True,
        "markov_rank": 8,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "target_hidden_size": None,
        "transformer_layer_config": {
            "hidden_size": hidden_size,
            "intermediate_size": 2 * hidden_size,
            "num_hidden_layers": 2,
            "vocab_size": vocab_size,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 4096,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "layer_types": ["sliding_attention"] * 2,
            "sliding_window": 16,
        },
    }


DFLASH = DrafterArchitecture(
    name="dflash",
    applies_to=lambda config: (
        ("dflash_config" in config and not _is_dflash2(config))
        or _is_speculators(config, "dflash")
    ),
    needs=(EMBEDDING, HEAD, LAYERS),
    reads=_reads,
    load=_load,
    build=_build,
    tiny_config=_tiny_dflash,
)
DFLASH2 = DrafterArchitecture(
    name="dflash2",
    applies_to=lambda config: "dflash_config" in config and _is_dflash2(config),
    needs=(EMBEDDING, HEAD, LAYERS),
    reads=_reads,
    load=_load,
    build=_build,
    tiny_config=_tiny_dflash2,
)
DSPARK = DrafterArchitecture(
    name="dspark",
    applies_to=lambda config: _is_speculators(config, "dspark"),
    needs=(EMBEDDING, HEAD, LAYERS),
    reads=_reads,
    load=_load,
    build=_build,
    tiny_config=_tiny_dspark,
)
