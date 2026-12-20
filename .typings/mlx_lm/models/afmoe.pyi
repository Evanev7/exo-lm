"""Type stubs for mlx_lm.models.afmoe"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from .base import BaseModelArgs
from .cache import KVCache, RotatingKVCache
from .switch_layers import SwitchGLU

@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    layer_types: List[str]
    vocab_size: int = ...
    hidden_size: int = ...
    intermediate_size: int = ...
    moe_intermediate_size: int = ...
    num_hidden_layers: int = ...
    num_attention_heads: int = ...
    num_key_value_heads: int = ...
    head_dim: int = ...
    max_position_embeddings: int = ...
    rms_norm_eps: float = ...
    rope_theta: float = ...
    rope_scaling: Optional[Dict[str, Union[float, str]]] = ...
    tie_word_embeddings: bool = ...
    num_experts: int = ...
    num_experts_per_tok: int = ...
    num_shared_experts: int = ...
    num_dense_layers: int = ...
    route_norm: bool = ...
    route_scale: float = ...
    score_func: str = ...
    n_group: int = ...
    topk_group: int = ...
    sliding_window: int = ...
    mup_enabled: bool = ...

class Attention(nn.Module):
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    is_local_attention: bool
    scale: float
    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear
    gate_proj: nn.Linear
    q_norm: nn.RMSNorm
    k_norm: nn.RMSNorm
    rope: Optional[nn.Module]

    def __init__(self, args: ModelArgs, is_local_attention: bool = False) -> None: ...
    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array: ...

class MLP(nn.Module):
    gate_proj: nn.Linear
    down_proj: nn.Linear
    up_proj: nn.Linear

    def __init__(
        self, args: ModelArgs, intermediate_size: Optional[int] = None
    ) -> None: ...
    def __call__(self, x: mx.array) -> mx.array: ...

class MoERouter(nn.Module):
    gate: nn.Linear

    def __init__(self, args: ModelArgs) -> None: ...
    def __call__(self, x: mx.array) -> mx.array: ...

class AfmoeMoE(nn.Module):
    args: ModelArgs
    num_experts: int
    num_experts_per_tok: int
    route_norm: bool
    route_scale: float
    score_func: str
    n_group: int
    topk_group: int
    router: MoERouter
    expert_bias: mx.array
    experts: SwitchGLU
    shared_experts: MLP

    def __init__(self, args: ModelArgs) -> None: ...
    def __call__(self, x: mx.array) -> mx.array: ...

class DecoderLayer(nn.Module):
    hidden_size: int
    use_sliding: bool
    layer_idx: int
    self_attn: Attention
    mlp: MLP | AfmoeMoE
    input_layernorm: nn.RMSNorm
    post_attention_layernorm: nn.RMSNorm
    pre_mlp_layernorm: nn.RMSNorm
    post_mlp_layernorm: nn.RMSNorm

    def __init__(
        self, args: ModelArgs, layer_idx: int, use_sliding: bool = False
    ) -> None: ...
    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array: ...

class AfmoeModel(nn.Module):
    args: ModelArgs
    vocab_size: int
    num_hidden_layers: int
    layer_types: List[str]
    sliding_window: int
    mup_enabled: bool
    hidden_size: int
    embed_tokens: nn.Embedding
    layers: list[DecoderLayer]
    norm: nn.RMSNorm
    fa_idx: int
    swa_idx: Optional[int]

    def __init__(self, args: ModelArgs) -> None: ...
    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array: ...

class Model(nn.Module):
    args: ModelArgs
    model_type: str
    model: AfmoeModel
    lm_head: nn.Linear

    def __init__(self, args: ModelArgs) -> None: ...
    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array: ...
    def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]: ...
    @property
    def layers(self) -> list[DecoderLayer]: ...
    def make_cache(self) -> list[KVCache | RotatingKVCache]: ...
    @property
    def cast_predicate(self) -> Callable[[str], bool]: ...
    @property
    def quant_predicate(
        self,
    ) -> Callable[[str, nn.Module], bool | dict[str, int]]: ...
