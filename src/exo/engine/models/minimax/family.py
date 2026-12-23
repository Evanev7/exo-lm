from mlx_lm.models.minimax import Model as MiniMaxModel

from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
)
from exo.engine.models.minimax.m3 import Model as MiniMaxM3Model
from exo.engine.models.minimax.m3 import ModelArgs as MiniMaxM3ModelArgs
from exo.engine.models.minimax.parser import parse_minimax_m3
from exo.engine.models.minimax.reasoning import (
    HOOK as REASONING_EFFORT_HOOK,
)
from exo.engine.models.minimax.reasoning import (
    KWARGS_HOOK as TEMPLATE_KWARGS_HOOK,
)
from exo.engine.models.minimax.sharding import (
    MiniMaxM3ShardingStrategy,
    MiniMaxShardingStrategy,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
    LANGUAGE_MODEL_TAPS,
)

FAMILY = ModelFamily(
    name="minimax",
    # minimax_m3_vl: MiniMax M3 and M3.1, whose checkpoints carry a vision tower that exo
    # doesn't load (text only).
    model_types=frozenset({"minimax", "minimax_m2", "minimax_m3_vl"}),
    architectures=(
        # Also minimax_m2, which mlx-lm loads as minimax.
        Architecture(
            model_type="minimax",
            taps=DEFAULT_TAPS,
            model_class=MiniMaxModel,
            tensor_parallel=MiniMaxShardingStrategy,
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 32,
                "shared_intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rotary_dim": 4,
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "use_qk_norm": True,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "rope_theta": 5000000.0,
            },
        ),
        # mlx-lm's minimax_m3_vl is the text model, with its indexer's blocks cut over a
        # batched row's own positions (m3.py); the checkpoints' vision tower isn't
        # loaded. Every layer keeps its own KV cache, so a pipeline split needs no fixup.
        Architecture(
            model_type="minimax_m3_vl",
            taps=LANGUAGE_MODEL_TAPS,
            model_class=MiniMaxM3Model,
            tensor_parallel=MiniMaxM3ShardingStrategy,
            # A dense layer before the mixtures of experts, and every other layer's
            # attention sparse: an indexer that keeps fewer blocks of keys than a prompt
            # has, its 4 blocks of 4 a choice from the 17th token on. No vision tower is
            # loaded.
            tiny_config={
                "text_config": {
                    "sparse_attention_freq": [0, 1, 0, 1],
                    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "intermediate_size": 32,
                    "dense_intermediate_size": 64,
                    "shared_intermediate_size": 32,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "num_local_experts": 8,
                    "num_experts_per_tok": 2,
                    "index_n_heads": 2,
                    "index_head_dim": 8,
                    "index_block_size": 4,
                    "index_topk_blocks": 4,
                    "index_local_blocks": 1,
                    "max_position_embeddings": 512,
                },
            },
            # <mm:think> tags and namespaced XML tool calls. mlx-lm would detect <think>
            # (in the vocabulary, unused) and a JSON tool-call parser from the template.
            output_parser=OutputParser(
                parse=parse_minimax_m3,
                after_thinking_parser=False,
                coerces_to_tool_schemas=True,
            ),
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="minimax_m3_vl",
            model_class=MiniMaxM3Model,
            model_args_class=MiniMaxM3ModelArgs,
        ),
    ),
    reasoning_effort_hooks=(REASONING_EFFORT_HOOK,),
    template_kwargs_hooks=(TEMPLATE_KWARGS_HOOK,),
)
