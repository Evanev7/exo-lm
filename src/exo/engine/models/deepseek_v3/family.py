from mlx_lm.models.deepseek_v3 import Model as DeepseekV3Model
from mlx_lm.models.deepseek_v32 import Model as DeepseekV32Model

from exo.engine.models.deepseek_v3 import prompt
from exo.engine.models.deepseek_v3.parser import parse_deepseek_v32
from exo.engine.models.deepseek_v3.sharding import DeepSeekShardingStrategy
from exo.engine.models.family import (
    Architecture,
    ModelFamily,
    OutputParser,
    PromptEncoder,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

# DSML tool calls after the thinking block. Only for DeepSeek V3.2's own model_type: GLM-5's
# mlx-lm class subclasses V3.2's, but GLM-5 writes its tool calls in its own format.
DEEPSEEK_V32_OUTPUT_PARSER = OutputParser(
    parse=parse_deepseek_v32,
    after_thinking_parser=True,
    model_types=frozenset({"deepseek_v32"}),
)

FAMILY = ModelFamily(
    name="deepseek_v3",
    model_types=frozenset({"deepseek_v3", "deepseek_v32"}),
    architectures=(
        # Also Kimi K2, whose model_type kimi_k2 mlx-lm loads as deepseek_v3.
        Architecture(
            model_type="deepseek_v3",
            taps=DEFAULT_TAPS,
            model_class=DeepseekV3Model,
            tensor_parallel=DeepSeekShardingStrategy,
            pipeline_layer_count="num_layers",
            # A dense layer before the mixtures of experts, whose experts are in two
            # groups of which one is chosen
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "q_lora_rank": 16,
                "kv_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "n_group": 2,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 512,
            },
        ),
        Architecture(
            model_type="deepseek_v32",
            taps=DEFAULT_TAPS,
            model_class=DeepseekV32Model,
            tensor_parallel=DeepSeekShardingStrategy,
            pipeline_layer_count="num_layers",
            output_parser=DEEPSEEK_V32_OUTPUT_PARSER,
            # As deepseek_v3's, with an indexer that keeps fewer keys than a prompt has,
            # and a sparse prefill from fewer than that. Thresholds: the indexer's 16 keys
            # are a choice from the 17th token on, and a prefill takes the sparse path once
            # the cache holds 32 keys (sparse_prefill_min_context).
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "q_lora_rank": 16,
                "kv_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "n_group": 2,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 512,
                "index_n_heads": 4,
                "index_head_dim": 8,
                "index_topk": 16,
                "sparse_prefill_min_context": 32,
            },
        ),
    ),
    # DeepSeek V3.2 ships no Jinja template; V3 and V3.1 render through theirs.
    prompt_encoder=PromptEncoder(
        model_types=frozenset({"deepseek_v32"}),
        encode=prompt.encode_prompt,
        # Chat mode and earlier turns open the assistant turn with a bare `</think>`.
        exact_think_tags=True,
    ),
)
