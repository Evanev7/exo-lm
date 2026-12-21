from mlx_lm.models.kimi_k25 import Model as KimiK25Model

from exo.engine.models.deepseek_v3.sharding import DeepSeekShardingStrategy
from exo.engine.models.family import Architecture, EosRule, ModelFamily, TokenizerLoader
from exo.engine.models.kimi import tokenizer

FAMILY = ModelFamily(
    name="kimi",
    # Kimi K2's checkpoints say DeepseekV3ForCausalLM, which the deepseek_v3 family lists.
    model_types=frozenset({"kimi_k2", "kimi_k25"}),
    eos_rules=(EosRule(("kimi-k2",), (163586,)),),
    # Kimi K2 (model_type kimi_k2) loads as mlx-lm's deepseek_v3: see the deepseek_v3 family.
    architectures=(
        Architecture(
            model_type="kimi_k25",
            model_class=KimiK25Model,
            tensor_parallel=DeepSeekShardingStrategy,
            pipeline_layer_count="num_layers",
            # The text model is deepseek_v3's; no vision tower is loaded
            tiny_config={
                "text_config": {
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
            },
        ),
    ),
    tokenizer_loader=TokenizerLoader(
        applies_to=tokenizer.applies_to, load=tokenizer.load_tokenizer
    ),
)
