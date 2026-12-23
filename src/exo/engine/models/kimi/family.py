from mlx_lm.models.kimi_k25 import Model as KimiK25Model

from exo.engine.models.deepseek_v3.sharding import DeepSeekShardingStrategy
from exo.engine.models.family import (
    AddedEosTokens,
    Architecture,
    EosRule,
    ModelClasses,
    ModelFamily,
    TokenizerLoader,
)
from exo.engine.models.kimi import reasoning, tokenizer
from exo.engine.models.kimi.kimi_k3 import (
    KimiK3Model,
    KimiK3ModelArgs,
    KimiK31Model,
    KimiK31ModelArgs,
)
from exo.engine.models.kimi.sharding import KimiK3ShardingStrategy, pipeline_parallel
from exo.engine.models.taps import (
    LANGUAGE_MODEL_TAPS,
)

# Kimi K3's text model: KDA linear attention and gated NoPE MLA by turns, a dense layer
# before the latent mixtures of experts (shared experts, an RMS norm in the latent), and
# attention residuals over blocks of 3 layers. Split in two by pipeline (layers 0-1, 2-3)
# the second half starts inside a block, with one block completed before it, and completes
# one of its own. No vision tower.
_KIMI_K3_TEXT_CONFIG: dict[str, object] = {
    "hidden_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "intermediate_size": 64,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 512,
    "hidden_act": "situ",
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "attn_res_block_size": 3,
    "linear_attn_config": {
        "full_attn_layers": [2, 4],
        "kda_layers": [1, 3],
        "gate_lower_bound": -5.0,
        "head_dim": 8,
        "num_heads": 4,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
    },
    "q_lora_rank": 16,
    "kv_lora_rank": 16,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 8,
    "v_head_dim": 8,
    "mla_use_nope": True,
    "mla_use_output_gate": True,
    "num_experts": 8,
    "num_experts_per_token": 2,
    "num_shared_experts": 2,
    "moe_intermediate_size": 16,
    "moe_router_activation_func": "sigmoid",
    "moe_renormalize": True,
    "routed_scaling_factor": 1.0,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "use_grouped_topk": True,
    "num_expert_group": 1,
    "topk_group": 1,
    "routed_expert_hidden_size": 16,
    "latent_moe_use_norm": True,
    "tie_word_embeddings": False,
}

FAMILY = ModelFamily(
    name="kimi",
    # Kimi K2's checkpoints say DeepseekV3ForCausalLM, which the deepseek_v3 family lists.
    model_types=frozenset({"kimi_k2", "kimi_k25", "kimi_k3", "kimi_k31"}),
    # 163586 <|im_end|> ends a K2 / K2.5 turn
    eos_rules=(EosRule((163586,), frozenset({"kimi_k2", "kimi_k25"})),),
    # 163586 <|end_of_msg|> (generation_config.json's eos_token_id) ends a K3 message; the
    # tokenizer config names only [EOS] (163585), which the tokenizer keeps as its own. Added
    # only where the tokenizer has that token at that id, as K2's id is another token.
    added_eos_tokens=(
        AddedEosTokens(
            ((163586, "<|end_of_msg|>"),), frozenset({"kimi_k3", "kimi_k31"})
        ),
    ),
    # Kimi K2 (model_type kimi_k2) loads as mlx-lm's deepseek_v3: see the deepseek_v3 family.
    architectures=(
        Architecture(
            model_type="kimi_k25",
            taps=LANGUAGE_MODEL_TAPS,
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
        # mlx-lm's Kimi K3 with the text model's shell rewritten for exo's pipeline stages
        # (kimi_k3.py in this folder).
        Architecture(
            model_type="kimi_k3",
            taps=LANGUAGE_MODEL_TAPS,
            model_class=KimiK3Model,
            tensor_parallel=KimiK3ShardingStrategy,
            pipeline_parallel=pipeline_parallel,
            tiny_config={"text_config": _KIMI_K3_TEXT_CONFIG},
        ),
        # K3 with an indexer on each full-attention layer that keeps fewer keys than a
        # prompt has: prefill attends to the selected keys from the 17th query on, every
        # decode step to its selection. Each pipeline half has one such layer.
        Architecture(
            model_type="kimi_k31",
            taps=LANGUAGE_MODEL_TAPS,
            model_class=KimiK31Model,
            tensor_parallel=KimiK3ShardingStrategy,
            pipeline_parallel=pipeline_parallel,
            tiny_config={
                "text_config": {
                    **_KIMI_K3_TEXT_CONFIG,
                    "dsa_config": {
                        "dsa_layers": [2, 4],
                        "index_topk": 16,
                        "index_head_dim": 8,
                        "index_num_heads": 4,
                        "index_rope_dim": 0,
                        "index_k_norm_type": "layernorm",
                        "index_topk_freq": 1,
                        "index_skip_topk_offset": 1,
                    },
                },
            },
        ),
    ),
    # K3 and K3.1 load with kimi_k3.py's classes: mlx-lm's K3 with exo's pipeline stages,
    # and K3.1, which mlx-lm doesn't have.
    model_classes=(
        ModelClasses(
            model_type="kimi_k3",
            model_class=KimiK3Model,
            model_args_class=KimiK3ModelArgs,
        ),
        ModelClasses(
            model_type="kimi_k31",
            model_class=KimiK31Model,
            model_args_class=KimiK31ModelArgs,
        ),
    ),
    template_kwargs_hooks=(reasoning.KWARGS_HOOK,),
    tokenizer_loader=TokenizerLoader(
        load=tokenizer.load_tokenizer, applies_to=tokenizer.applies_to
    ),
)
