from exo.engine.models.family import Architecture, ModelClasses, ModelFamily
from exo.engine.models.mistral_large5 import reasoning
from exo.engine.models.mistral_large5.model import Model as MistralLarge5Model
from exo.engine.models.mistral_large5.model import (
    ModelArgs as MistralLarge5ModelArgs,
)
from exo.engine.models.mistral_large5.sharding import (
    MistralLarge5ShardingStrategy,
    fix_pipeline_shard,
)

# exo's mlx-lm has no mistral_large5: model.py is a port of oMLX's and Mistral's vLLM
# reference. It loads the mlx-community / oMLX conversions (config.json with model_type
# mistral_large5); the official consolidated params.json layout is not supported.
#
# The tokenizer (tokenizer.json and the conversion's chat template) loads through mlx-lm:
# its eos_token </s> (2) is config.json's eos_token_id and ends every assistant turn, tool
# calls included, so no EOS rule is needed. mlx-lm finds the [THINK] / [/THINK] reasoning
# tags in the vocabulary. Tool calls ([TOOL_CALLS]name[ARGS]{...}) are not parsed: mlx-lm's
# "mistral" parser has no end marker, which exo's generic tool-call parsing needs.
FAMILY = ModelFamily(
    name="mistral_large5",
    model_types=frozenset({"mistral_large5"}),
    architectures=(
        Architecture(
            model_type="mistral_large5",
            model_class=MistralLarge5Model,
            tensor_parallel=MistralLarge5ShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # Eight blocks: GDP with no FFN, with a latent MoE and with a dense FFN; sparse
            # attention with its own indexer (F), sharing the one before it (S) and dense
            # (D), with each kind of FFN. It starts and ends with GDP blocks, as the
            # released models do. Split in two by pipeline, each half has an F block
            # before its S block. The indexer keeps fewer keys than a prompt has (its 8
            # keys are a choice from the 9th token on); the
            # router's bias is in logit space and the GDP decay has a lower bound, as
            # NemoChonk Flash's.
            tiny_config={
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 8,
                    "hybrid_layer_pattern": "M*E*ME*E*-*EM-",
                    "index_topk_pattern": ["D", "F", "S", "D", "F", "S", "D", "D"],
                    "num_attention_heads": 4,
                    "num_key_value_heads": 1,
                    "head_dim": 8,
                    "v_head_dim": 8,
                    "intermediate_size": 64,
                    "rms_norm_eps": 1e-5,
                    "max_position_embeddings": 512,
                    "tie_word_embeddings": False,
                    "activation_tanh_clamp_scale": 16.0,
                    "num_residual_streams": 3,
                    "wide_residual_max_forget": 0.1,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 2,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                    "linear_conv_kernel_dim": 4,
                    "linear_num_householder": 3,
                    "linear_decay_lower_bound": -20.0,
                    "n_routed_experts": 8,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "moe_latent_size": 16,
                    "n_shared_experts": 1,
                    "routed_scaling_factor": 3.16,
                    "use_load_balancing_bias": True,
                    "router_bias_space": "logit",
                    "scoring_func": "sigmoid",
                    "norm_topk_prob": True,
                    "index_topk": 8,
                    "index_n_heads": 2,
                    "index_head_dim": 8,
                    "indexer_norm_eps": 1e-6,
                    "unemb_logits_in_fp32": True,
                },
            },
        ),
    ),
    reasoning_effort_hooks=(reasoning.HOOK,),
    model_classes=(
        ModelClasses(
            model_type="mistral_large5",
            model_class=MistralLarge5Model,
            model_args_class=MistralLarge5ModelArgs,
        ),
    ),
)
