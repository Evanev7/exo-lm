from mlx_lm.models.glm4_moe import Model as Glm4MoeModel
from mlx_lm.models.glm4_moe_lite import Model as GLM4MoeLiteModel

from exo.engine.models.deepseek_v3.sharding import DeepSeekShardingStrategy
from exo.engine.models.family import Architecture, EosRule, ModelClasses, ModelFamily
from exo.engine.models.glm.glm5_next import Model as Glm5NextModel
from exo.engine.models.glm.glm5_next import (
    ModelArgs as Glm5NextModelArgs,
)
from exo.engine.models.glm.glm_moe_dsa import Model as GlmMoeDsaModel
from exo.engine.models.glm.glm_moe_dsa import (
    ModelArgs as GlmMoeDsaModelArgs,
)
from exo.engine.models.glm.reasoning import GLM_5_2_HOOK, GLM_5_3_HOOK
from exo.engine.models.glm.sharding import (
    GLM4MoeLiteShardingStrategy,
    Glm4MoeShardingStrategy,
    Glm5NextShardingStrategy,
    forward_shared_topk,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

FAMILY = ModelFamily(
    name="glm",
    model_types=frozenset({"glm4_moe", "glm4_moe_lite", "glm_moe_dsa", "glm5_next"}),
    eos_rules=(
        # GLM-5.x: 154820: <|endoftext|>, 154827: <|user|>, 154829: <|observation|>
        EosRule((154820, 154827, 154829), frozenset({"glm_moe_dsa", "glm5_next"})),
        # GLM-4.7 and older
        EosRule((151336, 151329, 151338), frozenset({"glm4_moe", "glm4_moe_lite"})),
    ),
    architectures=(
        # Also solar_open, whose mlx-lm module reuses this class.
        Architecture(
            model_type="glm4_moe",
            taps=DEFAULT_TAPS,
            model_class=Glm4MoeModel,
            tensor_parallel=Glm4MoeShardingStrategy,
            pipeline_layer_count="num_layers",
            # A dense layer before the mixtures of experts
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "first_k_dense_replace": 1,
                "use_qk_norm": True,
                "attention_bias": False,
                "partial_rotary_factor": 0.5,
                "rope_theta": 1000000.0,
                "rope_scaling": None,
                "rms_norm_eps": 1e-5,
                "tie_word_embeddings": False,
                "max_position_embeddings": 512,
            },
        ),
        Architecture(
            model_type="glm4_moe_lite",
            taps=DEFAULT_TAPS,
            model_class=GLM4MoeLiteModel,
            tensor_parallel=GLM4MoeLiteShardingStrategy,
            # A dense layer before the mixtures of experts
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
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 512,
            },
        ),
        # GLM-5's mlx-lm class subclasses DeepSeek V3.2's, so it is sharded and laid out
        # like it. Its output goes through the generic thinking and tool-call parsers:
        # GLM-5 doesn't write V3.2's DSML tool calls.
        Architecture(
            model_type="glm_moe_dsa",
            taps=DEFAULT_TAPS,
            model_class=GlmMoeDsaModel,
            tensor_parallel=DeepSeekShardingStrategy,
            fix_pipeline_shard=forward_shared_topk,
            pipeline_layer_count="num_layers",
            # An indexer that keeps fewer keys than a prompt has, in the first and last
            # layers only: the two between use the first's choice, and split in two by
            # pipeline the second half starts on one of them, with a choice the first half
            # made (forward_shared_topk). A dense layer before the mixtures of experts.
            # Thresholds: the indexer's 16 keys are a choice from the 17th token on, and a
            # prefill takes the sparse path once the cache holds 32 keys
            # (sparse_prefill_min_context).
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
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 512,
                "index_n_heads": 4,
                "index_head_dim": 8,
                "index_topk": 16,
                "indexer_types": ["full", "shared", "shared", "full"],
                "sparse_prefill_min_context": 32,
                "topk_method": "noaux_tc",
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "moe_layer_freq": 1,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                "attention_bias": False,
            },
        ),
        # GLM-5.3-Flash: KDA linear attention, NoPE MLA with a k-pool DSA indexer and
        # hyper-connections (glm5_next.py in this folder). Each layer builds its attention
        # mask from its own cache, so pipeline shards need no cache-index fixup.
        Architecture(
            model_type="glm5_next",
            model_class=Glm5NextModel,
            tensor_parallel=Glm5NextShardingStrategy,
            # Linear attention and sparse attention by turns, a dense layer before the
            # mixtures of experts, and an indexer that keeps fewer keys than a prompt has:
            # its 16 keys, pooled by 4, are a choice from the 20th token on.
            tiny_config={
                "layer_types": [
                    "linear_attention",
                    "indexed_attention",
                    "linear_attention",
                    "indexed_attention",
                ],
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "first_k_dense_replace": 1,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "linear_attn_config": {
                    "num_heads": 4,
                    "head_dim": 8,
                    "short_conv_kernel_size": 4,
                },
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "q_lora_rank": 16,
                "kv_lora_rank": 16,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "index_n_heads": 4,
                "index_head_dim": 8,
                "index_topk": 16,
                "index_kpool": 4,
            },
        ),
    ),
    # mlx-lm's GLM-5.x model with the reference DSA indexer key-norm epsilon
    # (glm_moe_dsa.py in this folder), and GLM-5.3-Flash, which mlx-lm doesn't have
    # (glm5_next.py).
    model_classes=(
        ModelClasses(
            model_type="glm_moe_dsa",
            model_class=GlmMoeDsaModel,
            model_args_class=GlmMoeDsaModelArgs,
        ),
        ModelClasses(
            model_type="glm5_next",
            model_class=Glm5NextModel,
            model_args_class=Glm5NextModelArgs,
        ),
    ),
    reasoning_effort_hooks=(GLM_5_2_HOOK, GLM_5_3_HOOK),
)
