from exo.engine.models.family import Architecture, ModelClasses, ModelFamily
from exo.engine.models.mistral_large4 import reasoning
from exo.engine.models.mistral_large4.model import Model, ModelArgs
from exo.engine.models.mistral_large4.sharding import (
    MistralLarge4ShardingStrategy,
    pipeline_parallel,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

# exo's mlx-lm has no mistral_large4 model: model.py is a port of Hugging Face
# transformers', laid out as mlx-lm's (unmerged) port is, so that the mlx-community
# conversions load.
#
# The tokenizer's eos_token (</s>, 2) is config.json's eos_token_id and ends every
# assistant turn, tool calls included: no EOS rule. Its [THINK] / [/THINK] (34 / 35) are
# among mlx-lm's think tags, so the generic thinking parser reads them. Its tool calls,
# `[TOOL_CALLS]name[ARGS]{json}` with no closing marker, are mlx-lm's "mistral" format,
# which exo's runner doesn't wire up (it needs an end marker): see the report.
FAMILY = ModelFamily(
    name="mistral_large4",
    model_types=frozenset({"mistral_large4"}),
    architectures=(
        Architecture(
            model_type="mistral_large4",
            taps=DEFAULT_TAPS,
            model_class=Model,
            tensor_parallel=MistralLarge4ShardingStrategy,
            pipeline_parallel=pipeline_parallel,
            # A dense layer, then three of the mixture of experts. Layers 1 and 3 are NoPE,
            # and 3 attends over 1's latent cache (as 39, 43, ... do over 35's) with an
            # indexer of its own; 2 reuses 1's top-k. The indexer keeps fewer keys than
            # the prompt has, so attention is sparse in prefill and decode: its 8 keys are
            # a choice from the 9th token on. Split in two
            # by pipeline, the second half starts on 2, with 1's top-k and 1's latent rows
            # from the first.
            tiny_config={
                "text_config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "intermediate_size": 64,
                    "moe_intermediate_size": 32,
                    "num_attention_heads": 4,
                    "kv_lora_rank": 16,
                    "qk_rope_head_dim": 8,
                    "qk_nope_head_dim": 8,
                    "v_head_dim": 8,
                    "n_routed_experts": 8,
                    "n_shared_experts": 1,
                    "num_experts_per_tok": 2,
                    "n_group": 1,
                    "topk_group": 1,
                    "routed_scaling_factor": 1.0,
                    "index_topk": 8,
                    "index_head_dim": 16,
                    "index_n_heads": 4,
                    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                    "indexer_types": ["full", "full", "shared", "full"],
                    "no_rope_layers": [1, 0, 1, 0],
                    "kv_source_layers": [0, 1, 2, 1],
                    "rope_parameters": {
                        "rope_type": "yarn",
                        "rope_theta": 10000.0,
                        "factor": 16.0,
                        "original_max_position_embeddings": 16,
                        "beta_fast": 32.0,
                        "beta_slow": 1.0,
                        "attention_factor": 1.0,
                    },
                    "final_logit_softcapping": 30.0,
                    "rms_norm_eps": 1e-5,
                    "max_position_embeddings": 512,
                },
            },
        ),
    ),
    reasoning_effort_hooks=(reasoning.HOOK,),
    model_classes=(
        ModelClasses(
            model_type="mistral_large4", model_class=Model, model_args_class=ModelArgs
        ),
    ),
)
