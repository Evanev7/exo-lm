from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
)
from exo.engine.models.nemotron_h import omni
from exo.engine.models.nemotron_h.model import Model as NemotronHModel
from exo.engine.models.nemotron_h.model import (
    ModelArgs as NemotronHModelArgs,
)
from exo.engine.models.nemotron_h.sharding import (
    NemotronHShardingStrategy,
    fix_pipeline_shard,
)
from exo.engine.models.taps import (
    EMBEDDING,
    HEAD,
    LAYERS,
    Taps,
    head_or_tied,
)

# What a drafter may read of the loaded model (exo.engine.models.taps)
_TAPS: Taps = {
    EMBEDDING: lambda m: m.backbone.embeddings,
    HEAD: lambda m: head_or_tied(m, m.backbone.embeddings),
    LAYERS: lambda m: m.backbone.layers,
}

FAMILY = ModelFamily(
    name="nemotron_h",
    model_types=frozenset({"nemotron_h", "nemotron_h_omni"}),
    architectures=(
        Architecture(
            model_type="nemotron_h",
            taps=_TAPS,
            model_class=NemotronHModel,
            tensor_parallel=NemotronHShardingStrategy,
            fix_pipeline_shard=fix_pipeline_shard,
            # Each kind of block: Mamba (M), mixture of experts (E), MLP (-) and
            # attention (*). Split in two by pipeline, the first half has no attention
            # block and the second no Mamba block.
            tiny_config={
                "hybrid_override_pattern": ["M", "E", "M", "-", "*", "E"],
                "num_hidden_layers": 6,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "attention_bias": False,
                "mamba_num_heads": 4,
                "mamba_head_dim": 16,
                "mamba_proj_bias": False,
                # A multiple of 32, not 8: mlx-lm's Metal SSM kernel, which takes every
                # one-token step on a carried state on a GPU, gives each of its 32 threads
                # ssm_state_size // 32 states, so with 8 it updated none of them (and
                # the checkpoints have 128)
                "ssm_state_size": 32,
                "conv_kernel": 4,
                "n_groups": 2,
                "use_bias": False,
                "use_conv_bias": True,
                "mlp_bias": False,
                "moe_intermediate_size": 32,
                "moe_shared_expert_intermediate_size": 32,
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "layer_norm_epsilon": 1e-5,
                "max_position_embeddings": 512,
            },
        ),
    ),
    model_classes=(
        # mlx-lm's model with the router logits in float32 (model.py in this folder)
        ModelClasses(
            model_type="nemotron_h",
            model_class=NemotronHModel,
            model_args_class=NemotronHModelArgs,
        ),
        # mlx-lm has no nemotron_h_omni: the language model of the Omni checkpoints
        # (omni.py). Its class subclasses the one above, so it shards like it.
        ModelClasses(
            model_type="nemotron_h_omni",
            model_class=omni.Model,
            model_args_class=omni.ModelArgs,
        ),
    ),
)
