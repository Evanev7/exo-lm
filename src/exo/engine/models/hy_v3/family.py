from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    TokenizerLoader,
)
from exo.engine.models.hy_v3 import tokenizer
from exo.engine.models.hy_v3.model import Model as HyV3Model
from exo.engine.models.hy_v3.model import ModelArgs as HyV3ModelArgs
from exo.engine.models.hy_v3.reasoning import HOOK as REASONING_EFFORT_HOOK
from exo.engine.models.hy_v3.sharding import HyV3ShardingStrategy
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

# exo's mlx-lm has no hy_v3 model: model.py is a port of Hugging Face transformers'.
# Pipeline parallelism needs no fixup: every layer is full attention with its own KV cache.
# The tokenizer's eos_token (<｜hy_eos:opensource｜>, 120025) is config.json's
# eos_token_id and ends every assistant turn, tool calls included: no EOS rule needed.
FAMILY = ModelFamily(
    name="hy_v3",
    model_types=frozenset({"hy_v3"}),
    architectures=(
        Architecture(
            model_type="hy_v3",
            taps=DEFAULT_TAPS,
            model_class=HyV3Model,
            tensor_parallel=HyV3ShardingStrategy,
            # A dense layer before the mixtures of experts
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "moe_intermediate_size": 32,
                "router_scaling_factor": 2.5,
                "first_k_dense_replace": 1,
                "rms_norm_eps": 1e-5,
                "max_position_embeddings": 512,
            },
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="hy_v3",
            model_class=HyV3Model,
            model_args_class=HyV3ModelArgs,
        ),
    ),
    reasoning_effort_hooks=(REASONING_EFFORT_HOOK,),
    tokenizer_loader=TokenizerLoader(load=tokenizer.load_tokenizer),
)
