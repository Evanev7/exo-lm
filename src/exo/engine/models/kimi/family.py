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
        ),
    ),
    tokenizer_loader=TokenizerLoader(
        applies_to=tokenizer.applies_to, load=tokenizer.load_tokenizer
    ),
)
