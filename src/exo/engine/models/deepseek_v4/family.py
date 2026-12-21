from exo.engine.models.deepseek_v4 import prompt
from exo.engine.models.deepseek_v4.model import Model as DeepseekV4Model
from exo.engine.models.deepseek_v4.model import (
    ModelArgs as DeepseekV4ModelArgs,
)
from exo.engine.models.deepseek_v4.parser import parse_deepseek_v4
from exo.engine.models.deepseek_v4.sharding import (
    DeepseekV4ShardingStrategy,
)
from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
    PromptEncoder,
)

FAMILY = ModelFamily(
    name="deepseek_v4",
    model_types=frozenset({"deepseek_v4"}),
    architectures=(
        Architecture(
            model_type="deepseek_v4",
            model_class=DeepseekV4Model,
            tensor_parallel=DeepseekV4ShardingStrategy,
            # A layer of the window alone, then layers that also attend to keys compressed
            # by 4 (with an indexer that keeps fewer of them than a prompt has) and by 128,
            # the two ratios there are. The first layer's experts are chosen by token, not
            # by a gate. Thresholds: the window of 8 keys from the 9th token on; a key
            # compressed by 4 from the 4th; the indexer's 4 compressed keys are a choice
            # from the 20th token on. The one exception to tests/test_batching.py's
            # THRESHOLDS_BELOW: a key compressed by 128 forms from the 128th token
            # (tiny_late_threshold), since transformers' config (which the tokenizer
            # loads) refuses any ratio but 0, 4 and 128.
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                # The keys are rounded in blocks of 64 dimensions, their rotated ones apart
                "head_dim": 72,
                "qk_rope_head_dim": 8,
                "q_lora_rank": 16,
                "o_lora_rank": 8,
                "o_groups": 2,
                "sliding_window": 8,
                "compress_ratios": [0, 4, 128, 4],
                "index_n_heads": 4,
                "index_head_dim": 32,
                "index_topk": 4,
                # The routed experts are quantised in groups of 32: a group for each rank
                "moe_intermediate_size": 64,
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "num_hash_layers": 1,
                "max_position_embeddings": 512,
            },
            # The 128th token: the first whose logits the third layer's compressed key
            # changes (measured by putting its ratio out of a prompt's reach)
            tiny_late_threshold=128,
            output_parser=OutputParser(
                parse=parse_deepseek_v4, after_thinking_parser=True
            ),
        ),
    ),
    # mlx-lm has no deepseek_v4: the model is in this folder's model.py
    model_classes=(
        ModelClasses(
            model_type="deepseek_v4",
            model_class=DeepseekV4Model,
            model_args_class=DeepseekV4ModelArgs,
        ),
    ),
    prompt_encoder=PromptEncoder(
        applies_to=prompt.applies_to,
        encode=prompt.encode_prompt,
        model_types=frozenset({"deepseek_v4"}),
        # Chat mode and earlier turns end the assistant prefix with a bare `</think>`.
        exact_think_tags=True,
    ),
)
