from pathlib import Path

from mlx import nn

from exo.engine.models.deepseek_v41 import prompt
from exo.engine.models.deepseek_v41.model import Model, ModelArgs
from exo.engine.models.deepseek_v41.parser import parse_deepseek_v41
from exo.engine.models.deepseek_v41.sharding import (
    DeepseekV41ShardingStrategy,
    pipeline_parallel,
)
from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
    PromptEncoder,
)


def _load_engram(model: nn.Module, model_path: Path) -> None:
    assert isinstance(model, Model)
    model.load_engram(model_path)


FAMILY = ModelFamily(
    name="deepseek_v41",
    model_types=frozenset({"deepseek_v41"}),
    # With fast synch, a tensor-parallel prefill over RDMA can stop making progress on
    # prompts of over about 1k tokens (where the sparse top-k selection starts).
    fast_synch=False,
    architectures=(
        Architecture(
            model_type="deepseek_v41",
            model_class=Model,
            tensor_parallel=DeepseekV41ShardingStrategy,
            pipeline_parallel=pipeline_parallel,
            # A layer of the window alone, then three that also attend to keys compressed
            # by 4, which the second layer makes: it and the last choose among them (fewer
            # than a prompt has; the last from candidates of the second's), and the third
            # uses the second's choice. Split in two by pipeline, the compressed keys, the
            # indexer's keys, the choice and the candidates all cross to the second half.
            # No layer has an engram: its tables are hashed by a tokenizer's own token map.
            # Thresholds: the window of 8 keys from the 9th token on; a compressed key from
            # the 4th; the indexer's 2 compressed keys are a choice from the 12th token on,
            # and the candidates' 2 blocks from the 20th.
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "head_dim": 32,
                "qk_rope_head_dim": 8,
                "q_lora_rank": 16,
                "o_lora_rank": 8,
                "o_groups": 2,
                "sliding_window": 8,
                "compress_ratios": [0, 4, 4, 4],
                "kv_source_layer_ids": [1],
                "index_source_layer_ids": [1, 3],
                "candidate_source_layer_id": 1,
                "candidate_topk_blocks": 2,
                "candidate_block_size": 2,
                "index_n_heads": 2,
                "index_head_dim": 32,
                "index_topk": 2,
                "moe_intermediate_size": 32,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 512,
            },
            output_parser=OutputParser(
                parse=parse_deepseek_v41, after_thinking_parser=True
            ),
            post_load=_load_engram,
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="deepseek_v41", model_class=Model, model_args_class=ModelArgs
        ),
    ),
    prompt_encoder=PromptEncoder(
        applies_to=prompt.applies_to,
        encode=prompt.encode_prompt,
        model_types=frozenset({"deepseek_v41"}),
        # chat mode is `<｜Assistant｜></think>`: thinking closed without an opener
        exact_think_tags=True,
    ),
)
