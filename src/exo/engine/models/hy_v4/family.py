from pathlib import Path
from typing import cast

from mlx import nn

from exo.engine.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    TokenizerLoader,
)
from exo.engine.models.hy_v3.tokenizer import load_tokenizer as load_hy_tokenizer
from exo.engine.models.hy_v4.model import Model as HyV4FlashModel
from exo.engine.models.hy_v4.model import ModelArgs as HyV4FlashModelArgs
from exo.engine.models.hy_v4.model_ids import is_hy4_flash_model_id
from exo.engine.models.hy_v4.reasoning import HOOK as REASONING_EFFORT_HOOK
from exo.engine.models.hy_v4.sharding import HyV4FlashShardingStrategy
from exo.types.common import ModelId


def _attach_engram_tables(model: nn.Module, model_path: Path) -> None:
    cast(HyV4FlashModel, model).attach_engram_tables(model_path)


def _is_hy4_flash(model_id: ModelId) -> bool:
    return is_hy4_flash_model_id(model_id)


# exo's mlx-lm has no hy_v4_flash: model.py is a port of transformers' (an unmerged pull
# request). Pipeline parallelism needs no fixup: every layer builds its mask from its own
# cache, and the token ids that the Engram layers hash reach every rank with the inputs.
# The tokenizer has Hy3's ``:opensource`` think and tool-call tags, so Hy3's loader is
# reused: it finds the think tags (<think:opensource> 120029, </think:opensource> 120030)
# and the tool-call block (<tool_calls:opensource> ... </tool_calls:opensource>). Its
# eos_token (<｜hy_end:opensource｜>, 120025) is config.json's eos_token_id and ends every
# assistant turn, tool calls included: no EOS rule needed. Hy4-flash writes a call as
# <tool_call:opensource>NAME<arg_key:opensource>... with no <tool_sep:opensource> after
# the name (its vocabulary has none), which Hy3's parser takes as optional; the values
# are encoded as Hy3's are (strings as written, the rest as JSON).
FAMILY = ModelFamily(
    name="hy_v4",
    model_types=frozenset({"hy_v4_flash"}),
    architectures=(
        Architecture(
            model_type="hy_v4_flash",
            model_class=HyV4FlashModel,
            tensor_parallel=HyV4FlashShardingStrategy,
            # Two indexed layers (the first with the dense MLP, the second with an Engram
            # memory), then two sliding ones (the second with an Engram memory, so with a
            # full cache): split in two by pipeline, the second half has no indexed layer.
            # The indexer keeps 3 groups of 4 tokens and the query's own group, fewer than
            # a prompt has; the window (8) is shorter than a prompt too. Thresholds: the window of 8 keys from the 9th token on; the indexer's choice from the 17th; the Engram
            # memory's n-grams, of 2 and 3 tokens, whole from the 3rd. The clamp of the
            # routed experts' SwiGLU is low enough to be reached with random weights.
            tiny_config={
                "text_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "deepseek_sparse_attention",
                        "deepseek_sparse_attention",
                        "sliding_attention",
                        "sliding_attention",
                    ],
                    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "swa_num_attention_heads": 8,
                    "q_lora_rank": 16,
                    "kv_lora_rank": 16,
                    "qk_nope_head_dim": 8,
                    "qk_rope_head_dim": 8,
                    "v_head_dim": 8,
                    "sliding_window": 8,
                    "rope_parameters": {
                        "deepseek_sparse_attention": {
                            "rope_type": "default",
                            "rope_theta": 10000000,
                            "mrope_section": [2, 1, 1],
                            "mrope_interleaved": True,
                        },
                        "sliding_attention": {
                            "rope_type": "default",
                            "rope_theta": 10000,
                            "mrope_section": [2, 1, 1],
                            "mrope_interleaved": True,
                        },
                    },
                    "index_n_heads": 2,
                    "index_head_dim": 16,
                    "index_topk": 16,
                    "compressed_indexer_compress_ratio": 4,
                    "compressed_indexer_candidate_topk": 16,
                    "compressed_indexer_group_topk": 4,
                    "n_routed_experts": 8,
                    "num_experts_per_tok": 2,
                    "n_shared_experts": 1,
                    "moe_intermediate_size": 16,
                    "routed_expert_hidden_size": 16,
                    "routed_scaling_factor": 2.5,
                    "swiglu_limit": 1.0,
                    "hc_mult": 4,
                    "hc_magnitude": 2.0,
                    "hc_eps": 1e-6,
                    "engram_layer_ids": [2, 4],
                    "engram_max_ngram_size": 3,
                    "engram_n_head_per_ngram": 2,
                    "engram_n_embed_per_ngram": 16,
                    "engram_layer_head_vocab_sizes": {
                        "2": [[101, 103], [107, 109]],
                        "4": [[113, 127], [131, 137]],
                    },
                    # Ids the tiny tokenizer never produces in a prompt: padding, and
                    # a map shorter than the vocabulary (ids past it read as padding)
                    "engram_pad_id": 97,
                    "engram_seed": 0,
                    "engram_lookup_table_size": 98,
                    "rms_norm_eps": 1e-5,
                    "max_position_embeddings": 512,
                    "enable_lm_head_fp32": True,
                    "tie_word_embeddings": False,
                },
            },
            # The Engram tables are read from the checkpoint files while running
            post_load=_attach_engram_tables,
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="hy_v4_flash",
            model_class=HyV4FlashModel,
            model_args_class=HyV4FlashModelArgs,
        ),
    ),
    reasoning_effort_hook=REASONING_EFFORT_HOOK,
    tokenizer_loader=TokenizerLoader(applies_to=_is_hy4_flash, load=load_hy_tokenizer),
)
