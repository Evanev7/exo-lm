from mlx_lm.models.llama import Model as LlamaModel
from mlx_lm.models.ministral3 import Model as Ministral3Model

from exo.engine.models.family import (
    AddedEosTokens,
    Architecture,
    ModelFamily,
    OutputParser,
    TemplateMessagesHook,
)
from exo.engine.models.llama import prompt
from exo.engine.models.llama.parser import (
    in_ipython_environment,
    parse_llama3,
)
from exo.engine.models.llama.sharding import (
    LlamaShardingStrategy,
    Ministral3ShardingStrategy,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
)

# Llama 3's: the eos_token_id of the checkpoints' config.json and generation_config.json.
# tokenizer_config.json names only <|eot_id|>. <|eom_id|> ends a message that hands over to
# a tool (an ipython call, or a JSON tool call in a prompt with tools); without it the model
# went on past its tool call into a new assistant turn of its own. Each is added to the
# tokenizer's own EOS token only where the tokenizer has it at that id: other checkpoints of
# the llama model_type (Llama 2, fine-tunes) have another vocabulary, or end their turns
# with another token (ChatML ones with <|im_end|>), or give the id to another token
# (128008 is <tools> in one, and an unused reserved token in Llama 3.0).
LLAMA_3_EOS_TOKENS = (
    (128001, "<|end_of_text|>"),
    (128008, "<|eom_id|>"),
    (128009, "<|eot_id|>"),
)

FAMILY = ModelFamily(
    name="llama",
    model_types=frozenset({"llama", "ministral3"}),
    added_eos_tokens=(AddedEosTokens(LLAMA_3_EOS_TOKENS, frozenset({"llama"})),),
    architectures=(
        # Also mistral and iquestcoder, which mlx-lm loads as llama.
        Architecture(
            model_type="llama",
            taps=DEFAULT_TAPS,
            model_class=LlamaModel,
            tensor_parallel=LlamaShardingStrategy,
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0,
            },
            # Llama 3's tool calls: bare JSON or after <|python_tag|>, with no markers
            # mlx-lm could find a tool parser by. Only for prompts with Llama 3's ipython
            # environment (a request with tools), so other checkpoints of the
            # architecture, and requests without tools, keep the generic parsers.
            output_parser=OutputParser(
                parse=parse_llama3,
                after_thinking_parser=True,
                applies_to_prompt=in_ipython_environment,
                # Small models write numbers as strings now and then ("a": "17").
                coerces_to_tool_schemas=True,
                # A JSON object that names none of the tools is no call (e.g. one shown
                # in an answer).
                parse_with_tool_names=parse_llama3,
            ),
        ),
        Architecture(
            model_type="ministral3",
            taps=DEFAULT_TAPS,
            model_class=Ministral3Model,
            tensor_parallel=Ministral3ShardingStrategy,
            tiny_config={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                    "llama_4_scaling_beta": 0.1,
                    "original_max_position_embeddings": 16,
                },
            },
        ),
    ),
    template_messages_hooks=(
        TemplateMessagesHook(
            applies_to=prompt.applies_to, prepare=prompt.split_parallel_tool_calls
        ),
    ),
)
