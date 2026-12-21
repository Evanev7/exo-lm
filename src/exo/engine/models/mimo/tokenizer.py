"""MiMo-V2's tokenizer: mlx-lm's, told the tool-call format.

MiMo-V2.6's chat template writes a tool call as Qwen3-Coder's XML, without its newlines::

    <tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>

mlx-lm recognises Qwen3-Coder's format only by ``<tool_call>\\n<function=`` in the template,
so it took MiMo's for bare JSON (``json_tools``, which the mlx-community conversion also
writes into its tokenizer_config.json) and parsed no call. Its ``qwen3_coder`` parser reads
the format with or without the newlines; it is the parser the mlx-community conversion's
model card names. MiMo-V2-Flash's template has the newlines, and the same parser.
"""

from pathlib import Path

from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_mlx_lm_tokenizer

from exo.types.common import ModelId


def applies_to(model_id: ModelId) -> bool:
    return "mimo-v2" in model_id.lower()


def load_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    # Passed to from_pretrained, it takes the place of tokenizer_config.json's own
    return load_mlx_lm_tokenizer(
        model_path,
        tokenizer_config_extra={"tool_parser_type": "qwen3_coder"},
        eos_token_ids=eos_token_ids,
    )
