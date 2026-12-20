"""Kimi's tokenizer: a custom TikToken tokenizer shipped as remote code, which
transformers 5.x can't load through AutoTokenizer. Tool calls go through mlx-lm's kimi_k2
parser."""

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tool_parsers import kimi_k2

from exo.types.common import ModelId


def applies_to(model_id: ModelId) -> bool:
    return "kimi-k2" in model_id.lower()


def load_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    # tokenization_kimi imports tool_declaration_ts relatively: load that first, as a
    # top-level module, for the absolute import the source is rewritten to below.
    tool_decl_path = model_path / "tool_declaration_ts.py"
    if tool_decl_path.exists():
        spec = importlib.util.spec_from_file_location(
            "tool_declaration_ts", tool_decl_path
        )
        assert spec is not None and spec.loader is not None
        tool_decl_module = importlib.util.module_from_spec(spec)
        sys.modules["tool_declaration_ts"] = tool_decl_module
        spec.loader.exec_module(tool_decl_module)

    tok_path = model_path / "tokenization_kimi.py"
    source = tok_path.read_text()
    source = source.replace("from .tool_declaration_ts", "from tool_declaration_ts")
    tok_module = types.ModuleType("tokenization_kimi")
    tok_module.__file__ = str(tok_path)
    sys.modules["tokenization_kimi"] = tok_module
    exec(compile(source, tok_path, "exec"), tok_module.__dict__)  # noqa: S102
    hf_tokenizer: Any = tok_module.TikTokenTokenizer.from_pretrained(model_path)

    # Patch encode to use internal tiktoken model directly
    # transformers 5.x has a bug in the encode->pad path for slow tokenizers
    def _patched_encode(text: str, **_kwargs: object) -> list[int]:
        # Pass allowed_special="all" to handle special tokens like <|im_user|>
        return list(hf_tokenizer.model.encode(text, allowed_special="all"))

    hf_tokenizer.encode = _patched_encode
    return TokenizerWrapper(
        hf_tokenizer,
        eos_token_ids=eos_token_ids,
        tool_call_start=kimi_k2.tool_call_start,
        tool_call_end=kimi_k2.tool_call_end,
        tool_parser=kimi_k2.parse_tool_call,
    )
