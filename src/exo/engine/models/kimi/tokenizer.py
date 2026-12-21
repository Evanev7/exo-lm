"""Kimi's tokenizer: a custom TikToken tokenizer shipped as remote code, which
transformers 5.x can't load through AutoTokenizer.

Kimi K2 / K2.5 write their tool calls in K2's sections (mlx-lm's kimi_k2 parser). Kimi K3 /
K3.1 write everything in XTML (``<|open|>tag attrs<|sep|> ... <|close|>tag<|sep|>``): mlx-lm's
TokenizerWrapper finds the thinking channel (``<|open|>think<|sep|>``) in the vocabulary
itself. K3's tokenizer renders its prompts with the checkpoint's encoding_k3.py (its
apply_chat_template), not a Jinja template.

K3's output is not fully parsed yet:
- Its tool calls don't parse. They are given mlx-lm's kimi_k3 parser, whose start marker
  ``<|open|>tools<|sep|>`` is three tokens, and exo's generic tool-call parser matches its
  start marker against one token at a time, so it never sees a call begin: the call reaches
  the client as text.
- The ``<|open|>response<|sep|>`` markers that open its answer after thinking are left in
  the content.
Both wait on a parser that follows XTML's tags as a state machine.
"""

import importlib
import importlib.util
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_mlx_lm_tokenizer

from exo.engine.constants import TRUST_REMOTE_CODE
from exo.types.common import ModelId

# Modules tokenization_kimi.py imports relatively from its own folder: K2's tool
# declarations, K3's XTML chat encoding.
_HELPER_MODULES = ("tool_declaration_ts", "encoding_k3")
# The vocabulary of the XTML format (what mlx-lm checks for it too)
_XTML_TOKENS = ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>")


def applies_to(model_id: ModelId) -> bool:
    # By id alone, which also catches models that merely name Kimi (e.g. a Qwen distill of
    # K3): load_tokenizer hands those, which ship no tokenization_kimi.py, to mlx-lm.
    lowered = model_id.lower()
    return "kimi-k2" in lowered or "kimi-k3" in lowered


def _load_helper_module(model_path: Path, name: str) -> None:
    """Load the checkpoint's `name`.py as a top-level module, for the absolute import the
    tokenizer's source is rewritten to below."""
    path = model_path / f"{name}.py"
    if not path.exists():
        return
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def load_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    tok_path = model_path / "tokenization_kimi.py"
    if not tok_path.exists():
        # Not Kimi's tokenizer: load it as exo loads any other
        return load_mlx_lm_tokenizer(
            model_path,
            tokenizer_config_extra={"trust_remote_code": TRUST_REMOTE_CODE},
            eos_token_ids=eos_token_ids,
        )

    for name in _HELPER_MODULES:
        _load_helper_module(model_path, name)

    source = tok_path.read_text()
    for name in _HELPER_MODULES:
        source = source.replace(f"from .{name}", f"from {name}")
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

    vocab = cast(dict[str, int], hf_tokenizer.get_vocab())
    parser_name = "kimi_k3" if all(t in vocab for t in _XTML_TOKENS) else "kimi_k2"
    # mlx-lm's own lookup of its tool parsers (exo has type stubs for kimi_k2 alone)
    parser = importlib.import_module(f"mlx_lm.tool_parsers.{parser_name}")
    return TokenizerWrapper(
        hf_tokenizer,
        eos_token_ids=eos_token_ids,
        tool_call_start=cast(str, parser.tool_call_start),
        tool_call_end=cast(str, parser.tool_call_end),
        tool_parser=cast(Callable[..., Any], parser.parse_tool_call),
    )
