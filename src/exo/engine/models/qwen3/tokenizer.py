"""Qwen4's tokenizer: the Hugging Face one, never the remote-code one.

Qwen/Qwen4-35B-A3B ships, at its root, a remote-code tokenizer (tokenization_qwen4.py,
tiktoken.model) whose chat encoding is Python (encoding_qwen4.py), with no Jinja chat
template, and in ``tokenizer-compat/`` a conventional Hugging Face tokenizer (tokenizer.json)
with a Jinja chat template. exo renders prompts to text and encodes the text, and mlx-lm
finds the tool-call format (qwen3_coder's) in the Jinja template: through the remote-code
tokenizer tool calls would come back as text. So this loads the Hugging Face tokenizer:
the checkpoint's own (the mlx-community conversions ship tokenizer-compat's files at their
root) or, failing that, ``tokenizer-compat/``.

Checkpoints with neither (the oMLX ``-oQ*e-mtp`` conversions ship only the remote-code
tokenizer) are refused rather than loaded through remote code: the remote-code tokenizer
loses tool calls, and this loader can't see ``--trust-remote-code``. Copying
``tokenizer-compat/`` from Qwen/Qwen4-35B-A3B into such a checkpoint makes it load.
"""

from pathlib import Path

from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_hf_tokenizer

from exo.types.common import ModelId

COMPAT_DIRECTORY = "tokenizer-compat"


def applies_to(model_id: ModelId) -> bool:
    return "qwen4" in model_id.lower()


def tokenizer_directory(model_path: Path) -> Path:
    """Where the checkpoint's Hugging Face tokenizer is."""
    for directory in (model_path, model_path / COMPAT_DIRECTORY):
        if (directory / "tokenizer.json").is_file():
            return directory
    raise ValueError(
        f"{model_path} has no Hugging Face tokenizer (tokenizer.json), at its root or "
        f"in {COMPAT_DIRECTORY}/: exo does not run Qwen4's remote-code tokenizer. Copy "
        f"{COMPAT_DIRECTORY}/ from Qwen/Qwen4-35B-A3B into it."
    )


def load_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    return load_hf_tokenizer(
        tokenizer_directory(model_path),
        {"trust_remote_code": False},
        eos_token_ids=eos_token_ids,
    )
