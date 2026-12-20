"""What is known of a model family before MLX is loaded: its checkpoints' model_types, their
EOS tokens, and whether they may run with MLX's fast synch (which is set before MLX starts).

Pure Python: nothing here, and nothing in any family's ``spec.py``, may import mlx or mlx-lm.
"""

from dataclasses import dataclass
from typing import final


@final
@dataclass(frozen=True)
class EosRule:
    """Explicit EOS token ids for models whose (lowercased) id contains any of the
    substrings, for checkpoints whose tokenizer config doesn't list them all."""

    model_id_substrings: tuple[str, ...]
    eos_token_ids: tuple[int, ...]


@final
@dataclass(frozen=True)
class AddedEosTokens:
    """EOS tokens added to the tokenizer's own for models whose (lowercased) id contains
    any of the substrings: each one only when the tokenizer has it, as a special token, at
    that id, since a fine-tune that keeps the name can give the id to another token or end
    its turns with a token of its own."""

    model_id_substrings: tuple[str, ...]
    # (token id, token)
    tokens: tuple[tuple[int, str], ...]


@final
@dataclass(frozen=True)
class FamilySpec:
    # The family's folder under exo/engine/models/.
    name: str
    # config.json `model_type` values of the family's checkpoints.
    model_types: frozenset[str]
    eos_rules: tuple[EosRule, ...] = ()
    added_eos_tokens: tuple[AddedEosTokens, ...] = ()
    # False when the family's models must run without MLX fast synch (GPU work that spins on
    # shared memory for CPU results, which exo turns on for RDMA instances): e.g. when their
    # tensor-parallel graphs can deadlock with it.
    fast_synch: bool = True
