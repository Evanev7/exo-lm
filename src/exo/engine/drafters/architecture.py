"""What exo needs to know of a kind of drafter: which checkpoints are of it, how to load one
for the model it drafts for, and its smallest checkpoint for the tests. The drafters'
counterpart of exo.engine.models.family.Architecture; exo.engine.drafters.registry collects
them."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, final

from mlx import nn

from exo.engine.drafters.drafter import Drafter


@final
@dataclass(frozen=True)
class DrafterArchitecture:
    name: str
    # Whether a checkpoint with this config.json is of this kind
    applies_to: Callable[[Mapping[str, Any]], bool]
    # The parts of the model it reads, by the names of exo.engine.models.taps: a model
    # whose architecture doesn't offer them all is refused
    needs: tuple[str, ...]
    # The drafter of a checkpoint folder and its config.json, for a model whose parts these
    # are (every part its architecture offers, by name). It refuses a model it was not made
    # for.
    load: Callable[[Path, Mapping[str, Any], Mapping[str, Any]], Drafter]
    # What a drafter of this config.json is asked for and reads, without its weights: the
    # most tokens it drafts at once, the model's layers whose hidden states it reads, and
    # how many of the last tokens' a new session is shown (Drafter.draft_tokens, .layers,
    # .history). For the ranks of a split model that hold no drafter.
    reads: Callable[[Mapping[str, Any]], tuple[int, tuple[int, ...], int | None]]
    # The drafter's own parameters as a module, from a config.json: what a checkpoint of it
    # stores, for the tests to write one with random weights
    build: Callable[[Mapping[str, Any]], nn.Module]
    # The config.json of the smallest checkpoint that still takes every path of the kind,
    # for a model of this hidden size, number of layers and vocabulary size. Its thresholds
    # (a sliding window) sit below the tests' prompt lengths, as a model's tiny_config's do.
    tiny_config: Callable[[int, int, int], Mapping[str, Any]]
