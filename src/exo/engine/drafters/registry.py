"""Every kind of drafter exo loads, and the loading of one for a model."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from mlx import nn

from exo.engine.drafters.architecture import DrafterArchitecture
from exo.engine.drafters.dflash import DFLASH, DFLASH2
from exo.engine.drafters.drafter import Drafter
from exo.engine.models.family import Architecture
from exo.engine.models.taps import LAYERS, LayerOutputs, tapped

DRAFTER_ARCHITECTURES: tuple[DrafterArchitecture, ...] = (DFLASH, DFLASH2)


class UnknownDrafterError(ValueError):
    """The checkpoint is not a drafter of a kind exo loads"""


def drafter_architecture(config: Mapping[str, Any]) -> DrafterArchitecture:
    """The kind of drafter a checkpoint with this config.json is."""
    matches = [a for a in DRAFTER_ARCHITECTURES if a.applies_to(config)]
    if len(matches) != 1:
        kinds = ", ".join(a.name for a in DRAFTER_ARCHITECTURES)
        raise UnknownDrafterError(
            f"Not a drafter exo loads (it loads: {kinds}): architectures "
            f"{config.get('architectures')}, model_type {config.get('model_type')}"
        )
    return matches[0]


def load_drafter(
    path: Path, model: nn.Module, architecture: Architecture | None
) -> tuple[Drafter, LayerOutputs | None]:
    """The drafter of the checkpoint folder for the loaded model, of this architecture, and
    the hidden states it reads of the model's passes, if it reads any: the model's layers
    are wrapped to give them."""
    config = cast(Mapping[str, Any], json.loads((path / "config.json").read_text()))
    kind = drafter_architecture(config)
    taps = {} if architecture is None else architecture.taps
    parts = tapped(model, taps, kind.needs)
    drafter = kind.load(path, config, parts)
    if architecture is not None and architecture.make_rewindable is not None:
        architecture.make_rewindable(model)
    if not drafter.layers:
        return drafter, None
    return drafter, LayerOutputs(parts[LAYERS], drafter.layers)
