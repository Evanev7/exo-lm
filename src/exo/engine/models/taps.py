"""What a model lets a drafter read of it: taps.

A drafter made for a model reads more of it than its tokens (exo.engine.drafters): its token
embedding, its head, the hidden states its layers leave at each forward pass. Where those
are differs from one architecture to the next, so each architecture says where, by name
(`Architecture.taps`): a getter for each name, from the loaded model to the part of it. A
kind of drafter says which names it needs, and is refused a model that doesn't offer them.

A getter returns the part itself, the module or the list that holds it, not something that
stands for it: what holds a part's weights, and which layers run where, is what there is to
know of a model split across ranks.

The names so far:

- EMBEDDING: the token embedding, a module called with token ids.
- EMBEDDING_SCALE: what the model multiplies the embedding by before its first layer; only
  for a model that does.
- HEAD: what reads logits off a final hidden state: the head module, or the embedding's
  `as_linear` for a checkpoint that ties them.
- LAYERS: the model's layers, the list it runs one after the other, each a module that
  returns the one hidden state it leaves for each token (first, if it returns more). A model
  whose layers pass anything else between them doesn't offer it.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import mlx.core as mx
from mlx import nn

from exo.engine.sharding.blocks import CustomMlxLayer

EMBEDDING = "embedding"
EMBEDDING_SCALE = "embedding_scale"
HEAD = "head"
LAYERS = "layers"

# For each name, the getter of that part of the loaded model
Taps = Mapping[str, Callable[[nn.Module], Any]]


class TapRefusedError(ValueError):
    """The model doesn't offer what the drafter needs"""


def head_or_tied(holder: nn.Module, embedding: nn.Module) -> Any:
    """The head module `holder.lm_head`, or the embedding read as one where the checkpoint
    ties the two and has no head of its own."""
    head = cast(object, getattr(holder, "lm_head", None))
    return head if isinstance(head, nn.Module) else embedding.as_linear


def tapped(model: nn.Module, taps: Taps, needs: Sequence[str]) -> dict[str, Any]:
    """Every part the model's architecture offers, by name. Refuses a model that doesn't
    offer all of `needs`."""
    missing = [name for name in needs if name not in taps]
    if missing:
        raise TapRefusedError(
            f"The drafter reads {', '.join(missing)} of the model, which "
            f"{type(model).__name__} doesn't offer (it offers: "
            f"{', '.join(sorted(taps)) or 'nothing'}): no such drafter is loaded for it"
        )
    return {name: getter(model) for name, getter in taps.items()}


# Where most models keep them: the text model as `model`, the head beside it
DEFAULT_TAPS: Taps = {
    EMBEDDING: lambda m: m.model.embed_tokens,
    HEAD: lambda m: head_or_tied(m, m.model.embed_tokens),
    LAYERS: lambda m: m.model.layers,
}

# ... and where the models that carry more than a text model do: all of it a level down,
# under `language_model`
LANGUAGE_MODEL_TAPS: Taps = {
    EMBEDDING: lambda m: m.language_model.model.embed_tokens,
    HEAD: lambda m: head_or_tied(m.language_model, m.language_model.model.embed_tokens),
    LAYERS: lambda m: m.language_model.model.layers,
}


class _TappedLayer(CustomMlxLayer):
    def __init__(self, layer: nn.Module, outputs: "LayerOutputs", index: int):
        super().__init__(layer)
        dict.__setitem__(self, "_outputs", outputs)
        dict.__setitem__(self, "_index", index)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        output = cast(Any, self.original_layer)(*args, **kwargs)
        hidden = output[0] if isinstance(output, tuple) else output
        cast(LayerOutputs, self["_outputs"]).left(cast(int, self["_index"]), hidden)
        return output


class LayerOutputs:
    """The hidden states some of a model's layers leave at each forward pass: of the layers
    `layer_ids` of `layers` (a model's LAYERS), in that order."""

    def __init__(self, layers: list[nn.Module], layer_ids: Sequence[int]):
        if not layer_ids or not all(0 <= index < len(layers) for index in layer_ids):
            raise TapRefusedError(
                f"The drafter reads layers {list(layer_ids)} of a model of "
                f"{len(layers)} layers: it was made for another model"
            )
        self._outputs: list[mx.array | None] = [None] * len(layer_ids)
        # The layer that runs last ends a pass
        self._ends_pass = max(range(len(layer_ids)), key=lambda at: layer_ids[at])
        # The passes since `record`, if it was called; the tokens asked to be kept, and
        # those let go
        self._recorded: list[mx.array] | None = None
        self._keep: int | None = None
        self._skipped = 0
        for at, index in enumerate(layer_ids):
            layers[index] = _TappedLayer(layers[index], self, at)

    def left(self, at: int, hidden: mx.array) -> None:
        self._outputs[at] = hidden
        if at != self._ends_pass or self._recorded is None:
            return
        self._recorded.append(self.last())
        if self._keep is not None:
            # Whole passes only: nothing here is evaluated yet
            held = sum(hidden.shape[1] for hidden in self._recorded)
            while held - self._recorded[0].shape[1] >= self._keep:
                held -= self._recorded[0].shape[1]
                self._skipped += self._recorded.pop(0).shape[1]

    def last(self) -> mx.array:
        """Of the last forward pass, [rows, tokens, layers, hidden]; not evaluated."""
        outputs = [output for output in self._outputs if output is not None]
        assert len(outputs) == len(self._outputs), "no forward pass yet"
        return mx.stack(outputs, axis=2)

    def record(self, keep: int | None) -> None:
        """Keep every pass's from now on, for `recorded`: of the last `keep` tokens at
        least, if that is all that is needed (None: of them all)."""
        self._recorded, self._keep, self._skipped = [], keep, 0

    def recorded(self) -> tuple[mx.array | None, int]:
        """Of the passes since `record`, as of one pass over all their tokens ([rows,
        tokens, layers, hidden]; None if there was no pass), and how many of the first
        tokens were left out. Ends the recording."""
        recorded, self._recorded = self._recorded, None
        assert recorded is not None, "record() was not called"
        if not recorded:
            return None, self._skipped
        return mx.concatenate(recorded, axis=1), self._skipped
