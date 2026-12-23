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
  whose layers pass anything else between them doesn't offer it. On a rank of a pipeline
  it is the rank's own layers: its run of them alone, or the whole model's list with None
  where another rank has the layer.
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
    def __init__(
        self, layer: nn.Module, outputs: "LayerOutputs", slot: int | None, last: bool
    ):
        super().__init__(layer)
        dict.__setitem__(self, "_outputs", outputs)
        dict.__setitem__(self, "_slot", slot)
        dict.__setitem__(self, "_last", last)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        output = cast(Any, self.original_layer)(*args, **kwargs)
        hidden = output[0] if isinstance(output, tuple) else output
        cast(LayerOutputs, self["_outputs"]).left(
            cast(int | None, self["_slot"]), hidden, cast(bool, self["_last"])
        )
        return output


def _tap(layers: list[nn.Module], index: int, tapped: _TappedLayer) -> None:
    """Put the tap around the layer itself: inside whatever already stands in for it in the
    list (a pipeline stage's first or last layer, which receives and sends around it)."""
    holder: CustomMlxLayer | None = None
    layer = layers[index]
    while isinstance(layer, CustomMlxLayer):
        holder, layer = layer, layer.original_layer
    assert layer is tapped.original_layer
    if holder is None:
        layers[index] = tapped
    else:
        dict.__setitem__(holder, "_original_layer", tapped)


def _innermost(layer: nn.Module) -> nn.Module:
    while isinstance(layer, CustomMlxLayer):
        layer = layer.original_layer
    return layer


class LayerOutputs:
    """The hidden states some of a model's layers leave at each forward pass: of the layers
    `layer_ids` (indices into the whole model's layers), in that order.

    `layers` is the model's LAYERS. On one rank of a pipeline it holds that rank's layers
    alone (the run from `first_layer`, or the whole model's list with None elsewhere), and
    the rank sees what its own layers leave; what the other ranks' leave reaches it over
    `group`, in a collective every rank makes at the same points: where `last` is evaluated
    and in `recorded`. A rank of a model split by tensor has every layer, each of which
    leaves the whole hidden state on every rank: there is nothing to bring together."""

    def __init__(
        self,
        layers: list[nn.Module],
        layer_ids: Sequence[int],
        *,
        layer_count: int | None = None,
        first_layer: int = 0,
        group: mx.distributed.Group | None = None,
    ):
        layer_count = len(layers) if layer_count is None else layer_count
        if not layer_ids or not all(0 <= index < layer_count for index in layer_ids):
            raise TapRefusedError(
                f"The drafter reads layers {list(layer_ids)} of a model of "
                f"{layer_count} layers: it was made for another model"
            )
        # Where the whole model's layer `index` is in this rank's list, if it is there
        offset = 0 if len(layers) == layer_count else first_layer
        here = {
            index - offset
            for index in range(layer_count)
            if 0 <= index - offset < len(layers) and layers[index - offset] is not None
        }
        assert here, "a rank with no layers"
        # A rank that has every layer has all they leave: the only one, or one of those a
        # model is split across by tensor. Summed, they would come out as many times too large.
        self._group = None if len(here) == layer_count else group
        self._outputs: list[mx.array | None] = [None] * len(layer_ids)
        self._local = [index - offset in here for index in layer_ids]
        # What the rank's last layer left: a pass is over, and this is its shape
        self._last: mx.array | None = None
        # The passes since `record`, if it was called; the tokens asked to be kept, and
        # those let go
        self._recorded: list[mx.array] | None = None
        self._keep: int | None = None
        self._skipped = 0
        slots = {index - offset: slot for slot, index in enumerate(layer_ids)}
        for at in sorted(here & (set(slots) | {max(here)})):
            layer = _innermost(layers[at])
            _tap(layers, at, _TappedLayer(layer, self, slots.get(at), at == max(here)))

    def left(self, slot: int | None, hidden: mx.array, last: bool) -> None:
        if slot is not None:
            self._outputs[slot] = hidden
        if not last:
            return
        self._last = hidden
        if self._recorded is None:
            return
        self._recorded.append(self._here())
        if self._keep is not None:
            # Whole passes only: nothing here is evaluated yet
            held = sum(hidden.shape[1] for hidden in self._recorded)
            while held - self._recorded[0].shape[1] >= self._keep:
                held -= self._recorded[0].shape[1]
                self._skipped += self._recorded.pop(0).shape[1]

    def _here(self) -> mx.array:
        """The last pass's, with zeros for the layers another rank has"""
        assert self._last is not None, "no forward pass yet"
        outputs = [
            cast(mx.array, output) if local else mx.zeros_like(self._last)
            for output, local in zip(self._outputs, self._local, strict=True)
        ]
        return mx.stack(outputs, axis=2)

    def _everywhere(self, here: mx.array) -> mx.array:
        if self._group is None:
            return here
        return mx.distributed.all_sum(here, group=self._group)

    def last(self) -> mx.array:
        """Of the last forward pass, [rows, tokens, layers, hidden]; not evaluated. With
        other ranks, every rank evaluates it, at the same point of its work."""
        return self._everywhere(self._here())

    def record(self, keep: int | None) -> None:
        """Keep every pass's from now on, for `recorded`: of the last `keep` tokens at
        least, if that is all that is needed (None: of them all)."""
        self._recorded, self._keep, self._skipped = [], keep, 0

    def recorded(self) -> tuple[mx.array | None, int]:
        """Of the passes since `record`, as of one pass over all their tokens ([rows,
        tokens, layers, hidden]; None if there was no pass), and how many of the first
        tokens were left out. Ends the recording. With other ranks, every rank calls it
        at the same point of its work: the ranks' layers are brought together here."""
        recorded, self._recorded = self._recorded, None
        assert recorded is not None, "record() was not called"
        if not recorded:
            return None, self._skipped
        everywhere = self._everywhere(mx.concatenate(recorded, axis=1))
        if self._group is not None:
            mx.eval(everywhere)
        return everywhere, self._skipped
