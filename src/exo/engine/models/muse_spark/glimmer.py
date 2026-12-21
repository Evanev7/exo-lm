"""Meta's Muse Glimmer (``muse_glimmer``, Glimmer 1.0 and 1.5): mlx-lm's text model, with
two fixes.

Provenance
----------
- Subclasses ``Model`` from mlx-lm's ``mlx_lm/models/muse_glimmer.py`` at commit
  6b572ab1b531dd8fd2d13f6f36a89c2eccda18ea (ml-explore/mlx-lm, the version exo pins), MIT
  licence, Copyright (c) 2026 Apple Inc. Nothing of it is copied: the layers, the attention
  and the logit softcap are mlx-lm's own. Written 2026-12-21.
- mlx-lm's file states it was checked against Meta's transformers implementation (5.15).
  Cross-read here against transformers 5.27.1's ``modeling_muse_glimmer.py`` (the text
  model, ``MuseGlimmerTextModel``, and ``MuseGlimmerForConditionalGeneration``'s head): the
  same arithmetic, with the rounding differences listed below.

Local changes against mlx-lm
----------------------------
- ``sanitize`` also drops the vision tower of Meta's own checkpoints, which nest it under
  ``model.`` (``model.vision_tower.*``, ``model.vision_adapter.*``,
  ``model.vision_projection.*``). mlx-lm's drops only the MLX conversions' top-level
  ``vision_*`` keys and leaves these. exo loads non-strictly, which would pass over them;
  dropping them makes the sanitized weights exactly the text model's, so that a strict
  ``mlx_lm.load`` of meta-models/Muse-Glimmer-*-30B with this class works too.
- ``make_cache`` follows the model's own layers, as mlx-lm's Laguna and AFMoE do, not
  ``args.layer_types``: a pipeline stage keeps only its layers, and would otherwise give a
  full-attention layer a sliding window's rotating cache (and its last layer a cache entry
  it never fills).

Rounding against the reference (unchanged from mlx-lm)
------------------------------------------------------
- The zero-centred norms add one to their gain in the model's dtype (``1.0 + weight``, as
  mlx-lm's Gemma does); transformers adds it in float32.
- RoPE's tables are computed by ``nn.RoPE``; transformers casts cos/sin to the model dtype
  before rotating.
"""

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.muse_glimmer import Model as MlxLmModel
from mlx_lm.models.muse_glimmer import ModelArgs

__all__ = ["Model", "ModelArgs"]

# The vision tower, its adapter and its projection into the text model, as Meta's
# checkpoints name them (MuseGlimmerModel's children besides language_model).
_META_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)


class Model(MlxLmModel):
    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        text_only = {
            key: value
            for key, value in weights.items()
            if not key.startswith(_META_VISION_PREFIXES)
        }
        return super().sanitize(text_only)

    def make_cache(self) -> list[KVCache | RotatingKVCache]:
        return [
            RotatingKVCache(max_size=self.args.sliding_window, keep=0)
            if layer.self_attn.is_sliding
            else KVCache()
            for layer in self.layers
        ]
