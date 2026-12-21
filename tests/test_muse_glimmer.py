"""Muse Glimmer's checkpoints load as text models: Meta's own and the MLX conversions name
the text model's weights differently and carry a vision tower that exo drops
(exo.engine.models.muse_spark.glimmer). The names are those of the checkpoints'
model.safetensors.index.json."""

from typing import Any

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from exo.engine.models.muse_spark.family import FAMILY
from exo.engine.models.muse_spark.glimmer import Model, ModelArgs
from tests.tiny import MODEL_VOCABULARY_SIZE

# A few of each checkpoint's vision weights, as its index names them
_META_VISION = (
    "model.vision_tower.layers.0.self_attn.qkv_proj.weight",
    "model.vision_tower.patch_embedder.proj.weight",
    "model.vision_adapter.fc1.weight",
    "model.vision_adapter.fc2.weight",
    "model.vision_projection.weight",
)
_MLX_COMMUNITY_VISION = (
    "vision_tower.layers.0.self_attn.qkv_proj.weight",
    "vision_tower.ln_post.weight",
    "vision_adapter.fc1.weight",
    "vision_adapter.fc1.scales",
    "vision_projection.weight",
)


def _tiny_model() -> Model:
    (architecture,) = (
        a for a in FAMILY.architectures if a.model_type == "muse_glimmer"
    )
    config: dict[str, Any] = {
        "model_type": "muse_glimmer",
        "vocab_size": MODEL_VOCABULARY_SIZE,
        **architecture.tiny_config,
    }
    return Model(ModelArgs.from_dict(config))


def _meta_name(name: str) -> str:
    """meta-models/Muse-Glimmer-30B and -1.5-30B: MuseGlimmerForConditionalGeneration's."""
    if name.startswith("model."):
        return "model.language_model." + name.removeprefix("model.")
    return name


def _mlx_community_name(name: str) -> str:
    """mlx-community/Muse-Glimmer-30B-4bit, -1.5-30B-MLX-4bit and -1.5-30B-oQ4e."""
    return "language_model." + name


@pytest.mark.parametrize(
    ("rename", "vision"),
    [(_meta_name, _META_VISION), (_mlx_community_name, _MLX_COMMUNITY_VISION)],
    ids=["meta", "mlx-community"],
)
def test_a_checkpoints_text_model_loads_and_its_vision_tower_is_dropped(
    rename: Any, vision: tuple[str, ...]
) -> None:
    model = _tiny_model()
    parameters: dict[str, mx.array] = dict(tree_flatten(model.parameters()))
    checkpoint = {rename(name): value for name, value in parameters.items()}
    checkpoint.update({name: mx.zeros((2, 2)) for name in vision})

    sanitized = model.sanitize(checkpoint)

    assert sorted(sanitized) == sorted(parameters)
    model.load_weights(list(sanitized.items()), strict=True)
