"""A checkpoint of an architecture small enough to load in a moment: its `tiny_config`, random
weights, and a tokenizer of single characters.

It says nothing a real model would. What it has is the architecture's own code on every path
its config reaches, which is what a test of sharding needs: two ranks must give the numbers
one does, whatever the numbers are.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten, tree_map
from mlx_lm.utils import save_model
from tokenizers import Tokenizer, decoders, models

from exo.engine.drafters.architecture import DrafterArchitecture
from exo.engine.models.family import Architecture, Media
from exo.engine.models.registry import get_model_classes

# Printable ASCII, the newline and the tab, each a token of its own: every token decodes to a
# text no other does, so a token's text names it.
_CHARACTERS = [chr(code) for code in range(32, 127)] + ["\n", "\t"]
_UNKNOWN = "<|unknown|>"
_TURN_START = "<|im_start|>"
_TURN_END = "<|im_end|>"
_END_OF_SEQUENCE = "<|endoftext|>"
_VOCABULARY = [*_CHARACTERS, _UNKNOWN, _TURN_START, _TURN_END, _END_OF_SEQUENCE]
# The model's vocabulary stops one short of the tokenizer's: it has no logit for the end of
# sequence, so it cannot stop before max_tokens, and every answer is as long as was asked.
# It is even: a head that is split between two ranks along the vocabulary halves.
MODEL_VOCABULARY_SIZE = len(_VOCABULARY) - 1
assert MODEL_VOCABULARY_SIZE % 2 == 0

# Architectures mlx-lm runs only through its Metal kernels, with no other path, by
# model_type: without Metal they cannot run at all, so every test of them is skipped.
NEEDS_METAL = frozenset({"muse_spark"})


def tiny_marks(architecture: Architecture) -> list[pytest.MarkDecorator]:
    """The marks every test of the architecture's tiny checkpoint carries."""
    if architecture.model_type in NEEDS_METAL:
        return [
            pytest.mark.skipif(
                not mx.metal.is_available(),
                reason="mlx-lm runs the architecture only through its Metal kernels",
            )
        ]
    return []


_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    f"{_TURN_START}{{{{ message['role'] }}}}\n{{{{ message['content'] }}}}{_TURN_END}\n"
    "{% endfor %}"
    f"{{% if add_generation_prompt %}}{_TURN_START}assistant\n{{% endif %}}"
)


def _randomised(parameter: object) -> object:
    """The parameter with noise added, so that none is left as it was initialised: a gate at
    zero or a scale at one makes its path contribute nothing, and a fault in how that path is
    sharded would not show."""
    if not isinstance(parameter, mx.array) or not mx.issubdtype(
        parameter.dtype, mx.floating
    ):
        return parameter
    # About the size of a linear layer's own initialisation, by its fan-in
    scale = 0.1 if parameter.ndim < 2 else parameter.shape[-1] ** -0.5
    noise = mx.random.normal(parameter.shape, dtype=parameter.dtype)
    return parameter + scale * noise


def _write_tokenizer(directory: Path) -> None:
    vocabulary = {token: index for index, token in enumerate(_VOCABULARY)}
    # No merges: what is between two special tokens is split into its characters
    tokenizer = Tokenizer(
        models.BPE(vocab=vocabulary, merges=[], unk_token=_UNKNOWN, fuse_unk=True)
    )
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens([_UNKNOWN, _TURN_START, _TURN_END, _END_OF_SEQUENCE])
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": _UNKNOWN,
                "eos_token": _END_OF_SEQUENCE,
                "chat_template": _CHAT_TEMPLATE,
                "clean_up_tokenization_spaces": False,
            }
        )
    )


def tiny_checkpoint_config(architecture: Architecture) -> dict[str, Any]:
    """The config.json of the architecture's tiny checkpoint."""
    config: dict[str, Any] = {
        "model_type": architecture.model_type,
        "vocab_size": MODEL_VOCABULARY_SIZE,
        **architecture.tiny_config,
    }
    # A checkpoint that carries more than a text model keeps the text model's config, its
    # vocabulary's size with it, under text_config
    text_config = config.get("text_config")
    if isinstance(text_config, Mapping):
        config["text_config"] = {"vocab_size": MODEL_VOCABULARY_SIZE, **text_config}
    return config


def write_tiny_tower(media: Media, config: dict[str, Any], directory: Path) -> None:
    """Write the tower of a tiny checkpoint of this config, with random weights, into the
    directory: under `vision_tower.`, as MLX conversions have it, and with it the
    preprocessor_config.json. The same weights every time."""
    preprocessor = dict(media.tiny_preprocessor)
    mx.random.seed(1)
    tower = media.tower(config, preprocessor)
    tower.update(tree_map(_randomised, tower.parameters()))
    weights = {
        f"vision_tower.{name}": value
        for name, value in tree_flatten(tower.parameters())
    }
    mx.eval(weights)
    mx.save_safetensors(str(directory / "model-vision.safetensors"), weights)
    (directory / "preprocessor_config.json").write_text(json.dumps(preprocessor))


def write_tiny_model(config: dict[str, Any], directory: Path) -> None:
    """Write the text model of a tiny checkpoint of this config, with random weights, and
    the config, into the directory, which it makes. The same weights every time."""
    model_class, model_args_class = get_model_classes(config)
    # Before the model is made: its own initialisation is random too
    mx.random.seed(0)
    # nn.Module's own constructor takes nothing; every model's takes its args
    model = model_class(model_args_class.from_dict(config))  # type: ignore[call-arg]
    model.update(tree_map(_randomised, model.parameters()))
    mx.eval(model.parameters())

    directory.mkdir(parents=True)
    save_model(directory, model)
    (directory / "config.json").write_text(json.dumps(config, indent=2))


def write_tiny_checkpoint(architecture: Architecture, directory: Path) -> None:
    """Write the architecture's tiny checkpoint into the directory: config.json, weights and
    tokenizer, as `exo-lm DIRECTORY` loads them, and its tower if it takes images. The same
    weights every time."""
    config = tiny_checkpoint_config(architecture)
    write_tiny_model(config, directory)
    if architecture.media is not None:
        write_tiny_tower(architecture.media, config, directory)
    _write_tokenizer(directory)


def write_tiny_drafter(
    architecture: DrafterArchitecture, hidden_size: int, layers: int, directory: Path
) -> None:
    """Write the drafter architecture's tiny checkpoint for a model of this hidden size and
    number of layers into the directory: config.json and weights, as `exo-lm --drafter
    DIRECTORY` loads them. The same weights every time."""
    config = architecture.tiny_config(hidden_size, layers, MODEL_VOCABULARY_SIZE)
    mx.random.seed(1)
    drafter = architecture.build(config)
    drafter.update(tree_map(_randomised, drafter.parameters()))
    mx.eval(drafter.parameters())
    directory.mkdir(parents=True)
    mx.save_safetensors(
        str(directory / "model.safetensors"),
        dict(tree_flatten(drafter.parameters())),
    )
    (directory / "config.json").write_text(json.dumps(config, indent=2))
