"""The tiny checkpoints that take images (tests/tiny.py) as a server is asked about images:
with a tokenizer that has an image's placeholder, a chat template that writes it, and room
for a long prompt. And the images they are asked about."""

import base64
import io
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from tokenizers import Tokenizer, decoders, models

from exo.engine.models.family import Media
from exo.engine.models.qwen3.family import FAMILY
from tests.tiny import tiny_checkpoint_config, write_tiny_model, write_tiny_tower

_CHARACTERS = [chr(code) for code in range(32, 127)] + ["\n", "\t"]
VISION_START = "<|vision_start|>"
IMAGE_PAD = "<|image_pad|>"
VISION_END = "<|vision_end|>"
_VIDEO_PAD = "<|video_pad|>"
_UNKNOWN = "<|unknown|>"
_TURN_START = "<|im_start|>"
_TURN_END = "<|im_end|>"
_END_OF_SEQUENCE = "<|endoftext|>"
_SPECIAL = [
    VISION_START,
    IMAGE_PAD,
    VISION_END,
    _VIDEO_PAD,
    _UNKNOWN,
    _TURN_START,
    _TURN_END,
    _END_OF_SEQUENCE,
]
_VOCABULARY = [*_CHARACTERS, *_SPECIAL]
IMAGE_TOKEN_ID = _VOCABULARY.index(IMAGE_PAD)
# One short of the tokenizer's, as tests/tiny.py's: the model cannot end a turn, so every
# answer is as long as was asked. Even, for a head split between two ranks.
MODEL_VOCABULARY_SIZE = len(_VOCABULARY) - 1
assert MODEL_VOCABULARY_SIZE % 2 == 0

# A message's content is text, or parts of which an image is written as its placeholder,
# as Qwen's own template writes it
_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    f"{_TURN_START}{{{{ message['role'] }}}}\n"
    "{% if message['content'] is string %}{{ message['content'] }}"
    "{% else %}{% for part in message['content'] %}"
    "{% if part['type'] in ('image', 'image_url') %}"
    f"{VISION_START}{IMAGE_PAD}{VISION_END}"
    "{% else %}{{ part['text'] }}{% endif %}"
    "{% endfor %}{% endif %}"
    f"{_TURN_END}\n"
    "{% endfor %}"
    f"{{% if add_generation_prompt %}}{_TURN_START}assistant\n{{% endif %}}"
)


def _write_tokenizer(directory: Path) -> None:
    vocabulary = {token: index for index, token in enumerate(_VOCABULARY)}
    tokenizer = Tokenizer(
        models.BPE(vocab=vocabulary, merges=[], unk_token=_UNKNOWN, fuse_unk=True)
    )
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens(_SPECIAL)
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


def _of(model_type: str) -> tuple[Media, dict[str, Any]]:
    """How the architecture takes images, and its tiny checkpoint's config.json for the
    vocabulary here."""
    architecture = next(
        architecture
        for architecture in FAMILY.architectures
        if architecture.model_type == model_type
    )
    assert architecture.media is not None
    config = tiny_checkpoint_config(architecture)
    text_config = {
        **config["text_config"],
        "vocab_size": MODEL_VOCABULARY_SIZE,
        "max_position_embeddings": 4096,
        # Its layers twice, so that each half of a split by pipeline has one of full
        # attention. On a rank with none, or with nothing else, the prefix cache goes wrong
        # from the second prompt on, images or not: exo.engine.caches.prefix takes how many tokens
        # an entry holds, and where it can be cut back to, from the rank's own layers, so
        # the ranks start the prompt from different places.
        "num_hidden_layers": 8,
    }
    # As full_attention_interval has them, for as many layers as there are
    text_config.pop("layer_types", None)
    if "eos_token_id" in text_config:
        text_config["eos_token_id"] = _VOCABULARY.index(_TURN_END)
    if "ple_layer_ids" in text_config:
        # An n-gram embedding in each half
        text_config["ple_layer_ids"] = [2, 6]
    return architecture.media, {
        **config,
        "vocab_size": MODEL_VOCABULARY_SIZE,
        "image_token_id": IMAGE_TOKEN_ID,
        "text_config": text_config,
    }


def write_tiny_vision_checkpoint(
    directory: Path,
    *,
    model_type: Literal["qwen3_5", "qwen4_moe"] = "qwen3_5",
    tower: bool = True,
    text_only_configs: bool = False,
) -> None:
    """Write the checkpoint into the directory, as `exo-lm DIRECTORY` loads it: the text
    model's weights, the tower's beside them, both configs and the tokenizer. The same
    weights every time. Without `tower`, the conversion that left it out: the configs say
    it takes images, and no file has the tower. With `text_only_configs` as well, the
    conversion that left out everything of it: no vision_config, no
    preprocessor_config.json."""
    media, config = _of(model_type)
    if text_only_configs:
        assert not tower
        del config["vision_config"]
    write_tiny_model(config, directory)
    if tower:
        write_tiny_tower(media, config, directory)
    elif not text_only_configs:
        (directory / "preprocessor_config.json").write_text(
            json.dumps(media.tiny_preprocessor)
        )
    _write_tokenizer(directory)


def write_tiny_vision_tower(directory: Path) -> None:
    """Write the tower alone into the directory, as `--vision-weights DIRECTORY` takes
    it: the weights write_tiny_vision_checkpoint puts in a checkpoint, and the two
    configs."""
    media, config = _of("qwen3_5")
    directory.mkdir(parents=True)
    write_tiny_tower(media, config, directory)
    (directory / "config.json").write_text(json.dumps(config, indent=2))


def picture(width: int, height: int, seed: int) -> Image.Image:
    """An image of noise."""
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return Image.fromarray(pixels, "RGB")


def data_url(image: Image.Image) -> str:
    data = io.BytesIO()
    image.save(data, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(data.getvalue()).decode()}"
