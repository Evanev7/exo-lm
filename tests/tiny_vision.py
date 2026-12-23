"""A tiny checkpoint that takes images: Qwen3.5's or Qwen4's text model and the vision tower
they share, small, with random weights, a tokenizer of single characters and a chat
template that writes an image's placeholder. As tests/tiny.py's, it says nothing a real
model would; it has the code an image goes through, in a checkpoint that loads in a moment.
"""

import base64
import io
import json
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm.utils import save_model
from PIL import Image
from tokenizers import Tokenizer, decoders, models

from exo.engine.models.qwen3.vision import VisionArgs, VisionTower
from exo.engine.models.registry import get_model_classes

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

# Three Gated DeltaNet layers, then one of full attention, twice: both attention layers
# rotate by an image's positions. A head of 64 rotates 16 features, 8 frequencies, 3 of
# them by the row and 2 by the column.
TEXT_CONFIG: dict[str, Any] = {
    "vocab_size": MODEL_VOCABULARY_SIZE,
    "hidden_size": 32,
    "num_hidden_layers": 8,
    "full_attention_interval": 4,
    "intermediate_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [3, 3, 2],
        "partial_rotary_factor": 0.25,
        "rope_theta": 100.0,
        "rope_type": "default",
    },
}
# Patches of 4 pixels, merged two by two: a token is 8 pixels by 8. An image is resized to
# between 2 by 2 and 8 by 8 tokens' worth of pixels.
VISION_CONFIG: dict[str, Any] = {
    "deepstack_visual_indexes": [],
    "depth": 2,
    "hidden_size": 32,
    "in_channels": 3,
    "intermediate_size": 48,
    "model_type": "qwen3_5",
    "num_heads": 4,
    "num_position_embeddings": 25,
    "out_hidden_size": 32,
    "patch_size": 4,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}
PREPROCESSOR: dict[str, Any] = {
    "size": {"shortest_edge": 16 * 16, "longest_edge": 64 * 64},
    "patch_size": 4,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
}
CONFIG: dict[str, Any] = {
    "model_type": "qwen3_5",
    "image_token_id": IMAGE_TOKEN_ID,
    "text_config": TEXT_CONFIG,
    "vision_config": VISION_CONFIG,
}
VISION_ARGS = VisionArgs.from_config(CONFIG, PREPROCESSOR)
# Qwen4's text model with the same layers and rotary sections. Its sparse attention's indexer
# chooses 16 tokens, in blocks of 4: from a prompt's 20th token on, which is before the end
# of any image here. An n-gram embedding in each half, so that a split by pipeline has one in
# each stage. Eight indexer heads, so that few blocks tie at a score of zero
# (tests/test_qwen4_images.py).
QWEN4_CONFIG: dict[str, Any] = {
    **CONFIG,
    "model_type": "qwen4_moe",
    "text_config": {
        **TEXT_CONFIG,
        "num_attention_heads": 4,
        "output_gate_type": "sigmoid",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "hc_count": 4,
        "hc_lowrank": 8,
        "indexer_n_heads": 8,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 128,
        "ple_layer_ids": [2, 6],
        "eos_token_id": _VOCABULARY.index(_TURN_END),
    },
}
_CONFIGS = {"qwen3_5": CONFIG, "qwen4_moe": QWEN4_CONFIG}


def _randomised(parameter: object) -> object:
    """As tests/tiny.py's: no parameter is left as it was initialised."""
    if not isinstance(parameter, mx.array) or not mx.issubdtype(
        parameter.dtype, mx.floating
    ):
        return parameter
    scale = 0.1 if parameter.ndim < 2 else parameter.shape[-1] ** -0.5
    return parameter + scale * mx.random.normal(parameter.shape, dtype=parameter.dtype)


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


def _write_tower(directory: Path) -> None:
    """The tower's weights, the same every time, under `vision_tower.` as an MLX
    conversion has them."""
    mx.random.seed(1)
    vision = VisionTower(VISION_ARGS)
    vision.update(tree_map(_randomised, vision.parameters()))
    weights = {
        f"vision_tower.{name}": value
        for name, value in tree_flatten(vision.parameters())
    }
    mx.eval(weights)
    mx.save_safetensors(str(directory / "model-vision.safetensors"), weights)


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
    mx.random.seed(0)
    config = dict(_CONFIGS[model_type])
    model_class, model_args_class = get_model_classes(config)
    # nn.Module's own constructor takes nothing; every model's takes its args
    model = model_class(model_args_class.from_dict(config))  # type: ignore[call-arg]
    model.update(tree_map(_randomised, model.parameters()))
    mx.eval(model.parameters())
    directory.mkdir(parents=True)
    save_model(directory, model)
    if tower:
        _write_tower(directory)
    if text_only_configs:
        assert not tower
        del config["vision_config"]
    else:
        (directory / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    _write_tokenizer(directory)


def write_tiny_vision_tower(directory: Path) -> None:
    """Write the tower alone into the directory, as `--vision-weights DIRECTORY` takes
    it: the weights write_tiny_vision_checkpoint puts in a checkpoint, and the two
    configs."""
    directory.mkdir(parents=True)
    _write_tower(directory)
    (directory / "config.json").write_text(json.dumps(CONFIG, indent=2))
    (directory / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))


def picture(width: int, height: int, seed: int) -> Image.Image:
    """An image of noise."""
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return Image.fromarray(pixels, "RGB")


def data_url(image: Image.Image) -> str:
    data = io.BytesIO()
    image.save(data, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(data.getvalue()).decode()}"
