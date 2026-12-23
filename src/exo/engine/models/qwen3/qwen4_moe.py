"""Qwen4-35B-A3B (config model_type ``qwen4_moe``, text_config ``qwen4_moe_text``):
qwen4_exp.py's text model under its own class. Its vision tower is vision.py's.

Hugging Face transformers 5.27.1's ``qwen4_moe`` is a subclass of its ``qwen4_exp``: every
module is the same (modeling_qwen4_moe.py differs from modeling_qwen4_exp.py, definition by
definition, only in ``_keys_to_ignore_on_load_unexpected``). The configs differ in their
defaults (QSA on by default, MTP layer types), which the released config.json sets anyway.
The checkpoints differ in size (hidden 2048, 40 layers, 256 experts of which 8 are routed,
an n-gram table of 16 heads of about 1e7 rows each, padded to a multiple of 512), all read
from the config; its n-gram hash buffers match the ones qwen4_exp.py derives
(Qwen/Qwen4-35B-A3B at c93e56b, and mlx-community/Qwen4-35B-A3B-oQ4e-mtp).

The class is its own so that the architecture registers apart from Qwen3.8-Flash-Next's
(the registry keys architectures by class).
"""

from exo.engine.models.qwen3.qwen4_exp import Model as Qwen4ExpModel
from exo.engine.models.qwen3.qwen4_exp import ModelArgs


class Model(Qwen4ExpModel):
    pass


__all__ = ["Model", "ModelArgs"]
