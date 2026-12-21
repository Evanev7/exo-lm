"""Which model ids are Hy4-flash checkpoints. Pure Python (no MLX)."""

import re

# Hy4-flash, Hy4-flash-FP8, Hy4-flash-base, and conversions named after them
# (Hy4-flash-MLX-4bit, Hy4-Flash-Uncensored-MLX-8bit, Hy4_flash-..., ...)
_HY4_FLASH = re.compile(r"^hy4[-_]flash(?:$|[-_.])")


def is_hy4_flash_model_id(model_id: str) -> bool:
    """Repositories named ``Hy4-flash`` or ``Hy4-flash-...`` (any case, ``-`` or ``_``), not
    Hy4 itself or Hy4-preview (``hy_v4_vl``, another architecture) nor Hy3."""
    name = model_id.rstrip("/").rsplit("/", 1)[-1].lower()
    return _HY4_FLASH.match(name) is not None
