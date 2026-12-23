Reference code the tests hold exo-lm's ports against, copied byte for byte. Nothing here
is imported by `src/`, and nothing here is linted, formatted or type-checked: a file that
differs from its source is no longer the reference.

- `deepseek_v41/vision.py`, `deepseek_v41/image_processor.py`: `inference/vision.py` and
  `inference/image_processor.py` of https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
  at revision 314113f8a7dadb388215396ba5fbee2c610a04d6. MIT licence (`deepseek_v41/LICENSE`),
  Copyright (c) 2023 DeepSeek.
