"""Which family a checkpoint is of: the one of its config.json's top-level model_type, whatever
the checkpoint is called.

The fixtures (tests/fixtures, written by scripts/fixtures.py) are real repos' config.json
files; the traps are checkpoints whose directory names say one thing and whose config says
another, as distills, fine-tunes and local copies do.
"""

import json
from pathlib import Path

import pytest
from mlx import nn

from exo.engine.models.deepseek_v3.family import FAMILY as DEEPSEEK_V3
from exo.engine.models.kimi.family import FAMILY as KIMI
from exo.engine.models.qwen3.family import FAMILY as QWEN3
from exo.engine.models.registry import (
    added_eos_tokens,
    architecture_for_model,
    checkpoint_model_type,
    eos_rule_token_ids,
    family_for_checkpoint,
    identify,
    tokenizer_loader_for,
)
from exo.engine.utils_mlx import load_checkpoint_tokenizer, load_model_checked
from exo.types.common import ModelId
from tests.tiny import _write_tokenizer, write_tiny_checkpoint

FIXTURES = Path(__file__).parent / "fixtures"

# Each fixture's family, by its directory under tests/fixtures: the spec.
EXPECTED_FAMILY: dict[str, str] = {
    "MiniMaxAI__MiniMax-M3": "minimax",
    "MiniMaxAI__MiniMax-M3.1-Flash": "minimax",
    "Qwen__Qwen3.5-35B-A3B": "qwen3",
    "Qwen__Qwen3.6-35B-A3B": "qwen3",
    "Qwen__Qwen3.8-Flash-Next": "qwen3",
    "Qwen__Qwen4-35B-A3B": "qwen3",
    "TensorFold__Qwen3.8-Flash-Next-MLX-4bit": "qwen3",
    "XiaomiMiMo__MiMo-V2.6-Flash-RL": "mimo",
    "meta-models__Muse-Glimmer-1.5-30B": "muse_spark",
    "meta-models__Muse-Glimmer-30B": "muse_spark",
    "mistralai__Mistral-Large-4-1T-A52B": "mistral_large4",
    "mlx-community__Meta-Llama-3.1-8B-Instruct-4bit": "llama",
    "mlx-community__MiMo-V2.6-Flash-RL-mxfp4-q8": "mimo",
    "mlx-community__Mistral-Large-4-1T-A52B-Text-4bit": "mistral_large4",
    "mlx-community__Muse-Glimmer-1.5-30B-MLX-4bit": "muse_spark",
    "mlx-community__Muse-Spark-Open-816B-A42B-4bit": "muse_spark",
    "mlx-community__NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp": "mistral_large5",
    "mlx-community__Qwen3.8-Flash-Next-OptiQ-2bit": "qwen3",
    "mlx-community__Qwen4-35B-A3B-4bit": "qwen3",
    "mlx-community__Qwen4-35B-A3B-8bit": "qwen3",
    "mlx-community__Qwen4-35B-A3B-oQ4e-mtp": "qwen3",
    "moonshotai__Kimi-K2.5": "kimi",
    "moonshotai__Kimi-K3": "kimi",
    "moonshotai__Kimi-K3.1-Pro": "kimi",
    "nace-ai__Hy4-flash-MLX-4bit": "hy_v4",
    "openai__gpt-oss-20b": "gpt_oss",
    "tencent__Hy3": "hy_v3",
    "tencent__Hy4-flash": "hy_v4",
    "thinkingmachines__Inkling": "inkling",
    "zai-org__GLM-5.2": "glm",
    "zai-org__GLM-5.3": "glm",
    "zai-org__GLM-5.3-Flash": "glm",
}


def test_every_fixture_has_an_expected_family() -> None:
    on_disk = {path.parent.name for path in FIXTURES.glob("*/config.json")}
    assert on_disk == set(EXPECTED_FAMILY)


@pytest.mark.parametrize(("directory", "family"), sorted(EXPECTED_FAMILY.items()))
def test_a_fixture_is_of_its_model_types_family(directory: str, family: str) -> None:
    found = family_for_checkpoint(FIXTURES / directory)
    assert found is not None and found.name == family


def test_qwen4s_tokenizer_loader_is_for_qwen4s_model_type_alone() -> None:
    """Qwen4's tokenizer (never its remote-code one) for Qwen4, and not for Qwen3.8,
    whose checkpoints are of the same family."""
    for directory in EXPECTED_FAMILY:
        path = FIXTURES / directory
        model_type = checkpoint_model_type(path)
        loader = tokenizer_loader_for(family_for_checkpoint(path), model_type, path)
        is_qwen4s = loader is not None and loader is QWEN3.tokenizer_loader
        assert is_qwen4s == (model_type == "qwen4_moe"), directory


def test_a_distill_named_after_its_teacher_is_of_its_own_family(
    tmp_path: Path,
) -> None:
    """A Qwen3 checkpoint in a directory named after Kimi K3: Qwen's, and none of Kimi's
    rules (its tokenizer loader, its K3 EOS token, its thinking_effort hook)."""
    architecture = next(a for a in QWEN3.architectures if a.model_type == "qwen3")
    directory = tmp_path / "Qwen3-8B-Kimi-K3-Distill"
    write_tiny_checkpoint(architecture, directory)

    family = family_for_checkpoint(directory)
    assert family is QWEN3
    assert tokenizer_loader_for(family, "qwen3", directory) is None
    assert added_eos_tokens(family, "qwen3") == ()
    tokenizer = load_checkpoint_tokenizer(directory)
    # The tiny tokenizer's own end of sequence alone
    assert tokenizer.eos_token_ids == {tokenizer.eos_token_id}

    served = identify(
        family,
        load_model_checked(directory),
        tokenizer,
        model_type="qwen3",
        model_id=ModelId(directory.name),
    )
    assert served.architecture is architecture
    assert served.template_kwargs_hooks == ()
    assert served.reasoning_effort_hook is None
    assert served.prompt_encoder is None


def test_kimi_k2_is_kimis_with_deepseeks_architecture(tmp_path: Path) -> None:
    """kimi_k2 is Kimi's model_type (its tokenizer and EOS token), and mlx-lm loads it as
    DeepSeek V3, whose architecture shards it."""
    deepseek_v3 = next(
        a for a in DEEPSEEK_V3.architectures if a.model_type == "deepseek_v3"
    )
    directory = tmp_path / "checkpoint"
    write_tiny_checkpoint(deepseek_v3, directory)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps({**config, "model_type": "kimi_k2"}))

    family = family_for_checkpoint(directory)
    assert family is KIMI
    assert eos_rule_token_ids(family, "kimi_k2") == (163586,)
    # The tiny checkpoint has a Hugging Face tokenizer: it loads as any other
    assert tokenizer_loader_for(family, "kimi_k2", directory) is None
    (directory / "tokenization_kimi.py").touch()
    assert tokenizer_loader_for(family, "kimi_k2", directory) is KIMI.tokenizer_loader

    model = load_model_checked(directory)
    assert architecture_for_model(model) is deepseek_v3


def test_a_checkpoints_own_model_code_is_never_run(tmp_path: Path) -> None:
    """A checkpoint whose config.json names a module of its own (model_file, which mlx-lm
    imports and runs: nace-ai's Hy4 conversion ships hy_v4_flash.py) is built by its
    family's classes, as every other is. Its module is not imported."""
    qwen3 = next(a for a in QWEN3.architectures if a.model_type == "qwen3")
    directory = tmp_path / "checkpoint"
    write_tiny_checkpoint(qwen3, directory)
    (directory / "own_model.py").write_text(
        'raise RuntimeError("the checkpoint\'s own code ran")\n'
    )
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps({**config, "model_file": "own_model.py"}))

    model = load_model_checked(directory)
    assert architecture_for_model(model) is qwen3


def test_an_unknown_model_type_is_of_no_family(tmp_path: Path) -> None:
    """A Mixtral fine-tune named after Mistral 5 is not Mistral 5's: mixtral is no
    family's model_type, so it gets none of a family's rules."""
    directory = tmp_path / "Mistral-5-from-Mixtral-8x7B"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"model_type": "mixtral"}))
    _write_tokenizer(directory)

    family = family_for_checkpoint(directory)
    assert family is None
    assert eos_rule_token_ids(family, "mixtral") == ()
    assert added_eos_tokens(family, "mixtral") == ()
    assert tokenizer_loader_for(family, "mixtral", directory) is None

    served = identify(
        family,
        nn.Module(),
        load_checkpoint_tokenizer(directory),
        model_type="mixtral",
        model_id=ModelId(directory.name),
    )
    assert served.prompt_encoder is None
    assert served.reasoning_effort_hook is None
    assert served.template_kwargs_hooks == ()
    assert served.template_messages_hooks == ()
