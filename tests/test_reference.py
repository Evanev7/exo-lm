"""exo-lm scores prompts as an independent implementation of the same model does, running the
same weights (tests/reference.py compares the two, teacher-forced).

It runs under `-m reference`, and only with a reference named by the environment:

    EXO_LM_REFERENCE_URL        the reference server's root: http://HOST:PORT (/v1 may follow)
    EXO_LM_REFERENCE_MODEL      the model as the reference names it; its only one if unset
    EXO_LM_TEST_MODELS          the model exo-lm loads, as the server tests name it: one only
    EXO_LM_REFERENCE_MODE       auto (the default), prompt_logprobs or per_position
    EXO_LM_REFERENCE_EXTRA      a JSON object merged into every request to the reference
    EXO_LM_REFERENCE_REPORT     where the JSON report is written; a new file in /tmp if unset
    EXO_LM_REFERENCE_LENGTHS    the natural-text prompts' lengths, by comma: 512,2048,8192
    EXO_LM_REFERENCE_POSITIONS  positions asked of a prompt in per_position mode: 160
    EXO_LM_REFERENCE_API_KEY    a bearer token, for a reference that wants one
    EXO_LM_TEST_RANKS           exo-lm's ranks, on this machine: 1
    EXO_LM_TEST_SHARDING        how the model is split across them: tensor or pipeline

Both servers are sent token ids, which exo-lm's own tokenizer makes of the natural text, and
the random prompt's ids: what is compared is the two implementations, not two tokenizers. Each
server is also sent the start of the text as text, and what it read is held against those ids,
so that a string sent to either means what it means to the other.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

from exo.engine.utils_mlx import load_checkpoint_tokenizer
from exo.types.model import read_config, resolve_model
from tests.reference import (
    TOKENISATION_CHECK_CHARACTERS,
    Endpoint,
    ReferenceConfig,
    check_tokenisation,
    compare,
    failing_positions,
    model_vocabulary_size,
    natural_prompts,
    natural_text,
    ordinary_token_ids,
    random_prompt,
    served_model,
)
from tests.server import ExoServer, models_under_test

pytestmark = [
    pytest.mark.reference,
    pytest.mark.skipif(
        not ReferenceConfig.is_configured(),
        reason="no reference: EXO_LM_REFERENCE_URL is not set",
    ),
]

# Provisional, until real runs say how far two implementations of a model are apart: the
# share of a natural-text prompt's positions, near ties left out, where both servers' likeliest
# next token is the same. The random prompt is held to nothing: on noise a model's guesses
# are flat, and rounding picks among them.
MIN_NATURAL_TOP1_AGREEMENT = 0.95
# A large model's load, sharded or not
STARTUP_TIMEOUT = 1800
# An 8k-token prompt of a large model, scored at every position
EXO_REQUEST_TIMEOUT = 600


def test_exo_lm_scores_prompts_as_the_reference_does(
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = ReferenceConfig.from_environment()
    models = models_under_test()
    assert len(models) == 1, (
        f"the reference serves one model; EXO_LM_TEST_MODELS is {models}"
    )
    [model] = models
    _, model_path = resolve_model(model)
    tokenizer = load_checkpoint_tokenizer(model_path)
    text = natural_text()
    # As exo-lm and vLLM tokenize a completion's text: with the tokenizer's own BOS
    encoded = tokenizer.encode(text, add_special_tokens=True)
    vocabulary = ordinary_token_ids(
        tokenizer, model_vocabulary_size(read_config(model_path))
    )
    prefix = tokenizer.encode("", add_special_tokens=True)
    prompts = [
        *natural_prompts(encoded, config.lengths),
        random_prompt(vocabulary, prefix=prefix),
    ]
    check_text = text[:TOKENISATION_CHECK_CHARACTERS]
    check_ids = tokenizer.encode(check_text, add_special_tokens=True)

    with (
        config.client() as client,
        ExoServer(
            model,
            ranks=config.ranks,
            sharding=config.sharding,
            startup_timeout=STARTUP_TIMEOUT,
        ) as server,
    ):
        server.client.timeout = EXO_REQUEST_TIMEOUT
        reference = Endpoint(client, config.model or served_model(client), config.extra)
        exo = Endpoint(server.client, server.model)
        report = compare(
            exo,
            reference,
            prompts,
            mode=config.mode,
            max_positions=config.max_positions,
        )
        report.tokenisation = [
            check_tokenisation(
                exo, "exo-lm", check_text, check_ids, prompt_logprobs=True
            ),
            check_tokenisation(
                reference,
                "reference",
                check_text,
                check_ids,
                prompt_logprobs=report.mode == "prompt_logprobs",
            ),
        ]
    report.config = {
        **config.describe(),
        "exo_model": model,
        "reference_model": reference.model,
    }
    path = config.report
    if path is None:
        descriptor, name = tempfile.mkstemp(
            prefix="exo-lm-reference-", suffix=".json", dir="/tmp"
        )
        os.close(descriptor)
        path = Path(name)
    report.write(path)
    with capsys.disabled():
        sys.stdout.write(f"\n{report.table()}\nreport: {path}\n")

    for check in report.tokenisation:
        assert check.matches, check
    for result in report.prompts:
        if result.prompt.kind != "natural":
            continue
        summary = result.summary()
        assert (
            summary["top1_agreement_excluding_near_ties"] >= MIN_NATURAL_TOP1_AGREEMENT
        ), (result.prompt.name, summary, list(failing_positions(result))[:10])
