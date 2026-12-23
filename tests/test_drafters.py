"""Every kind of drafter exo loads (exo.engine.drafters.registry), as its tiny checkpoint,
for every architecture's tiny checkpoint: a sequence drafted for gets the tokens it gets
alone. The drafters' weights are random, so the model refuses nearly every draft: what this
checks is that a drafter loads for the model, from the parts the model's architecture
offers (exo.engine.models.taps), reads the model's passes, and leaves the model's answer
alone. tests/test_drafting.py checks the drafts that stand.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from exo.engine.caches.prefix import KVPrefixCache, make_kv_cache
from exo.engine.drafters.architecture import DrafterArchitecture
from exo.engine.drafters.dflash import DFLASH, DFLASH2, DSPARK, DFlashArgs
from exo.engine.drafters.drafter import DraftBatch, Drafter, DraftPrompt
from exo.engine.drafters.registry import (
    DRAFTER_ARCHITECTURES,
    UnknownDrafterError,
    load_drafter,
)
from exo.engine.generator.batch_generate import (
    ExoBatchGenerator,
    clamp_rotating_caches,
)
from exo.engine.generator.decode_batch import DecodeBatch
from exo.engine.images import decode_image
from exo.engine.media import RequestMedia
from exo.engine.models.family import Architecture
from exo.engine.models.registry import FAMILIES, family_for_model_type, identify
from exo.engine.models.taps import (
    EMBEDDING,
    HEAD,
    LAYERS,
    LayerOutputs,
    TapRefusedError,
    tapped,
)
from exo.engine.types import KVCacheType, Model
from exo.engine.utils_mlx import (
    load_checkpoint_tokenizer,
    load_model_checked,
    run_post_load,
)
from exo.types.common import ModelId
from exo.types.text_generation import ImageUrl, TextGenerationTaskParams
from tests.asking import chat_request, completion_request, ok
from tests.batching import device_tolerance, random_rows
from tests.server import ExoServer, free_port
from tests.test_batching import _alone, _architectures, _greedy
from tests.tiny import (
    MODEL_VOCABULARY_SIZE,
    write_tiny_checkpoint,
    write_tiny_drafter,
)
from tests.tiny_vision import data_url, picture

# (prompt length, max_tokens): on either side of the tiny checkpoints' thresholds
REQUESTS = [(30, 24), (58, 12)]


def _load_model(architecture: Architecture, directory: Path) -> Model:
    write_tiny_checkpoint(architecture, directory)
    loaded = load_model_checked(directory)
    mx.eval(loaded.parameters())
    run_post_load(loaded, directory)
    return cast(Model, loaded)


def _architecture(model_type: str) -> Architecture:
    return next(
        architecture
        for family in FAMILIES
        for architecture in family.architectures
        if architecture.model_type == model_type
    )


def _shape(model: Model, architecture: Architecture) -> tuple[int, int]:
    """The model's hidden size and how many layers it has, as its taps have them"""
    parts = tapped(model, architecture.taps, (EMBEDDING, LAYERS))
    return int(parts[EMBEDDING](mx.array([0])).shape[-1]), len(parts[LAYERS])


@pytest.fixture(scope="module", params=_architectures())
def architecture(request: pytest.FixtureRequest) -> Architecture:
    return cast(Architecture, request.param)


@pytest.fixture(params=DRAFTER_ARCHITECTURES, ids=lambda a: a.name)
def drafter_architecture(request: pytest.FixtureRequest) -> DrafterArchitecture:
    return cast(DrafterArchitecture, request.param)


def test_an_architectures_taps_are_what_their_names_say(
    architecture: Architecture, tmp_path: Path
) -> None:
    """What an architecture offers a drafter, where it offers anything: the embedding is the
    model's, a module that gives a hidden state for each token; the head reads the model's
    logits' shape off them; and the layers are the modules the model's own pass runs, each
    leaving one hidden state for each token."""
    if not architecture.taps:
        pytest.skip("the architecture offers a drafter nothing")
    model = _load_model(architecture, tmp_path / "model")
    parts = tapped(model, architecture.taps, (EMBEDDING, HEAD, LAYERS))
    assert isinstance(parts[EMBEDDING], nn.Module)
    tokens = mx.array([[5, 6, 7]])
    embedded = parts[EMBEDDING](tokens)
    hidden_size = embedded.shape[-1]
    assert embedded.shape == (1, 3, hidden_size)
    assert parts[HEAD](embedded).shape == model(tokens, cache=None).shape

    layers = parts[LAYERS]
    assert all(isinstance(layer, nn.Module) for layer in layers)
    outputs = LayerOutputs(layers, (len(layers) - 1, 0))
    mx.eval(model(tokens, cache=None))
    # The model's pass ran the layers of this list: both were reached
    hidden = outputs.last()
    assert hidden.shape == (1, 3, 2, hidden_size)
    # Two layers' outputs, not one twice
    assert mx.abs(hidden[:, :, 0] - hidden[:, :, 1]).max().item() > 0

    with pytest.raises(TapRefusedError, match="layers"):
        LayerOutputs(layers, (len(layers),))
    with pytest.raises(TapRefusedError, match="doesn't offer"):
        tapped(model, architecture.taps, ("no such part",))


def _prefilled(
    model: Model, hidden_states: LayerOutputs, prompt: list[int]
) -> tuple[KVCacheType, DraftPrompt]:
    """The request's cache and what its drafter is shown, as exo's generator makes them: the
    cache holds the prompt but for its last two tokens."""
    cache = make_kv_cache(model)
    hidden_states.record(None)
    mx.eval(model(mx.array([prompt[:-2]]), cache=cache))
    hidden, skipped = hidden_states.recorded()
    assert hidden is not None and skipped == 0
    clamp_rotating_caches(cache)
    return cache, DraftPrompt(0, prompt[:-2], hidden[0])


def test_sequences_drafted_for_get_their_own_tokens(
    architecture: Architecture,
    drafter_architecture: DrafterArchitecture,
    tmp_path: Path,
) -> None:
    model = _load_model(architecture, tmp_path / "model")
    if not architecture.taps:
        # No drafter is loaded for it, and the refusal says why
        write_tiny_drafter(drafter_architecture, 32, 4, tmp_path / "drafter")
        with pytest.raises(TapRefusedError, match="offers: nothing"):
            load_drafter(tmp_path / "drafter", model, architecture)
        return
    prompts = [
        row.tokens
        for row in random_rows(
            MODEL_VOCABULARY_SIZE, [(length, 0, 0) for length, _ in REQUESTS]
        )
    ]
    expected = [
        _alone(model, prompt, max_tokens)
        for prompt, (_, max_tokens) in zip(prompts, REQUESTS, strict=True)
    ]
    write_tiny_drafter(
        drafter_architecture, *_shape(model, architecture), tmp_path / "drafter"
    )
    drafter, hidden_states = load_drafter(tmp_path / "drafter", model, architecture)
    assert hidden_states is not None

    # Each alone, then the two together
    for together in ([0], [1], [0, 1]):
        batch = DecodeBatch(
            model,
            frozenset(),
            drafter.batch(),
            drafter.draft_tokens,
            hidden_states=hidden_states,
        )
        generated: dict[int, list[int]] = {}
        for at in together:
            cache, draft_prompt = _prefilled(model, hidden_states, prompts[at])
            max_tokens = REQUESTS[at][1]
            last = prompts[at][-2:]
            uid = batch.add(last, cache, _greedy, [], max_tokens, None, draft_prompt)
            generated[uid] = []
        while len(batch):
            for step in batch.step(want_top_k=False):
                generated[step.uid].append(step.token)
        assert list(generated.values()) == [expected[at] for at in together]


def _loaded(
    kind: DrafterArchitecture, model_type: str, directory: Path
) -> tuple[Model, Drafter, LayerOutputs]:
    """A tiny model of the type, with a tiny drafter of the kind loaded for it"""
    architecture = _architecture(model_type)
    model = _load_model(architecture, directory / "model")
    write_tiny_drafter(kind, *_shape(model, architecture), directory / "drafter")
    drafter, hidden_states = load_drafter(directory / "drafter", model, architecture)
    assert hidden_states is not None
    return model, drafter, hidden_states


def _hidden(model: Model, hidden_states: LayerOutputs, tokens: list[int]) -> mx.array:
    """What the layers the drafter reads leave in one pass of the model over the tokens,
    [tokens, layers, hidden]"""
    mx.eval(model(mx.array([tokens]), cache=make_kv_cache(model)))
    hidden = hidden_states.last()[0]
    mx.eval(hidden)
    return hidden


def _drafts_after(drafter: Drafter, prompt: DraftPrompt) -> list[int]:
    """What it drafts after token 7, for a sequence alone with this prompt"""
    batch = drafter.batch()
    batch.add(prompt)
    [drafts] = batch.draft([7], 4)
    assert len(drafts) == 4
    return drafts


@pytest.mark.parametrize("kind", [DFLASH, DFLASH2, DSPARK], ids=lambda a: a.name)
def test_a_drafter_drafts_the_same_however_it_was_shown_the_tokens(
    kind: DrafterArchitecture, tmp_path: Path
) -> None:
    """Rows shown their tokens a few at a time, of passes some of whose tokens are not
    theirs, beside others that join, leave and take another number of tokens each time, draft
    what a sequence alone does that was shown them all at once: what a layer keeps of the
    tokens is where they are, and whose."""
    model, drafter, hidden_states = _loaded(kind, "qwen3", tmp_path)
    shapes = [(40, 0, 0), (33, 0, 0), (21, 0, 0)]
    sequences = [row.tokens for row in random_rows(MODEL_VOCABULARY_SIZE, shapes)]
    hidden = [_hidden(model, hidden_states, tokens) for tokens in sequences]

    def prompt_of(of: int, end: int) -> DraftPrompt:
        return DraftPrompt(0, sequences[of][:end], hidden[of][:end] if end else None)

    batch = drafter.batch()
    # (the sequences in the batch, how many of its tokens each has been shown)
    rows, at = [0, 1], [1, 9]
    for of, end in zip(rows, at, strict=True):
        batch.add(prompt_of(of, end))
    width = 5
    for step, counts in enumerate(
        [[5, 1], [1, 1], [2, 5], [4, 3, 1], [1, 5, 2], [5, 2]]
    ):
        if step == 3:
            # It has been shown nothing yet
            rows, at = [*rows, 2], [*at, 0]
            batch.add(prompt_of(2, 0))
        if step == 5:
            batch.filter([2, 0])
            rows, at = [2, 0], [at[2], at[0]]
        tokens: list[list[int]] = []
        states: list[mx.array] = []
        for of, start, count in zip(rows, at, counts, strict=True):
            own = hidden[of][start : start + count]
            tokens.append(
                [*sequences[of][start : start + count], *[3] * (width - count)]
            )
            # A refused token leaves hidden states too: others
            states.append(
                mx.concatenate([own, mx.ones((width - count, *own.shape[1:]))])
            )
        batch.observe(tokens, mx.stack(states), counts)
        at = [start + count for start, count in zip(at, counts, strict=True)]
        assert batch.draft([7] * len(rows), 4) == [
            _drafts_after(drafter, prompt_of(of, end))
            for of, end in zip(rows, at, strict=True)
        ], f"step {step}"


@pytest.mark.parametrize("kind", [DFLASH2, DSPARK], ids=lambda a: a.name)
def test_a_drafter_with_a_window_needs_only_the_tokens_in_it(
    kind: DrafterArchitecture, tmp_path: Path
) -> None:
    """A drafter whose layers all slide drafts from the last tokens alone: a sequence that
    was not shown the tokens before them is drafted the same, and one shown fewer is not."""
    model, drafter, hidden_states = _loaded(kind, "qwen3", tmp_path)
    seen = drafter.history
    assert seen is not None
    tokens = random_rows(MODEL_VOCABULARY_SIZE, [(40, 0, 0)])[0].tokens
    hidden = _hidden(model, hidden_states, tokens)

    def last(count: int) -> list[int]:
        return _drafts_after(
            drafter, DraftPrompt(40 - count, tokens[-count:], hidden[-count:])
        )

    assert last(40) == last(seen)
    # Half of them: one token fewer moves the first position's logits alone, and a tiny
    # drafter's likeliest token can survive that
    assert last(40) != last(seen // 2)


def test_a_checkpoint_that_is_no_drafter_is_refused(tmp_path: Path) -> None:
    architecture = _architecture("qwen3")
    model = _load_model(architecture, tmp_path / "model")
    with pytest.raises(UnknownDrafterError):
        load_drafter(tmp_path / "model", model, architecture)


def test_a_drafter_made_for_another_model_is_refused(tmp_path: Path) -> None:
    """A drafter of another hidden size, or that reads layers the model lacks"""
    architecture = _architecture("qwen3")
    model = _load_model(architecture, tmp_path / "model")
    hidden_size, layers = _shape(model, architecture)
    write_tiny_drafter(DFLASH2, 2 * hidden_size, layers, tmp_path / "wider")
    with pytest.raises(ValueError, match="hidden size"):
        load_drafter(tmp_path / "wider", model, architecture)
    write_tiny_drafter(DFLASH2, hidden_size, 2 * layers, tmp_path / "deeper")
    with pytest.raises(TapRefusedError, match="layers"):
        load_drafter(tmp_path / "deeper", model, architecture)


@dataclass
class _Sequence:
    """A sequence as a drafter should be told of it: prompt and answer, with the hidden
    states the model leaves for each token; and how far it has been, and drafted for."""

    tokens: list[int]
    hidden: mx.array
    start: int = -1
    position: int = -1
    drafted: int = 0

    def check(self, tokens: list[int], hidden: mx.array) -> None:
        end = self.position + len(tokens)
        assert tokens == self.tokens[self.position : end]
        expected = self.hidden[self.position : end]
        scale = max(mx.abs(expected).max().item(), 1.0)
        assert mx.abs(hidden - expected).max().item() <= device_tolerance() * scale
        self.position = end


class _Checks:
    """A drafter's batch that checks what exo's generator tells it of the sequences that
    join, in the order of `expected`."""

    def __init__(self, own: DraftBatch, expected: list[_Sequence]) -> None:
        self.own = own
        self.joining = list(expected)
        self.rows: list[_Sequence] = []

    def add(self, prompt: DraftPrompt) -> None:
        sequence = self.joining.pop(0)
        sequence.start = sequence.position = prompt.start
        if prompt.tokens:
            assert prompt.hidden is not None
            sequence.check(prompt.tokens, prompt.hidden)
        self.rows.append(sequence)
        self.own.add(prompt)

    def filter(self, rows: list[int]) -> None:
        self.rows = [self.rows[row] for row in rows]
        self.own.filter(rows)

    def observe(
        self, tokens: list[list[int]], hidden: mx.array | None, counts: list[int]
    ) -> None:
        assert hidden is not None
        for i, (row, count) in enumerate(zip(self.rows, counts, strict=True)):
            row.check(tokens[i][:count], hidden[i, :count])
        self.own.observe(tokens, hidden, counts)

    def draft(self, next_tokens: list[int], count: int) -> list[list[int]]:
        for row, token in zip(self.rows, next_tokens, strict=True):
            assert token == row.tokens[row.position]
        drafts = self.own.draft(next_tokens, count)
        for row, drafted in zip(self.rows, drafts, strict=True):
            row.drafted += len(drafted)
        return drafts


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5", "gemma4"])
def test_exos_generator_shows_a_drafter_the_sequence_it_generates(
    model_type: str, tmp_path: Path
) -> None:
    """Through exo's generator (its prefill, its prefix cache, its decode batch), on models
    whose caches go back by trimming, by a snapshot (qwen3_5's gated delta state) and past
    a sliding window (gemma4): the drafter is shown a request's prompt, but for what the
    prefix cache held, and then its answer, each token with the hidden states the model leaves for it;
    and the answer is the model's own."""
    model, loaded, hidden_states = _loaded(DFLASH2, model_type, tmp_path)
    tokenizer = load_checkpoint_tokenizer(tmp_path / "model")
    first = random_rows(MODEL_VOCABULARY_SIZE, [(70, 0, 0)])[0].tokens
    # The second request's prompt starts as the first's does
    second = [
        *first[:50],
        *random_rows(MODEL_VOCABULARY_SIZE, [(25, 0, 0)], 1)[0].tokens,
    ]
    max_tokens = 20
    answers = [_alone(model, prompt, max_tokens) for prompt in (first, second)]

    expected = [
        _Sequence([*prompt, *answer], _hidden(model, hidden_states, [*prompt, *answer]))
        for prompt, answer in zip((first, second), answers, strict=True)
    ]
    drafter = replace(loaded, batch=lambda: _Checks(loaded.batch(), expected))
    generator = ExoBatchGenerator(
        model=model,
        tokenizer=tokenizer,
        served=identify(
            family_for_model_type(model_type),
            model,
            tokenizer,
            model_type=model_type,
            model_id=ModelId("tiny"),
        ),
        group=None,
        kv_prefix_cache=KVPrefixCache(None),
        drafter=drafter,
        hidden_states=hidden_states,
        draft_tokens=drafter.draft_tokens,
    )
    for prompt, answer, sequence in zip(
        (first, second), answers, expected, strict=True
    ):
        generator.submit(
            TextGenerationTaskParams(
                model=ModelId("tiny"),
                input=[],
                prompt=prompt,
                max_output_tokens=max_tokens,
                temperature=0.0,
            ),
            prompt,
        )
        generated: list[int] = []
        while generator.has_work:
            generated += [response.token for _, response in generator.step()]
        assert generated == answer
        # Up to its last tokens: a pass is over a token and those drafted after it, and the
        # answer can end among them or before it
        assert len(prompt) < sequence.position < len(prompt) + max_tokens
        assert sequence.drafted > 0
    # The first was shown its prompt from the start. The second from where the prefix
    # cache's copy of the first's stood in for its own: qwen3's cache is trimmed to the
    # shared tokens; the others go back only to a snapshot, and prompts this short have
    # none, so their prefills start over
    assert expected[0].start == 0
    assert expected[1].start == (50 if model_type == "qwen3" else 0)


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_exos_generator_shows_a_drafter_a_prompt_with_an_image(
    model_type: str, tmp_path: Path
) -> None:
    """A request with an image is drafted for as one without: the drafter is shown the
    prompt, the image's tokens among it, with the hidden states the model leaves for them
    given the image, and then its answer."""
    model, loaded, hidden_states = _loaded(DFLASH2, model_type, tmp_path)
    architecture = _architecture(model_type)
    assert architecture.media is not None
    media = architecture.media.load(
        cast(nn.Module, model), tmp_path / "model", None, None
    )
    assert media is not None
    placeholder = cast(int, architecture.tiny_config["image_token_id"])
    image = data_url(picture(48, 32, 0))
    written = [5, 6, 7, placeholder, *range(10, 40)]
    prompt = media.prompt(written, RequestMedia(images=[decode_image(image)]))
    tokens, max_tokens = list(prompt.tokens), 20
    answer = _alone(model, tokens, max_tokens, prompt)

    # In one pass over the prompt, and one over the answer after it
    cache = make_kv_cache(model)
    forward = cast(Any, model)
    parts: list[mx.array] = []
    for part, given in (
        (tokens, prompt.model_inputs(0, len(tokens))),
        (answer, {"position_gap": prompt.position_gap}),
    ):
        mx.eval(forward(mx.array([part]), cache=cache, **given))
        parts.append(hidden_states.last()[0])
        mx.eval(parts[-1])
    expected = _Sequence([*tokens, *answer], mx.concatenate(parts))

    tokenizer = load_checkpoint_tokenizer(tmp_path / "model")
    served = identify(
        family_for_model_type(model_type),
        cast(nn.Module, model),
        tokenizer,
        model_type=model_type,
        model_id=ModelId("tiny"),
    )
    generator = ExoBatchGenerator(
        model=model,
        tokenizer=tokenizer,
        served=replace(served, media=media),
        group=None,
        kv_prefix_cache=KVPrefixCache(None),
        drafter=replace(loaded, batch=lambda: _Checks(loaded.batch(), [expected])),
        hidden_states=hidden_states,
        draft_tokens=loaded.draft_tokens,
    )
    generator.submit(
        TextGenerationTaskParams(
            model=ModelId("tiny"),
            input=[],
            prompt=written,
            images=[ImageUrl(image)],
            max_output_tokens=max_tokens,
            temperature=0.0,
        ),
        written,
    )
    generated: list[int] = []
    while generator.has_work:
        generated += [response.token for _, response in generator.step()]
    assert generated == answer
    assert expected.start == 0
    assert len(tokens) < expected.position < len(tokens) + max_tokens
    assert expected.drafted > 0


def test_exos_generator_drafts_for_a_scored_completion_and_a_chat_together(
    tmp_path: Path,
) -> None:
    """A completion whose prompt is scored has a prefill of its own, in chunks: the drafter
    is shown that prompt as any other, and drafts for it beside a request that joins."""
    model, loaded, hidden_states = _loaded(DFLASH2, "qwen3", tmp_path)
    tokenizer = load_checkpoint_tokenizer(tmp_path / "model")
    shapes = [(50, 0, 0), (31, 0, 0)]
    prompts = [row.tokens for row in random_rows(MODEL_VOCABULARY_SIZE, shapes)]
    answers = [_alone(model, prompt, 20) for prompt in prompts]
    expected = [
        _Sequence([*prompt, *answer], _hidden(model, hidden_states, [*prompt, *answer]))
        for prompt, answer in zip(prompts, answers, strict=True)
    ]
    generator = ExoBatchGenerator(
        model=model,
        tokenizer=tokenizer,
        served=identify(
            family_for_model_type("qwen3"),
            model,
            tokenizer,
            model_type="qwen3",
            model_id=ModelId("tiny"),
        ),
        group=None,
        kv_prefix_cache=None,
        drafter=replace(loaded, batch=lambda: _Checks(loaded.batch(), expected)),
        hidden_states=hidden_states,
        draft_tokens=loaded.draft_tokens,
        scored_prefill_chunk=7,
    )
    uids = [
        generator.submit(
            TextGenerationTaskParams(
                model=ModelId("tiny"),
                input=[],
                prompt=prompt,
                max_output_tokens=20,
                temperature=0.0,
                prompt_logprobs=scored,
            ),
            prompt,
        )
        for prompt, scored in zip(prompts, (1, None), strict=True)
    ]
    generated: dict[int, list[int]] = {uid: [] for uid in uids}
    while generator.has_work:
        for uid, response in generator.step():
            generated[uid].append(response.token)
    assert list(generated.values()) == answers
    assert all(sequence.drafted > 0 for sequence in expected)


# The config.json of Inferact/Kimi-K3.1-Pro-DSpark (Hugging Face, read 2026-12-23), less
# what exo does not read
KIMI_K31_PRO_DSPARK = {
    "architectures": ["DSparkDraftModel"],
    "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
    "block_size": 7,
    "confidence_head_with_markov": True,
    "draft_vocab_size": 163840,
    "enable_confidence_head": True,
    "full_attention_causal": True,
    "markov_head_type": "vanilla",
    "markov_rank": 512,
    "mask_token_id": 163839,
    "sample_from_anchor": True,
    "sliding_window_non_causal": False,
    "speculators_model_type": "dspark",
    "target_hidden_size": None,
    "transformer_layer_config": {
        "head_dim": 64,
        "hidden_size": 7168,
        "intermediate_size": 14336,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
        ],
        "max_position_embeddings": 1048576,
        "num_attention_heads": 96,
        "num_hidden_layers": 5,
        "num_key_value_heads": 16,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 2048,
        "vocab_size": 163840,
    },
}

# ... and its weights' shapes, by name; `N` is each of its 5 layers
KIMI_K31_PRO_DSPARK_WEIGHTS = {
    "confidence_head.proj.bias": (1,),
    "confidence_head.proj.weight": (1, 7680),
    "fc.weight": (7168, 35840),
    "hidden_norm.weight": (7168,),
    "layers.N.input_layernorm.weight": (7168,),
    "layers.N.mlp.down_proj.weight": (7168, 14336),
    "layers.N.mlp.gate_proj.weight": (14336, 7168),
    "layers.N.mlp.up_proj.weight": (14336, 7168),
    "layers.N.post_attention_layernorm.weight": (7168,),
    "layers.N.self_attn.k_norm.weight": (64,),
    "layers.N.self_attn.k_proj.weight": (1024, 7168),
    "layers.N.self_attn.o_proj.weight": (7168, 6144),
    "layers.N.self_attn.q_norm.weight": (64,),
    "layers.N.self_attn.q_proj.weight": (6144, 7168),
    "layers.N.self_attn.v_proj.weight": (1024, 7168),
    "markov_head.markov_w1.weight": (163840, 512),
    "markov_head.markov_w2.weight": (163840, 512),
    "norm.weight": (7168,),
}


def test_kimi_k31_pros_dspark_is_read_as_it_was_published() -> None:
    """The published drafter's config is a DSpark's, read as the speculators library means
    it (its layer ids count the model's layers from one), and the model exo builds from it
    has the checkpoint's weights, every one and no others, so its strict load will pass."""
    assert [
        a.name for a in DRAFTER_ARCHITECTURES if a.applies_to(KIMI_K31_PRO_DSPARK)
    ] == ["dspark"]
    args = DFlashArgs.from_config(KIMI_K31_PRO_DSPARK)
    assert args.target_layer_ids == (75, 79, 83, 87, 91)
    assert args.draft_tokens == 7 and args.drafts_from_first
    assert args.windows == (2048,) * 5 and args.causal == (True,) * 5
    assert (args.markov_rank, args.confidence_width) == (512, 7168 + 512)

    built = dict(tree_flatten(DSPARK.build(KIMI_K31_PRO_DSPARK).parameters()))
    expected = {
        name.replace(".N.", f".{layer}."): shape
        for name, shape in KIMI_K31_PRO_DSPARK_WEIGHTS.items()
        for layer in (range(5) if ".N." in name else [0])
    }
    assert {name: tuple(weight.shape) for name, weight in built.items()} == expected


def _on_ranks(ranks: int, sharding: str, directory: Path) -> list[dict[str, Any]]:
    """What each rank's tests/drafting_rank.py wrote, of the model and drafter in the
    directory"""
    hosts = ",".join(f"127.0.0.1:{free_port()}" for _ in range(ranks))
    outputs = [directory / f"{sharding}-{ranks}-{rank}.npz" for rank in range(ranks)]
    processes = [
        subprocess.Popen(  # noqa: S603
            [
                *(sys.executable, "-m", "tests.drafting_rank"),
                *(str(rank), hosts, sharding),
                *(str(directory / "model"), str(directory / "drafter"), str(output)),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for rank, output in enumerate(outputs)
    ]
    try:
        for process in processes:
            log, _ = process.communicate(timeout=120)
            assert process.returncode == 0, log
    finally:
        for process in processes:
            process.kill()
    return [dict(np.load(output)) for output in outputs]


@pytest.mark.parametrize("sharding", ["pipeline", "tensor"])
@pytest.mark.parametrize(
    ("model_type", "kind"),
    [("qwen3", DFLASH2), ("qwen3_5", DFLASH2), ("kimi_k31", DSPARK)],
    ids=lambda value: value if isinstance(value, str) else value.name,
)
def test_a_drafter_reads_of_a_split_model_what_it_reads_of_a_whole_one(
    model_type: str, kind: DrafterArchitecture, sharding: str, tmp_path: Path
) -> None:
    """On every rank, the hidden states one rank's layers leave, and rank 0's drafts from
    them. The model's answer would not tell: it is its own whatever is drafted, and a drafter
    that reads something else only drafts worse."""
    architecture = _architecture(model_type)
    model = _load_model(architecture, tmp_path / "model")
    write_tiny_drafter(kind, *_shape(model, architecture), tmp_path / "drafter")
    del model
    [whole] = _on_ranks(1, sharding, tmp_path)
    scale = max(float(np.abs(whole["hidden"]).max()), 1.0)
    assert len(whole["drafts"]) > 0
    for split in _on_ranks(2, sharding, tmp_path):
        assert split["hidden"].shape == whole["hidden"].shape
        difference = float(np.abs(split["hidden"] - whole["hidden"]).max())
        # A sum of halves rounds otherwise than the whole
        assert difference <= device_tolerance() * scale
        assert split["drafts"].tolist() == whole["drafts"].tolist()


def test_muse_sparks_split_head_is_not_a_drafters() -> None:
    taps = _architecture("muse_spark").taps
    split = SimpleNamespace(sharding_group=object())
    with pytest.raises(TapRefusedError, match="--sharding pipeline"):
        taps[HEAD](cast(nn.Module, split))


@pytest.mark.parametrize("sharding", ["pipeline", "tensor"])
@pytest.mark.parametrize(
    ("model_type", "kind"),
    [
        # The generic pipeline split, caches of keys and values
        ("qwen3", DFLASH2),
        # ... and recurrent ones: the layers that write them run again on what stood, each
        # rank's its own
        ("qwen3_5", DFLASH2),
        # Kimi's own pipeline split, whose ranks keep the whole model's list of layers,
        # and recurrent caches among them
        ("kimi_k31", DSPARK),
    ],
    ids=lambda value: value if isinstance(value, str) else value.name,
)
def test_two_ranks_with_a_drafter_give_the_answer_one_does_without(
    model_type: str,
    kind: DrafterArchitecture,
    sharding: Literal["pipeline", "tensor"],
    tmp_path: Path,
) -> None:
    """The model split across two processes on this machine, with a drafter: rank 0 drafts
    and tells the other rank, and the answer is what one rank gives with no drafter. The
    tiny drafter's weights are random, so nearly every draft is refused: each rank's caches
    let go of the same tokens at every step."""
    architecture = _architecture(model_type)
    model = _load_model(architecture, tmp_path / "model")
    write_tiny_drafter(kind, *_shape(model, architecture), tmp_path / "drafter")
    del model
    directory = str(tmp_path / "model")
    prompt = random_rows(MODEL_VOCABULARY_SIZE, [(50, 0, 0)])[0].tokens

    def chat_on(server: ExoServer) -> dict[str, Any]:
        body = chat_request(server.model, max_tokens=24)
        return ok(server.client.post("/v1/chat/completions", json=body))

    def completion_on(server: ExoServer) -> dict[str, Any]:
        body = completion_request(
            server.model,
            prompt,
            max_tokens=40,
            prompt_logprobs=None,
            return_tokens_as_token_ids=True,
        )
        return ok(server.client.post("/v1/completions", json=body))

    with ExoServer(directory) as alone:
        chat_alone, completion_alone = chat_on(alone), completion_on(alone)
    with ExoServer(
        directory,
        "--drafter",
        str(tmp_path / "drafter"),
        ranks=2,
        sharding=sharding,
    ) as group:
        # At once: the ranks draft for a batch of them. Once each: a prompt that is asked
        # again is taken from the prefix cache, which goes wrong on a rank with no
        # attention layer, as qwen3_5's first has none (tests/tiny_vision.py)
        with ThreadPoolExecutor() as pool:
            asked = pool.submit(chat_on, group), pool.submit(completion_on, group)
            chat, completion = asked[0].result(), asked[1].result()
        log = group.log()

    assert chat["choices"][0]["message"] == chat_alone["choices"][0]["message"]
    assert chat["usage"] == chat_alone["usage"]
    [choice], [expected] = completion["choices"], completion_alone["choices"]
    assert choice["text"] == expected["text"]
    assert choice["logprobs"]["tokens"] == expected["logprobs"]["tokens"]
    assert "Drafting: the model kept" in log
