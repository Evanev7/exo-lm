"""Every kind of drafter exo loads (exo.engine.drafters.registry), as its tiny checkpoint,
for every architecture's tiny checkpoint: a sequence drafted for gets the tokens it gets
alone. The drafters' weights are random, so the model refuses nearly every draft: what this
checks is that a drafter loads for the model, from the parts the model's architecture
offers (exo.engine.models.taps), reads the model's passes, and leaves the model's answer
alone. tests/test_drafting.py checks the drafts that stand.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from exo.engine.cache import KVPrefixCache, make_kv_cache
from exo.engine.drafters.architecture import DrafterArchitecture
from exo.engine.drafters.dflash import DFLASH, DFLASH2, DSPARK, DFlashArgs
from exo.engine.drafters.drafter import Drafter, DraftSession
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
from tests.server import ExoServer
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
    model: Model, drafter: Drafter, hidden_states: LayerOutputs, prompt: list[int]
) -> tuple[KVCacheType, DraftSession]:
    """The request's cache and its drafter's session, as exo's generator makes them: the
    cache holds the prompt but for its last two tokens, which the session was shown."""
    cache = make_kv_cache(model)
    hidden_states.record(None)
    mx.eval(model(mx.array([prompt[:-2]]), cache=cache))
    hidden, skipped = hidden_states.recorded()
    assert hidden is not None and skipped == 0
    clamp_rotating_caches(cache)
    session = drafter.session(0)
    session.observe(prompt[:-2], hidden[0])
    return cache, session


def test_a_sequence_drafted_for_gets_its_own_tokens(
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

    for prompt, (_, max_tokens), tokens in zip(
        prompts, REQUESTS, expected, strict=True
    ):
        cache, session = _prefilled(model, drafter, hidden_states, prompt)
        batch = DecodeBatch(
            model,
            frozenset(),
            draft_tokens=drafter.draft_tokens,
            hidden_states=hidden_states,
        )
        batch.add(prompt[-2:], cache, _greedy, [], max_tokens, None, session)
        generated: list[int] = []
        while len(batch):
            generated += [step.token for step in batch.step(want_top_k=False)]
        assert generated == tokens, f"prompt of {len(prompt)} tokens"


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


@pytest.mark.parametrize("kind", [DFLASH, DFLASH2, DSPARK], ids=lambda a: a.name)
def test_a_session_drafts_the_same_however_it_was_shown_the_tokens(
    kind: DrafterArchitecture, tmp_path: Path
) -> None:
    """A session shown its tokens a few at a time, drafting in between, drafts what one
    shown them all at once does: what a layer keeps of the tokens is where they are."""
    model, drafter, hidden_states = _loaded(kind, "qwen3", tmp_path)
    tokens = random_rows(MODEL_VOCABULARY_SIZE, [(40, 0, 0)])[0].tokens
    hidden = _hidden(model, hidden_states, tokens)

    at_once = drafter.session(0)
    at_once.observe(tokens, hidden)
    piecewise = drafter.session(0)
    for start, end in [(0, 1), (1, 9), (9, 10), (10, 33), (33, 40)]:
        piecewise.observe(tokens[start:end], hidden[start:end])
        if end < 40:
            assert len(piecewise.draft(tokens[end], 4)) == 4
    assert piecewise.draft(7, 4) == at_once.draft(7, 4)


@pytest.mark.parametrize("kind", [DFLASH2, DSPARK], ids=lambda a: a.name)
def test_a_session_with_a_window_needs_only_the_tokens_in_it(
    kind: DrafterArchitecture, tmp_path: Path
) -> None:
    """A drafter whose layers all slide drafts from the last tokens alone: a session that
    was not shown the tokens before them drafts the same, and one shown fewer does not."""
    model, drafter, hidden_states = _loaded(kind, "qwen3", tmp_path)
    seen = drafter.history
    assert seen is not None
    tokens = random_rows(MODEL_VOCABULARY_SIZE, [(40, 0, 0)])[0].tokens
    hidden = _hidden(model, hidden_states, tokens)

    whole = drafter.session(0)
    whole.observe(tokens, hidden)
    recent = drafter.session(40 - seen)
    recent.observe(tokens[-seen:], hidden[-seen:])
    drafts = whole.draft(7, 4)
    assert drafts == recent.draft(7, 4)
    # Half of them: one token fewer moves the first position's logits alone, and a tiny
    # drafter's likeliest token can survive that
    fewer = drafter.session(40 - seen // 2)
    fewer.observe(tokens[-(seen // 2) :], hidden[-(seen // 2) :])
    assert drafts != fewer.draft(7, 4)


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


class _CheckedSession:
    """A drafter's session that checks what it is shown: the sequence's own tokens, in
    order from where it starts, each with the hidden states the model leaves for it."""

    def __init__(
        self, session: DraftSession, start: int, tokens: list[int], hidden: mx.array
    ) -> None:
        self.session = session
        self.start = self.position = start
        self.tokens = tokens
        self.hidden = hidden
        self.drafted = 0

    def observe(self, tokens: list[int], hidden: mx.array | None) -> None:
        assert hidden is not None
        end = self.position + len(tokens)
        assert tokens == self.tokens[self.position : end]
        expected = self.hidden[self.position : end]
        scale = max(mx.abs(expected).max().item(), 1.0)
        assert mx.abs(hidden - expected).max().item() <= device_tolerance() * scale
        self.position = end
        self.session.observe(tokens, hidden)

    def draft(self, next_token: int, count: int) -> list[int]:
        assert next_token == self.tokens[self.position]
        drafts = self.session.draft(next_token, count)
        self.drafted += len(drafts)
        return drafts


class _Checks:
    """Sessions of a drafter that check what exo's generator shows them, against the
    sequence (prompt and answer) and the model's hidden states of it they are told to
    expect."""

    def __init__(self, drafter: Drafter) -> None:
        self.drafter = drafter
        self.sessions: list[_CheckedSession] = []
        self.expected: list[int] = []
        self.expected_hidden = mx.zeros((0,))

    def session(self, start: int) -> DraftSession:
        checked = _CheckedSession(
            self.drafter.session(start), start, self.expected, self.expected_hidden
        )
        self.sessions.append(checked)
        return DraftSession(observe=checked.observe, draft=checked.draft)


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5", "gemma4"])
def test_exos_generator_shows_a_drafter_the_sequence_it_generates(
    model_type: str, tmp_path: Path
) -> None:
    """Through exo's generator (its prefill, its prefix cache, its decode batch), on models
    whose caches go back by trimming, by a snapshot (qwen3_5's gated delta state) and past
    a sliding window (gemma4): a request's session is shown its prompt, but for what the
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

    checks = _Checks(loaded)
    drafter = replace(loaded, session=checks.session)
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
    for prompt, answer in zip((first, second), answers, strict=True):
        checks.expected = [*prompt, *answer]
        checks.expected_hidden = _hidden(model, hidden_states, checks.expected)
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
        session = checks.sessions[-1]
        # Every token but the last, which no pass was made over
        assert session.position == len(prompt) + max_tokens - 1
        assert session.drafted > 0
    # The first was shown its prompt from the start. The second from where the prefix
    # cache's copy of the first's stood in for its own: qwen3's cache is trimmed to the
    # shared tokens; the others go back only to a snapshot, and prompts this short have
    # none, so their prefills start over
    assert checks.sessions[0].start == 0
    assert checks.sessions[1].start == (50 if model_type == "qwen3" else 0)


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_exos_generator_shows_a_drafter_a_prompt_with_an_image(
    model_type: str, tmp_path: Path
) -> None:
    """A request with an image is drafted for as one without: its session is shown the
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

    checks = _Checks(loaded)
    checks.expected = [*tokens, *answer]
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
    checks.expected_hidden = mx.concatenate(parts)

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
        drafter=replace(loaded, session=checks.session),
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
    [session] = checks.sessions
    assert session.start == 0
    assert session.position == len(tokens) + max_tokens - 1
    assert session.drafted > 0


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


@pytest.mark.parametrize(
    ("model_type", "kind"),
    [
        # The generic pipeline split, caches that trim
        ("qwen3", DFLASH2),
        # ... and caches that go back by what they kept of their pass, where the rank has
        # such layers, with the ranks agreeing on how
        ("qwen3_5", DFLASH2),
        # Kimi's own pipeline split, whose ranks keep the whole model's list of layers,
        # and caches that go back by a second pass, which every rank makes
        ("kimi_k31", DSPARK),
    ],
    ids=lambda value: value if isinstance(value, str) else value.name,
)
def test_two_ranks_by_pipeline_with_a_drafter_give_the_answer_one_does_without(
    model_type: str, kind: DrafterArchitecture, tmp_path: Path
) -> None:
    """The model's layers split across two processes on this machine, with a drafter: rank
    0 drafts and tells the other rank, each rank reads its own layers' hidden states and
    they are brought together, and the answer is what one rank gives with no drafter. The
    tiny drafter's weights are random, so nearly every draft is refused: the ranks go
    back together at every step."""
    architecture = _architecture(model_type)
    model = _load_model(architecture, tmp_path / "model")
    write_tiny_drafter(kind, *_shape(model, architecture), tmp_path / "drafter")
    del model
    directory = str(tmp_path / "model")
    prompt = random_rows(MODEL_VOCABULARY_SIZE, [(50, 0, 0)])[0].tokens

    def ask(server: ExoServer) -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            ok(
                server.client.post(
                    "/v1/chat/completions",
                    json=chat_request(server.model, max_tokens=24),
                )
            ),
            ok(
                server.client.post(
                    "/v1/completions",
                    json=completion_request(
                        server.model,
                        prompt,
                        max_tokens=40,
                        prompt_logprobs=None,
                        return_tokens_as_token_ids=True,
                    ),
                )
            ),
        )

    with ExoServer(directory) as alone:
        chat_alone, completion_alone = ask(alone)
    with ExoServer(
        directory,
        "--drafter",
        str(tmp_path / "drafter"),
        ranks=2,
        sharding="pipeline",
    ) as group:
        chat, completion = ask(group)
        log = group.log()

    assert chat["choices"][0]["message"] == chat_alone["choices"][0]["message"]
    assert chat["usage"] == chat_alone["usage"]
    assert completion["choices"][0]["text"] == completion_alone["choices"][0]["text"]
    assert (
        completion["choices"][0]["logprobs"]["tokens"]
        == (completion_alone["choices"][0]["logprobs"]["tokens"])
    )
    assert "Drafting: the model kept" in log
