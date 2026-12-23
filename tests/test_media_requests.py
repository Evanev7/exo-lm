"""Requests with images through the engine's batch generator, on the tiny checkpoint of
tests/tiny_vision.py: what is generated is what the model generates from the whole prompt
in one call, however the prefill is cut, whatever the prefix cache holds of it and
whoever else is in the batch.

The arithmetic of that one call is held against transformers' in tests/
test_qwen_positions.py. Here it is the way there: the template's placeholder becoming the
image's tokens, a prefill in chunks that cut through an image, the prefix cache telling
images apart, and the gap handed to the decode batch.
"""

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.tokenizer_utils import TokenizerWrapper
from PIL import Image

from exo.engine.caches.prefix import KVPrefixCache
from exo.engine.context_length import RequestRefusedError
from exo.engine.generator import batch_generate as batch_generate_module
from exo.engine.generator import media_prefill as media_prefill_module
from exo.engine.generator.batch_generate import ExoBatchGenerator
from exo.engine.images import decode_image
from exo.engine.media import RequestMedia
from exo.engine.models.qwen3 import images as images_module
from exo.engine.models.qwen3.images import QwenImages, load_images
from exo.engine.models.registry import (
    ServedModel,
    checkpoint_model_type,
    family_for_model_type,
    identify,
)
from exo.engine.types import Model
from exo.engine.utils_mlx import (
    apply_chat_template,
    load_checkpoint_tokenizer,
    load_model_checked,
    run_post_load,
)
from exo.types.common import ModelId
from exo.types.text_generation import ImageUrl, TextGenerationTaskParams
from tests.tiny_vision import (
    IMAGE_TOKEN_ID,
    data_url,
    picture,
    write_tiny_vision_checkpoint,
)

MAX_TOKENS = 6


class Engine:
    """A loaded checkpoint and a batch generator over it, as one rank has them."""

    def __init__(self, directory: Path):
        loaded = load_model_checked(directory)
        mx.eval(loaded.parameters())
        run_post_load(loaded, directory)
        self.model = cast(Model, loaded)
        self.tokenizer: TokenizerWrapper = load_checkpoint_tokenizer(directory)
        model_type = checkpoint_model_type(directory)
        served = identify(
            family_for_model_type(model_type),
            loaded,
            self.tokenizer,
            model_type=model_type,
            model_id=ModelId("tiny"),
        )
        self.media = load_images(loaded, directory, None, None)
        self.served: ServedModel = dataclasses.replace(served, media=self.media)
        self.new_generator()

    def new_generator(self) -> None:
        """A generator whose prefix cache has nothing in it."""
        self.generator = ExoBatchGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            served=self.served,
            group=None,
            kv_prefix_cache=KVPrefixCache(None),
        )

    def submit(self, params: TextGenerationTaskParams) -> int:
        prompt = apply_chat_template(self.tokenizer, params, self.served)
        return self.generator.submit(params, prompt)

    def run(self) -> dict[int, list[int]]:
        """Every request's tokens, by uid, once all are done."""
        generated: dict[int, list[int]] = {}
        while self.generator.has_work:
            for uid, response in self.generator.step():
                generated.setdefault(uid, []).append(response.token)
        return generated

    def generate(self, params: TextGenerationTaskParams) -> list[int]:
        uid = self.submit(params)
        return self.run()[uid]

    def alone(self, params: TextGenerationTaskParams) -> list[int]:
        """What the model generates for the request, greedily, from its whole prompt in
        one call of the model and a call a token after: no prefill, no prefix cache, no
        batch."""
        text = apply_chat_template(self.tokenizer, params, self.served)
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        model = cast(Any, self.model)
        cache = model.make_cache()
        gap = 0
        if params.images:
            assert self.media is not None
            prompt = self.media.prompt(
                tokens,
                RequestMedia(images=[decode_image(url) for url in params.images]),
            )
            tokens = list(prompt.tokens)
            gap = prompt.position_gap
            logits = model(
                mx.array([tokens]), cache=cache, **prompt.model_inputs(0, len(tokens))
            )
        else:
            logits = model(mx.array([tokens]), cache=cache)
        generated: list[int] = []
        for _ in range(MAX_TOKENS):
            generated.append(int(mx.argmax(logits[0, -1]).item()))
            inputs = {"position_gap": gap} if gap else {}
            logits = model(mx.array([generated[-1:]]), cache=cache, **inputs)
        return generated


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory) -> Engine:
    directory = tmp_path_factory.mktemp("vision") / "checkpoint"
    write_tiny_vision_checkpoint(directory)
    return Engine(directory)


@pytest.fixture(autouse=True)
def an_empty_prefix_cache(engine: Engine) -> None:
    engine.new_generator()


@pytest.fixture
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A prefill in chunks of 5 tokens: an image of 24 is cut four times."""
    monkeypatch.setattr(media_prefill_module, "_PREFILL_STEP", 5)
    yield


def request_of(
    *parts: str | Image.Image, system: str | None = None
) -> TextGenerationTaskParams:
    """A greedy request of one user message: its text and images, in order."""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": part} if isinstance(part, str) else {"type": "image"}
        for part in parts
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return TextGenerationTaskParams(
        model=ModelId("tiny"),
        input=[],
        chat_template_messages=messages,
        images=[ImageUrl(data_url(part)) for part in parts if not isinstance(part, str)]
        or None,
        max_output_tokens=MAX_TOKENS,
        temperature=0.0,
    )


# 6 tokens by 4, 3 by 5, and 2 by 2: gaps of 18, 10 and 2
WIDE, TALL, SMALL = picture(48, 32, 1), picture(24, 40, 2), picture(16, 16, 3)
# As WIDE, another picture
OTHER_WIDE = picture(48, 32, 4)


def test_the_placeholder_becomes_the_images_tokens(engine: Engine) -> None:
    assert engine.media is not None
    params = request_of("a", WIDE, "b", SMALL)
    text = apply_chat_template(engine.tokenizer, params, engine.served)
    tokens = engine.tokenizer.encode(text, add_special_tokens=False)
    assert tokens.count(IMAGE_TOKEN_ID) == 2
    prompt = engine.media.prompt(
        tokens, RequestMedia(images=[decode_image(data_url(i)) for i in (WIDE, SMALL)])
    )
    expanded = list(prompt.tokens)
    assert expanded.count(IMAGE_TOKEN_ID) == 24 + 4
    assert len(expanded) == len(tokens) + 23 + 3
    # 24 tokens that move the positions on by 6, and 4 that move them on by 2
    assert prompt.position_gap == -(18 + 2)
    key = prompt.cache_key
    assert (key < 0).sum() == 28
    assert len(set(key[key < 0].tolist())) == 2
    np.testing.assert_array_equal(key[key >= 0], np.array(expanded)[key >= 0])


@pytest.mark.parametrize(
    "parts",
    [
        ("what is this? ", WIDE),
        (WIDE, " describe it"),
        ("first ", TALL, " then ", WIDE, " and ", SMALL, " compare"),
    ],
)
def test_a_request_with_images_generates_what_the_model_does_alone(
    engine: Engine, parts: tuple[str | Image.Image, ...]
) -> None:
    params = request_of(*parts)
    assert engine.generate(params) == engine.alone(params)


@pytest.mark.usefixtures("small_chunks")
def test_a_prefill_cut_through_an_image_changes_nothing(engine: Engine) -> None:
    params = request_of("look: ", WIDE, " and ", TALL, " what are they?")
    assert engine.generate(params) == engine.alone(params)


def test_an_image_changes_what_is_generated(engine: Engine) -> None:
    """The tests above could pass with every image ignored: they cannot, as two images
    of one size give two answers."""
    one = engine.alone(request_of("what is this? ", WIDE))
    other = engine.alone(request_of("what is this? ", OTHER_WIDE))
    assert one != other
    engine.new_generator()
    assert engine.generate(request_of("what is this? ", OTHER_WIDE)) == other


def _towered(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts the tower's calls from here on, by the patches each took."""
    media = cast(QwenImages, engine.media)
    tower = cast(Any, media)._tower
    calls: list[int] = []
    real = type(tower).__call__

    def counting(self: Any, patches: mx.array, layout: Any) -> mx.array:
        calls.append(patches.shape[0])
        return cast(mx.array, real(self, patches, layout))

    monkeypatch.setattr(type(tower), "__call__", counting)
    cast(Any, media)._rows.clear()
    return calls


def _prefills(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Records, from here on, where each prefill of a prompt with images starts and
    ends."""
    spans: list[tuple[int, int]] = []
    real = media_prefill_module.media_prefill

    def recording(
        model: Any, prompt: Any, start: int, end: int, *rest: Any
    ) -> tuple[float, list[Any]]:
        spans.append((start, end))
        return real(model, prompt, start, end, *rest)

    monkeypatch.setattr(batch_generate_module, "media_prefill", recording)
    return spans


def _image_span(engine: Engine, params: TextGenerationTaskParams) -> tuple[int, int]:
    """Where the first image's tokens are in the request's prompt."""
    text = apply_chat_template(engine.tokenizer, params, engine.served)
    tokens = engine.tokenizer.encode(text, add_special_tokens=False)
    assert engine.media is not None and params.images is not None
    expanded = list(
        engine.media.prompt(
            tokens, RequestMedia(images=[decode_image(u) for u in params.images])
        ).tokens
    )
    start = expanded.index(IMAGE_TOKEN_ID)
    return start, start + 24


# Long enough for the prefix cache to keep and reuse (its least is 1,000 tokens)
SYSTEM = "You are shown pictures. " * 50


@pytest.mark.usefixtures("small_chunks")
def test_a_second_turn_takes_the_image_from_the_prefix_cache(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = request_of("look: ", WIDE, " what is it?", system=SYSTEM)
    second = request_of("look: ", WIDE, " what is it? in one word", system=SYSTEM)
    expected = engine.alone(second)

    calls = _towered(engine, monkeypatch)
    prefills = _prefills(monkeypatch)
    engine.generate(first)
    assert len(calls) == 1
    # The rows the tower made are kept by image too: without them, the second turn can
    # only have the image from the prefix cache
    cast(Any, engine.media)._rows.clear()
    assert engine.generate(second) == expected
    assert len(calls) == 1, "the image was in the prefix cache, and the tower ran again"
    _, image_end = _image_span(engine, second)
    assert prefills[0][0] == 0
    assert prefills[1][0] >= image_end


@pytest.mark.usefixtures("small_chunks")
def test_another_image_of_the_same_size_is_not_taken_from_the_prefix_cache(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two prompts have the same tokens. Their keys differ at the image."""
    first = request_of("look: ", WIDE, " what is it?", system=SYSTEM)
    second = request_of("look: ", OTHER_WIDE, " what is it?", system=SYSTEM)
    expected = engine.alone(second)

    calls = _towered(engine, monkeypatch)
    prefills = _prefills(monkeypatch)
    engine.generate(first)
    assert engine.generate(second) == expected
    assert len(calls) == 2
    # What the two share is taken from the cache: the prompt up to the image, and no more
    image_start, _ = _image_span(engine, second)
    assert 1000 < prefills[1][0] <= image_start


def test_requests_with_and_without_images_share_a_batch(engine: Engine) -> None:
    requests = [
        request_of("what is this? ", WIDE),
        request_of("no picture here, only words"),
        request_of(TALL, " and ", SMALL),
    ]
    expected = [engine.alone(params) for params in requests]
    uids = [engine.submit(params) for params in requests]
    generated = engine.run()
    assert [generated[uid] for uid in uids] == expected


def test_a_request_without_images_runs_as_it_did(engine: Engine) -> None:
    params = request_of("only words")
    assert engine.generate(params) == engine.alone(params)


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        # Two placeholders in the prompt, one image with the request
        (
            request_of("a", WIDE, "b", WIDE).model_copy(
                update={"images": [data_url(WIDE)]}
            ),
            "2 image placeholders for 1 images",
        ),
        (
            request_of("a", WIDE).model_copy(
                update={"images": ["https://example.com/cat.png"]}
            ),
            "does not fetch",
        ),
        (
            request_of("a", WIDE).model_copy(
                update={"images": [data_url(picture(2000, 4, 0))]}
            ),
            "200 times",
        ),
    ],
)
def test_images_the_model_cannot_take_refuse_the_request(
    engine: Engine, params: TextGenerationTaskParams, reason: str
) -> None:
    with pytest.raises(RequestRefusedError, match=reason):
        engine.submit(params)
    assert not engine.generator.has_work


def test_a_checkpoint_without_its_tower_refuses_images(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "checkpoint"
    write_tiny_vision_checkpoint(directory, tower=False)
    text_only = Engine(directory)
    assert text_only.media is None
    with pytest.raises(RequestRefusedError, match="does not take images"):
        text_only.submit(request_of("what is this? ", WIDE))
    words = request_of("only words")
    assert text_only.generate(words) == text_only.alone(words)


def test_an_image_is_resized_to_at_most_the_engines_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint's own most pixels is more than a tower can attend over in memory
    (models/qwen3/images.py): the engine's limit is the lower of the two."""
    directory = tmp_path / "checkpoint"
    write_tiny_vision_checkpoint(directory)
    loaded = load_model_checked(directory)
    theirs = load_images(loaded, directory, None, None)
    assert theirs is not None
    # The tiny checkpoint's own: 64 by 64 pixels, 8 tokens by 8
    assert theirs.args.max_pixels == 64 * 64

    monkeypatch.setattr(images_module, "_MAX_PIXELS", 32 * 32)
    limited = load_images(loaded, directory, None, None)
    assert limited is not None
    assert limited.args.max_pixels == 32 * 32
    large = decode_image(data_url(picture(200, 200, 0)))
    tokens = [1, IMAGE_TOKEN_ID, 2, 3]
    assert (
        list(theirs.prompt(tokens, RequestMedia(images=[large])).tokens).count(
            IMAGE_TOKEN_ID
        )
        == 8 * 8
    )
    assert (
        list(limited.prompt(tokens, RequestMedia(images=[large])).tokens).count(
            IMAGE_TOKEN_ID
        )
        == 4 * 4
    )
