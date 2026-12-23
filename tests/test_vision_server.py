"""A real model's eyes: exo-lm on a checkpoint that takes images, asked what is in pictures
whose answer is known because the test drew them.

Random weights say an image goes where the reference puts it (tests/test_qwen_positions.py);
only a trained model says it arrives the right way up. A word drawn in an image is read back,
a colour is named, and two pictures in one prompt are told apart in order: patches in another
order, rows taken for columns or positions that are off by an image leave a model unable to.

mlx-community/Qwen4-35B-A3B-4bit passes every one of them on two M4s by tensor (e13 and e14,
over TCP, 2026-12-23). mlx-community/Qwen3.8-27B-4bit passed them on one (e13, 2026-12-23)
before there were long prompts, and with two smaller images to tell apart.

EXO_LM_TEST_VISION_MODEL names the checkpoint (an id in the Hugging Face cache or a
directory); without it these are skipped. They are `server` tests: not part of `just check`.
"""

import os
from collections.abc import Iterator
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from tests.asking import ok, said
from tests.server import ExoServer
from tests.tiny_vision import data_url

pytestmark = pytest.mark.server

MODEL = os.environ.get("EXO_LM_TEST_VISION_MODEL")
RANKS = int(os.environ.get("EXO_LM_TEST_VISION_RANKS", "1"))


def written(word: str, width: int, height: int) -> Image.Image:
    """The word in black on white, as large as fits."""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    size = height
    while size > 8:
        font = ImageFont.load_default(size=size)
        left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
        if right - left <= width * 0.9 and bottom - top <= height * 0.8:
            break
        size -= 4
    draw.text(
        ((width - (right - left)) / 2 - left, (height - (bottom - top)) / 2 - top),
        word,
        fill="black",
        font=font,
    )
    return image


def coloured(colour: str, width: int = 256, height: int = 256) -> Image.Image:
    return Image.new("RGB", (width, height), colour)


def halves(left: str, right: str) -> Image.Image:
    """Two colours side by side."""
    image = Image.new("RGB", (512, 256), left)
    image.paste(Image.new("RGB", (256, 256), right), (256, 0))
    return image


def stacked(top: str, bottom: str) -> Image.Image:
    """Two colours, one above the other."""
    image = Image.new("RGB", (256, 512), top)
    image.paste(Image.new("RGB", (256, 256), bottom), (0, 256))
    return image


@pytest.fixture(scope="module")
def server() -> Iterator[ExoServer]:
    if MODEL is None:
        pytest.skip("EXO_LM_TEST_VISION_MODEL names no checkpoint")
    with ExoServer(MODEL, ranks=RANKS, startup_timeout=1800) as running:
        yield running


def ask(server: ExoServer, *parts: str | Image.Image) -> str:
    """The model's answer, lower case, thinking left off."""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": part}
        if isinstance(part, str)
        else {"type": "image_url", "image_url": {"url": data_url(part)}}
        for part in parts
    ]
    answer = ok(
        server.client.post(
            "/v1/chat/completions",
            json={
                "model": server.model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 48,
                "temperature": 0,
                "enable_thinking": False,
            },
            timeout=1800,
        )
    )
    _, text = said(answer["choices"][0]["message"])
    return text.lower()


def test_the_model_says_it_takes_images(server: ExoServer) -> None:
    listed = ok(server.client.get("/v1/models"))["data"]
    assert "vision" in listed[0]["capabilities"]


@pytest.mark.parametrize(
    ("word", "width", "height"),
    [
        ("HARBOUR", 640, 240),
        ("violet", 448, 448),
        # Taller than wide, and wide enough for the word: a tower that takes rows for
        # columns reads nothing here
        ("QUARTZ", 480, 960),
        # Smaller than the least an image is resized to
        ("fig", 96, 48),
    ],
)
def test_a_word_drawn_in_an_image_is_read_back(
    server: ExoServer, word: str, width: int, height: int
) -> None:
    answer = ask(
        server,
        written(word, width, height),
        "What word is written in this image? Answer with the word alone.",
    )
    assert word.lower() in answer, answer


@pytest.mark.parametrize("colour", ["red", "green", "blue", "yellow"])
def test_a_colour_is_named(server: ExoServer, colour: str) -> None:
    answer = ask(
        server,
        coloured(colour),
        "What colour is this image? Answer with one word.",
    )
    assert colour in answer, answer


def test_left_and_right_are_told_apart(server: ExoServer) -> None:
    answer = ask(
        server,
        halves("red", "blue"),
        "Which colour is on the left half of this image? Answer with one word.",
    )
    assert "red" in answer and "blue" not in answer, answer
    answer = ask(
        server,
        halves("blue", "red"),
        "Which colour is on the left half of this image? Answer with one word.",
    )
    assert "blue" in answer and "red" not in answer, answer


def test_top_and_bottom_are_told_apart(server: ExoServer) -> None:
    answer = ask(
        server,
        stacked("green", "yellow"),
        "Which colour is on the top half of this image? Answer with one word.",
    )
    assert "green" in answer and "yellow" not in answer, answer


def test_two_images_are_told_apart_in_order(server: ExoServer) -> None:
    """Not at 512 by 192, where mlx-community/Qwen4-35B-A3B-4bit misspells three words in
    ten, of one image alone ("LAINTER"), and at the sizes on either side none. Its patches,
    tower rows, positions and rotations there are transformers' own, so it is taken for the
    model's doing."""
    answer = ask(
        server,
        "Image one: ",
        written("ANCHOR", 640, 240),
        " Image two: ",
        written("LANTERN", 640, 240),
        " What word is in image two? Answer with the word alone.",
    )
    assert "lantern" in answer and "anchor" not in answer, answer
    # ... and the text after two images still follows them: the first, asked last
    answer = ask(
        server,
        written("ANCHOR", 640, 240),
        written("LANTERN", 640, 240),
        "What word is in the first image? Answer with the word alone.",
    )
    assert "anchor" in answer and "lantern" not in answer, answer


@pytest.mark.parametrize("image_first", [True, False])
def test_an_image_in_a_long_prompt_is_read(
    server: ExoServer, image_first: bool
) -> None:
    """Qwen4's sparse attention chooses what a token attends to only past 2,048 tokens,
    which none of the prompts above reach: here the image has to be chosen from a distance,
    or among what came before it."""
    filler = "".join(
        f"Entry {number}: the shelf holds {number * 7 % 50} books.\n"
        for number in range(400)
    )
    image = written("TELESCOPE", 640, 240)
    parts = [image, filler] if image_first else [filler, image]
    answer = ask(
        server,
        *parts,
        "What word is written in the image? Answer with the word alone.",
    )
    assert "telescope" in answer, answer


def test_a_second_turn_still_sees_the_image(server: ExoServer) -> None:
    """The second turn is taken from the prefix cache, image and all."""
    image = written("MERIDIAN", 640, 240)
    question = "What word is written in this image? Answer with the word alone."
    first = ask(server, image, question)
    assert "meridian" in first, first
    content = [
        {"type": "image_url", "image_url": {"url": data_url(image)}},
        {"type": "text", "text": question},
    ]
    answer = ok(
        server.client.post(
            "/v1/chat/completions",
            json={
                "model": server.model,
                "messages": [
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": "MERIDIAN"},
                    {
                        "role": "user",
                        "content": "How many letters does it have? Answer with the number alone.",
                    },
                ],
                "max_tokens": 16,
                "temperature": 0,
                "enable_thinking": False,
            },
            timeout=1800,
        )
    )
    _, text = said(answer["choices"][0]["message"])
    assert "8" in text or "eight" in text.lower(), text
