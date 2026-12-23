"""A request's images: what is read, what is refused, and that the prefix cache's key tells
two prompts apart that differ only in an image."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from exo.engine.caches.prefix import get_prefix_length
from exo.engine.images import ImageRefusedError, decode_image
from exo.engine.media import prefix_cache_key


def _noise(width: int, height: int, seed: int, mode: str = "RGB") -> Image.Image:
    channels = len(mode)
    pixels = np.random.default_rng(seed).integers(
        0, 256, (height, width, channels), np.uint8
    )
    return Image.fromarray(pixels, mode)


def _url(image: Image.Image, fmt: str = "PNG") -> str:
    data = io.BytesIO()
    image.save(data, format=fmt)
    return (
        f"data:image/{fmt.lower()};base64,{base64.b64encode(data.getvalue()).decode()}"
    )


def test_an_image_is_read_from_its_data_url() -> None:
    image = _noise(7, 5, seed=0)
    read = decode_image(_url(image))
    assert read.image.mode == "RGB"
    assert read.image.size == (7, 5)
    assert read.image.tobytes() == image.tobytes()


def test_an_image_with_transparency_is_read_as_rgb() -> None:
    read = decode_image(_url(_noise(4, 4, seed=0, mode="RGBA")))
    assert read.image.mode == "RGB"


def test_the_same_picture_from_another_file_is_the_same_image() -> None:
    image = _noise(9, 6, seed=1)
    # Lossless both, the second with another compression of the same pixels
    assert (
        decode_image(_url(image, "PNG")).digest
        == decode_image(_url(image, "BMP")).digest
    )


def test_pictures_of_the_same_bytes_in_other_shapes_are_other_images() -> None:
    wide = _noise(6, 4, seed=2)
    tall = Image.frombytes("RGB", (4, 6), wide.tobytes())
    assert decode_image(_url(wide)).digest != decode_image(_url(tall)).digest


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("https://example.com/cat.png", "does not fetch"),
        ("/etc/passwd", "does not fetch"),
        ("file:///etc/passwd", "does not fetch"),
        ("data:image/png,rawbytes", "must be base64"),
        ("data:image/png;base64", "must be base64"),
        ("data:image/png;base64,@@@@", "not base64"),
        ("data:image/png;base64,aGVsbG8=", "could not be read"),
        ("data:image/png;base64,", "could not be read"),
    ],
)
def test_anything_but_an_image_in_a_base64_data_url_is_refused(
    url: str, reason: str
) -> None:
    with pytest.raises(ImageRefusedError, match=reason):
        decode_image(url)


def test_a_truncated_image_is_refused() -> None:
    url = _url(_noise(64, 64, seed=3))
    header, _, payload = url.partition(",")
    cut = base64.b64encode(base64.b64decode(payload)[:200]).decode()
    with pytest.raises(ImageRefusedError, match="could not be read"):
        decode_image(f"{header},{cut}")


PAD = 50


def test_the_cache_key_tells_apart_prompts_that_differ_only_in_an_image() -> None:
    one, other = (
        decode_image(_url(_noise(8, 8, 4))),
        decode_image(_url(_noise(8, 8, 5))),
    )
    tokens = [1, 2, *[PAD] * 4, 3, 4]
    with_one = prefix_cache_key(tokens, [(2, 4, one)])
    again = prefix_cache_key(tokens, [(2, 4, one)])
    with_other = prefix_cache_key(tokens, [(2, 4, other)])

    assert with_one.dtype == np.int64
    assert (with_one[2:6] < 0).all()
    assert with_one[:2].tolist() == [1, 2]
    assert with_one[6:].tolist() == [3, 4]
    np.testing.assert_array_equal(with_one, again)
    # As the prefix cache compares them: the same up to the image, and no further
    assert _shared(with_one, again) == len(tokens)
    assert _shared(with_one, with_other) == 2


def test_the_cache_key_of_two_images_follows_each() -> None:
    one, other = (
        decode_image(_url(_noise(8, 8, 6))),
        decode_image(_url(_noise(8, 8, 7))),
    )
    tokens = [1, *[PAD] * 3, 2, *[PAD] * 3, 9]
    first = prefix_cache_key(tokens, [(1, 3, one), (5, 3, other)])
    second = prefix_cache_key(tokens, [(1, 3, one), (5, 3, one)])
    assert _shared(first, second) == 5


def _shared(a: np.ndarray, b: np.ndarray) -> int:
    import mlx.core as mx

    return get_prefix_length(mx.array(a), mx.array(b))
