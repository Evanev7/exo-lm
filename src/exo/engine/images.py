"""A request's images, read from the data URLs they come as.

An image comes as a base64 data URL and nothing else. The engine fetches nothing: it runs
where the model's weights are, which is not a place to make requests from at a client's
word, and on more than one rank every rank must read the same bytes.
"""

import base64
import binascii
import hashlib
import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from exo.engine.media import MediaRefusedError

# The most pixels an image may have: a small file can say it is far larger, and reading it
# takes three bytes a pixel. Well past what any model here keeps of an image.
MAX_IMAGE_PIXELS = 64_000_000


class ImageRefusedError(MediaRefusedError):
    """An image the engine can't take, for the reason it is raised with."""


@dataclass(frozen=True)
class PromptImage:
    """An image of a request."""

    # RGB
    image: Image.Image
    # Of its size and pixels: the same for the same picture from another file
    digest: bytes

    @property
    def cache_id(self) -> int:
        """What the prefix cache's key has in place of the image's tokens: negative, and
        within an int64."""
        return -1 - int.from_bytes(self.digest[:7])


def _rgb(data: bytes) -> Image.Image:
    # Opening reads the file's header: its size is known before a pixel is decoded
    with Image.open(io.BytesIO(data)) as source:
        width, height = source.size
        if width * height > MAX_IMAGE_PIXELS:
            raise ImageRefusedError(
                f"An image may have at most {MAX_IMAGE_PIXELS} pixels; this one is "
                f"{width}x{height}."
            )
        return source.convert("RGB")


def decode_image(url: str) -> PromptImage:
    """The image of a base64 data URL. Raises ImageRefusedError for anything else, and for
    data that is not an image Pillow reads."""
    if not url.startswith("data:"):
        raise ImageRefusedError(
            "An image must be a base64 data URL (data:image/png;base64,...): "
            "the engine does not fetch images."
        )
    header, comma, payload = url.partition(",")
    if not comma or not header.endswith(";base64"):
        raise ImageRefusedError(
            "An image's data URL must be base64 (data:...;base64,)."
        )
    try:
        data = base64.b64decode(payload, validate=True)
    except binascii.Error as error:
        raise ImageRefusedError(
            f"An image's data URL is not base64: {error}."
        ) from None
    try:
        image = _rgb(data)
    except ImageRefusedError:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        ValueError,
    ) as error:
        raise ImageRefusedError(f"An image could not be read: {error}.") from None
    digest = hashlib.sha256()
    digest.update(f"{image.width}x{image.height}:".encode())
    digest.update(image.tobytes())
    return PromptImage(image=image, digest=digest.digest())
