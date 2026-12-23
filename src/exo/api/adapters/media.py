"""What the API adapters share of a request's images: each wire format's image parts become
the same thing in a request (exo.types.text_generation.TextGenerationTaskParams).

A message that has an image keeps its content as parts, for the model's chat template: its
text parts, and `{"type": "image"}` where each image is, in order. The images themselves
go in the request's `images`, in the order of those parts over the whole conversation. A
message without one has its text as a string, as it always had.
"""

from collections.abc import Sequence
from http import HTTPStatus
from typing import Any

from fastapi import HTTPException

from exo.types.text_generation import ImageUrl

# Who shows the model a picture: the user, or a tool in its result
_ROLES_WITH_IMAGES = frozenset({"user", "tool"})


def image_url(url: str) -> ImageUrl:
    """An image part's URL, which must be a base64 data URL: the server fetches nothing.
    Whether it holds an image is found when the model's rank reads it."""
    header = url.partition(",")[0]
    if not url.startswith("data:") or not header.endswith(";base64"):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail=(
                "An image must be a base64 data URL (data:image/png;base64,...): "
                "this server does not fetch images."
            ),
        )
    return ImageUrl(url)


def base64_image(data: str, media_type: str = "image/png") -> ImageUrl:
    """The data URL of an image that came as its base64 alone."""
    return ImageUrl(f"data:{media_type};base64,{data}")


def message_content(
    parts: Sequence[str | ImageUrl], role: str, *, joined_by: str = "\n"
) -> tuple[str | list[dict[str, Any]], str, list[ImageUrl]]:
    """A message's content for the chat template, its text alone, and its images, from its
    parts in order (a text part a str, an image part its ImageUrl)."""
    images = [part for part in parts if isinstance(part, ImageUrl)]
    text = joined_by.join(part for part in parts if not isinstance(part, ImageUrl))
    if not images:
        return text, text, []
    if role not in _ROLES_WITH_IMAGES:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail=f"A message of role {role!r} cannot have an image.",
        )
    content: list[dict[str, Any]] = [
        {"type": "image"}
        if isinstance(part, ImageUrl)
        else {"type": "text", "text": part}
        for part in parts
    ]
    return content, text, images
