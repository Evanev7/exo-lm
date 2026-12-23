"""A request's media, as the engine runs a prompt that has any: what a model's family gives
it.

A prompt of text is its tokens, and the model's call takes nothing else. One with media
takes more, and what it takes is the family's: rows of a tower in place of some tokens'
embeddings, positions of their own, a mask. The engine asks for it a chunk at a time
(MediaPrompt.model_inputs) and passes it to the model's call as it is, so nothing in the
engine knows what any family's model takes (exo.engine.generator.media_prefill).

Everything else of a request is unchanged. The prompt is rendered by the chat template,
which writes a placeholder where each medium is; the family turns each placeholder into
the medium's own tokens (MediaModel.prompt), which depend on little of it (an image's
size), so the prompt's length, and what the prefix cache holds of it, are known before
any tower runs.

Images are the one kind there is (exo.engine.images). Another (a model with an audio
tower) is another field of RequestMedia and another PromptMedium: the route is the same.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import mlx.core as mx
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from exo.engine.images import PromptImage


class MediaRefusedError(ValueError):
    """A medium, or a prompt's media, that the engine or the model can't take, for the
    reason it is raised with: the request is at fault."""


class PromptMedium(Protocol):
    """One medium of a request."""

    @property
    def digest(self) -> bytes:
        """Of its content: the same for the same content from another file."""
        ...

    @property
    def cache_id(self) -> int:
        """What the prefix cache's key has in place of its tokens: negative, where no
        token id is, and within an int64."""
        ...


@dataclass(frozen=True)
class RequestMedia:
    """A request's media: each kind's, in the order its placeholders are in the prompt."""

    images: Sequence["PromptImage"] = ()

    def __bool__(self) -> bool:
        return bool(self.images)


def prefix_cache_key(
    tokens: Sequence[int] | npt.NDArray[np.int64],
    spans: Sequence[tuple[int, int, PromptMedium]],
) -> npt.NDArray[np.int64]:
    """A prompt's tokens with each medium's put for its cache id. A span is a medium's
    first position, how many positions it takes, and the medium.

    A medium is a run of one token id in a prompt, the same run for every one of its
    size, so two prompts that differ only in an image have the same tokens. With this
    key they stop matching where the image is."""
    key = np.array(tokens, dtype=np.int64)
    for start, length, medium in spans:
        assert start >= 0 and start + length <= len(key), (start, length, len(key))
        key[start : start + length] = medium.cache_id
    return key


class MediaPrompt(Protocol):
    """One request's prompt, with its media."""

    @property
    def tokens(self) -> Sequence[int]:
        """The prompt's tokens, each medium's placeholder replaced by its own."""
        ...

    @property
    def cache_key(self) -> npt.NDArray[np.int64]:
        """What the prefix cache compares the prompt by: its tokens, with each medium's
        cache_id where its tokens are (PromptMedium)."""
        ...

    @property
    def position_gap(self) -> int:
        """What the positions of the tokens after the prompt are behind the cache's by:
        the decode batch's position_gap for the request."""
        ...

    def model_inputs(self, start: int, end: int) -> Mapping[str, mx.array | int]:
        """What the model's call takes besides `tokens[start:end]` and the cache, when the
        cache holds the prompt up to `start`: its keyword arguments. Empty for a run of
        text that the model takes as it takes any text."""
        ...

    def ends_in_text(self, tokens: int) -> bool:
        """Whether the prompt's last `tokens` tokens are text the model takes with no
        inputs but, at most, the position gap: the decode batch feeds them as it feeds
        sampled tokens."""
        ...


class MediaModel(Protocol):
    """What a loaded model's family does with a request's media."""

    def prompt(self, tokens: Sequence[int], media: RequestMedia) -> MediaPrompt:
        """The prompt of a request: its template's tokens, with a placeholder for each
        medium, and the media. Raises MediaRefusedError for a prompt whose placeholders
        are not its media, or for a medium the model does not take."""
        ...
