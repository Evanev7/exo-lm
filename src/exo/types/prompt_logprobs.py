"""What a request that asked for prompt log-probabilities is told of its prompt: at each
position after the first, how likely the model found the prompt's own token there, given the
tokens before it, and which tokens it found likeliest."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenLogprob:
    token_id: int
    logprob: float
    # Its place among the whole vocabulary at the position, from 1 for the likeliest. For the
    # prompt's own token, how many tokens are at least as likely as it, itself included; for
    # one of the likeliest, its place in their list. The two differ only for tokens tied.
    rank: int
    # The token alone, decoded
    text: str


@dataclass(frozen=True, slots=True)
class PromptPositionLogprobs:
    """One position of the prompt, after the first"""

    # The prompt's own token at this position
    token: TokenLogprob
    # The likeliest tokens at this position, the likeliest first; it may hold `token` too
    top: list[TokenLogprob]
