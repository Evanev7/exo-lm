"""exo-lm held against a reference: another implementation of the same model, running the same
weights, behind any server that speaks vLLM's completions API.

The comparison is teacher-forced. Both servers are sent the same token ids, and at many
positions of a prompt each server's log-probabilities for the next token are held against the
other's. Compared generated text, one differing token would make everything after it differ;
compared this way, every position is the same question to both. A long prompt crosses every
sliding window, sparse-attention budget and n-gram threshold a model has, so a path that goes
wrong past one shows up as the positions past it.

exo-lm is always asked once per prompt, for every position (prompt_logprobs). A reference that
reports prompt_logprobs too is asked the same way. One that refuses them is asked once per
sampled position: the prompt up to it, for one token, with the likeliest tokens of that token
(logprobs), which are the next-token distribution at that position.

Nothing here knows which server the reference is. tests/test_reference.py runs it against a
reference named by environment variables; tests/test_reference_selftest.py proves it against
exo-lm itself.
"""

import dataclasses
import json
import math
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import httpx
import numpy as np
from mlx_lm.tokenizer_utils import TokenizerWrapper

# The likeliest tokens each server reports at a position: vLLM's default max_logprobs, and
# the most exo-lm reports (exo.api.types.completions.MAX_LOGPROBS)
TOP_K = 20
# Two top-1 tokens are all but tied when a server holds both among its likeliest, this close
# in log-probability. A served model computes in bfloat16, whose steps at a logit of 16 are
# an eighth, and tests/test_sharding.py sees served models move by a quarter under tensor
# sharding alone. Provisional, until real runs say what two implementations differ by.
NEAR_TIE_LOGPROB = 0.25

# Where a reference without prompt_logprobs is asked (sample_positions). Every position of
# the head, where a model is most sensitive to what it has seen so far.
DENSE_HEAD = 64
# Where real sliding windows and sparse-attention budgets usually sit, and how many positions
# on either side of each are asked: a threshold shows as a jump from one side to the other.
WINDOW_ANCHORS = (128, 256, 512, 1024, 2048, 4096, 8192)
WINDOW_HALF_WIDTH = 4
DEFAULT_MAX_POSITIONS = 160

# The natural-text prompts' lengths, in the model's own tokens
DEFAULT_LENGTHS = (512, 2048, 8192)
# A prompt of random tokens: noise, which a model makes odd guesses at, so it is reported on
# its own and held to nothing
RANDOM_PROMPT_TOKENS = 1024
RANDOM_PROMPT_SEED = 0
NATURAL_TEXT = Path(__file__).parent / "data" / "scandal_in_bohemia.txt"
# The prompt that tells whether a reference reports prompt_logprobs: short, so that a
# refusal is of prompt_logprobs and not of a prompt past the model's context
PROBE_TOKENS = 16
# How much of the natural text both servers are asked to tokenise themselves
TOKENISATION_CHECK_CHARACTERS = 600

# A position's metrics are aggregated in these bands, so that a threshold shows as a band
# that jumps: (name, first position, the position after the last or None)
BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("0-64", 0, 64),
    ("64-512", 64, 512),
    ("512-2048", 512, 2048),
    ("2048+", 2048, None),
)

Mode = Literal["prompt_logprobs", "per_position"]
PromptKind = Literal["natural", "random"]
# How a reference names the likeliest generated tokens: by id, as vLLM's
# return_tokens_as_token_ids makes it ("token_id:N"), or by their text
Keys = Literal["token_id", "text"]
# A token as both sides of a comparison name it: its id, or its text when the reference
# names tokens only by their text
TokenKey = int | str

_TOKEN_ID_KEY = re.compile(r"token_id:(\d+)")


class ComparisonError(Exception):
    """A server answered something the comparison cannot use."""


@dataclass(frozen=True)
class Endpoint:
    """A server's completions API: a client rooted where /v1/completions is, the model as the
    server names it, and what to merge into every request body sent to it, last, so that it
    can change anything the comparison sends."""

    client: httpx.Client
    model: str
    extra: Mapping[str, object] = field(default_factory=dict[str, object])

    def complete(self, body: Mapping[str, object]) -> httpx.Response:
        """A greedy completion of one token: vLLM refuses max_tokens=0 unless the prompt is
        echoed, and the two servers' default temperatures differ."""
        return self.client.post(
            "/v1/completions",
            json={
                "model": self.model,
                "max_tokens": 1,
                "temperature": 0,
                **body,
                **self.extra,
            },
        )


def _ok(response: httpx.Response, asked: str) -> dict[str, Any]:
    if not response.is_success:
        raise ComparisonError(
            f"{asked}: {response.status_code} from {response.url}: {response.text[:2000]}"
        )
    body: dict[str, Any] = response.json()
    return body


def _choice(body: Mapping[str, Any]) -> dict[str, Any]:
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ComparisonError(f"expected one choice, got {choices!r:.500}")
    return cast(dict[str, Any], choices[0])


@dataclass(frozen=True)
class Prompt:
    name: str
    kind: PromptKind
    tokens: list[int]


def natural_text() -> str:
    """The natural-text prompt's text: the data file without the comment lines that say where
    it comes from."""
    lines = NATURAL_TEXT.read_text(encoding="utf-8").splitlines(keepends=True)
    start = 0
    while start < len(lines) and lines[start].startswith("#"):
        start += 1
    return "".join(lines[start:])


def natural_prompts(encoded: Sequence[int], lengths: Sequence[int]) -> list[Prompt]:
    """The natural text's tokens, cut at each length"""
    prompts: list[Prompt] = []
    for length in lengths:
        if length > len(encoded):
            raise ComparisonError(
                f"the natural text is {len(encoded)} tokens of this model's, short of "
                f"{length}: ask for shorter prompts, or add text to {NATURAL_TEXT}"
            )
        prompts.append(Prompt(f"natural-{length}", "natural", list(encoded[:length])))
    return prompts


def random_prompt(
    vocabulary: Sequence[int],
    length: int = RANDOM_PROMPT_TOKENS,
    seed: int = RANDOM_PROMPT_SEED,
    prefix: Sequence[int] = (),
) -> Prompt:
    """`length` tokens: the prefix, which is what the tokenizer puts before any text (a BOS,
    for one that adds it), then tokens drawn from the vocabulary, the same every time"""
    rng = np.random.default_rng(seed)
    drawn = rng.choice(np.asarray(vocabulary), length - len(prefix))
    return Prompt(
        f"random-{length}", "random", [*prefix, *cast(list[int], drawn.tolist())]
    )


def ordinary_token_ids(
    tokenizer: TokenizerWrapper, model_vocabulary: int | None
) -> list[int]:
    """The ids a random prompt is drawn from: the tokenizer's, less its special tokens (a
    random end of turn, or an image placeholder, would ask a model something else), and less
    any the model has no embedding for."""
    vocabulary = tokenizer.get_vocab()
    special = {
        vocabulary[token]
        for token in tokenizer.all_special_tokens
        if token in vocabulary
    }
    added = cast(Mapping[int, Any], tokenizer.added_tokens_decoder)
    special |= {
        token_id
        for token_id, token in added.items()
        if cast(bool, getattr(token, "special", False))
    }
    return sorted(
        token_id
        for token_id in set(vocabulary.values()) - special
        if model_vocabulary is None or token_id < model_vocabulary
    )


def model_vocabulary_size(config: Mapping[str, object]) -> int | None:
    """The size of the model's embedding, from its config.json: the language model's own,
    under text_config or llm_config, in a checkpoint that carries more than one."""
    for inner in (config.get("text_config"), config.get("llm_config")):
        if isinstance(inner, Mapping) and isinstance(inner.get("vocab_size"), int):
            return cast(int, inner["vocab_size"])
    size = config.get("vocab_size")
    return size if isinstance(size, int) else None


def sample_positions(
    length: int, max_positions: int = DEFAULT_MAX_POSITIONS
) -> list[int]:
    """The positions of a prompt of this many tokens at which a reference without
    prompt_logprobs is asked for the next token: every one of the head, the positions around
    each anchor, and the last; then positions spaced evenly in log up to the cap. When the
    head and the windows alone come to more than the cap, they are thinned evenly.

    A position p is the distribution of the prompt's token p given those before it, so it is
    from 1 (one token seen) to length - 1."""
    last = length - 1
    if last < 1:
        return []
    wanted = set(range(1, min(DENSE_HEAD, last) + 1))
    for anchor in WINDOW_ANCHORS:
        wanted |= {
            p
            for p in range(anchor - WINDOW_HALF_WIDTH, anchor + WINDOW_HALF_WIDTH + 1)
            if 1 <= p <= last
        }
    wanted.add(last)
    required = sorted(wanted)
    if len(required) >= max_positions:
        picks = np.linspace(0, len(required) - 1, max_positions).round().astype(int)
        return sorted({required[i] for i in picks.tolist()})
    spare = max_positions - len(required)
    rest = set(range(1, last + 1)) - wanted
    if len(rest) <= spare:
        return sorted(wanted | rest)
    # Log-spaced positions fall on the head and on each other, the more the smaller they
    # are: more are spaced than there are places, until enough are new
    count = spare
    while True:
        spaced = np.geomspace(1, last, count).round().astype(int).tolist()
        candidates = sorted(set(cast(list[int], spaced)) - wanted)
        if len(candidates) >= spare:
            break
        count += max(1, spare // 4)
    picks = np.linspace(0, len(candidates) - 1, spare).round().astype(int)
    return sorted(wanted | {candidates[i] for i in cast(list[int], picks.tolist())})


@dataclass(frozen=True)
class NextToken:
    """One server's distribution of the next token at a position, as far as it reported it:
    the likeliest tokens, the highest first, and the log-probability of the prompt's own
    token there, where the server reported it."""

    top: dict[TokenKey, float]
    own: float | None

    def top1(self) -> TokenKey:
        return next(iter(self.top))


def _likeliest(logprobs: Mapping[TokenKey, float], top_k: int) -> dict[TokenKey, float]:
    ordered = sorted(logprobs.items(), key=lambda item: -item[1])
    return dict(ordered[:top_k])


def score_prompt(
    endpoint: Endpoint, tokens: Sequence[int], top_k: int
) -> list[dict[str, Any] | None]:
    """The server's prompt_logprobs for the prompt: None at the first position, then by token
    id the prompt's own token there and the likeliest."""
    body = _ok(
        endpoint.complete({"prompt": list(tokens), "prompt_logprobs": top_k}),
        f"prompt_logprobs of a prompt of {len(tokens)} tokens",
    )
    positions = _choice(body).get("prompt_logprobs")
    if not isinstance(positions, list) or len(positions) != len(tokens):
        raise ComparisonError(
            f"expected prompt_logprobs for {len(tokens)} positions, got "
            f"{type(positions).__name__} of {len(positions) if isinstance(positions, list) else 0}"
        )
    return cast(list[dict[str, Any] | None], positions)


def own_key(position: Mapping[str, Any], own_id: int, keys: Keys) -> TokenKey:
    """How the prompt's own token at a position is named, from exo-lm's prompt_logprobs there:
    by id, or by the text exo-lm decodes it to."""
    if keys == "token_id":
        return own_id
    text: str = position[str(own_id)]["decoded_token"]
    return text


def from_prompt_logprobs(
    position: Mapping[str, Any], own_id: int, top_k: int, keys: Keys
) -> NextToken:
    """A position of prompt_logprobs as a NextToken. By text, tokens that decode alike are
    one, with the highest log-probability among them, as the legacy logprobs of a generated
    token have it."""
    entries = cast(Mapping[str, Mapping[str, Any]], position)
    own_entry = entries.get(str(own_id))
    own = None if own_entry is None else float(own_entry["logprob"])
    likeliest: dict[TokenKey, float] = {
        int(token): float(entry["logprob"])
        for token, entry in entries.items()
        if int(entry["rank"]) <= top_k
    }
    if keys == "token_id":
        return NextToken(_likeliest(likeliest, top_k), own)
    by_text: dict[TokenKey, float] = {}
    for token_id, logprob in likeliest.items():
        text = str(entries[str(token_id)]["decoded_token"])
        by_text[text] = max(by_text.get(text, -math.inf), logprob)
    text_key = own_key(position, own_id, "text")
    if own is not None and text_key in by_text:
        own = max(own, by_text[text_key])
    return NextToken(_likeliest(by_text, top_k), own)


def parse_top_logprobs(
    top: Mapping[str, float], top_k: int
) -> tuple[dict[TokenKey, float], Keys]:
    """The likeliest tokens of a generated token's legacy logprobs, by id where every one is
    named "token_id:N", by text otherwise."""
    matches = [_TOKEN_ID_KEY.fullmatch(token) for token in top]
    if top and all(match is not None for match in matches):
        by_id: dict[TokenKey, float] = {
            int(cast(re.Match[str], match).group(1)): float(logprob)
            for match, logprob in zip(matches, top.values(), strict=True)
        }
        return _likeliest(by_id, top_k), "token_id"
    by_text: dict[TokenKey, float] = {token: float(lp) for token, lp in top.items()}
    return _likeliest(by_text, top_k), "text"


def score_next_token(
    endpoint: Endpoint, prefix: Sequence[int], top_k: int
) -> tuple[dict[TokenKey, float], Keys]:
    """The likeliest next tokens after the prefix, as the server reports the one token it
    generates from it. Asked by id (vLLM's return_tokens_as_token_ids); a server that
    ignores that names them by text."""
    body = _ok(
        endpoint.complete(
            {
                "prompt": list(prefix),
                "logprobs": top_k,
                "return_tokens_as_token_ids": True,
            }
        ),
        f"the next token after {len(prefix)} tokens",
    )
    logprobs = _choice(body).get("logprobs")
    if not isinstance(logprobs, Mapping) or not logprobs.get("top_logprobs"):
        raise ComparisonError(f"no logprobs for the generated token: {body!r:.1000}")
    top = cast(Mapping[str, float], logprobs["top_logprobs"][0])
    return parse_top_logprobs(top, top_k)


def detect_mode(reference: Endpoint, probe: Sequence[int], top_k: int) -> Mode:
    """Whether the reference reports prompt_logprobs: asked once, on a short prompt. A refusal
    (a 4xx) is taken to be of prompt_logprobs only once the same prompt without them is
    answered; a server that answers but leaves them out has none either."""
    response = reference.complete({"prompt": list(probe), "prompt_logprobs": top_k})
    if response.is_success:
        positions = _choice(response.json()).get("prompt_logprobs")
        if isinstance(positions, list) and len(positions) == len(probe):
            return "prompt_logprobs"
        return "per_position"
    if not response.is_client_error:
        _ok(response, "the reference, asked for prompt_logprobs")
    _ok(
        reference.complete({"prompt": list(probe), "logprobs": top_k}),
        "the reference refused prompt_logprobs, and then a completion without them",
    )
    return "per_position"


@dataclass(frozen=True)
class TokenisationCheck:
    """Whether a server tokenises a text as the comparison's own tokenizer does, and by what
    it was seen: the token ids it says it read (vLLM's return_token_ids), the prompt's token
    at every position of its prompt_logprobs, or only how many tokens it read."""

    server: str
    evidence: Literal["prompt_token_ids", "prompt_logprobs", "prompt_tokens"]
    expected: list[int]
    reported: list[int] | int
    matches: bool


def check_tokenisation(
    endpoint: Endpoint,
    server: str,
    text: str,
    expected: Sequence[int],
    *,
    prompt_logprobs: bool,
) -> TokenisationCheck:
    """The text sent as text, and what the server says it read of it held against the ids
    the comparison sends it"""
    body: dict[str, object] = {"prompt": text, "return_token_ids": True}
    if prompt_logprobs:
        body["prompt_logprobs"] = 1
    answer = _ok(endpoint.complete(body), f"{server}, asked to tokenise a text")
    choice = _choice(answer)
    expected = list(expected)
    token_ids = choice.get("prompt_token_ids")
    if isinstance(token_ids, list):
        reported = cast(list[int], token_ids)
        return TokenisationCheck(
            server, "prompt_token_ids", expected, reported, reported == expected
        )
    positions = choice.get("prompt_logprobs")
    if isinstance(positions, list):
        # Each position holds the prompt's token there and the likeliest one; the first
        # holds nothing, so the first token is seen only in the count
        scored = cast(list[Mapping[str, Any] | None], positions)
        seen = [
            token
            for token, position in zip(expected[1:], scored[1:], strict=False)
            if position is not None and str(token) in position
        ]
        matches = len(scored) == len(expected) and seen == expected[1:]
        return TokenisationCheck(server, "prompt_logprobs", expected, seen, matches)
    count = int(answer["usage"]["prompt_tokens"])
    return TokenisationCheck(
        server, "prompt_tokens", expected, count, count == len(expected)
    )


def _kl(reference: NextToken, exo: NextToken, own: TokenKey) -> float:
    """KL(reference || exo-lm) over the tokens either has among its likeliest, each side
    renormalised over them. A token a side did not report is given the lowest
    log-probability it did report, which is as likely as the token could be; the prompt's
    own token is given what the side reported of it, where it did."""
    union = list(reference.top.keys() | exo.top.keys())

    def logprobs(side: NextToken) -> np.ndarray[Any, np.dtype[np.float64]]:
        floor = min(side.top.values())
        values = [
            side.top.get(
                token,
                min(side.own, floor)
                if token == own and side.own is not None
                else floor,
            )
            for token in union
        ]
        array = np.asarray(values, dtype=np.float64)
        return array - float(np.logaddexp.reduce(array))

    p, q = logprobs(reference), logprobs(exo)
    return max(0.0, float(np.sum(np.exp(p) * (p - q))))


def is_near_tie(exo: NextToken, reference: NextToken, margin: float) -> bool:
    """The two top-1 tokens differ, and a side holds both among its likeliest all but tied:
    rounding can tell two such tokens apart either way. (As tests/test_sharding.py's
    _assert_same_up_to_a_near_tie, with a margin for "all but tied".)"""
    one, other = exo.top1(), reference.top1()
    if one == other:
        return False
    return any(
        one in side.top
        and other in side.top
        and abs(side.top[one] - side.top[other]) <= margin
        for side in (exo, reference)
    )


@dataclass(frozen=True)
class PositionResult:
    """Both servers' next token at one position, and how far apart they are"""

    position: int
    exo: NextToken
    reference: NextToken
    own: TokenKey
    agree: bool
    near_tie: bool
    # |Δ logprob| of each token both hold among their likeliest
    abs_deltas: list[float]
    kl: float

    @property
    def own_in_reference_top(self) -> bool:
        return self.own in self.reference.top

    def to_json(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "exo_top1": self.exo.top1(),
            "reference_top1": self.reference.top1(),
            "agree": self.agree,
            "near_tie": self.near_tie,
            "shared": len(self.abs_deltas),
            "abs_delta_max": max(self.abs_deltas, default=None),
            "abs_delta_mean": float(np.mean(self.abs_deltas))
            if self.abs_deltas
            else None,
            "kl": self.kl,
            "own": self.own,
            "own_in_reference_top": self.own_in_reference_top,
            "own_logprob_exo": self.exo.own,
            "own_logprob_reference": self.reference.own,
            "exo_top": [[token, logprob] for token, logprob in self.exo.top.items()],
            "reference_top": [
                [token, logprob] for token, logprob in self.reference.top.items()
            ],
        }


def compare_position(
    position: int,
    exo: NextToken,
    reference: NextToken,
    own: TokenKey,
    near_tie_margin: float = NEAR_TIE_LOGPROB,
) -> PositionResult:
    agree = exo.top1() == reference.top1()
    shared = exo.top.keys() & reference.top.keys()
    return PositionResult(
        position=position,
        exo=exo,
        reference=reference,
        own=own,
        agree=agree,
        near_tie=not agree and is_near_tie(exo, reference, near_tie_margin),
        abs_deltas=[abs(exo.top[token] - reference.top[token]) for token in shared],
        kl=_kl(reference, exo, own),
    )


def _percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarise(results: Sequence[PositionResult]) -> dict[str, Any]:
    """A set of positions' metrics. Top-1 agreement is reported as it is, and without the
    near ties, which are counted apart: those are agreements up to rounding."""
    n = len(results)
    if n == 0:
        return {"positions": 0}
    agree = sum(result.agree for result in results)
    near_ties = sum(result.near_tie for result in results)
    deltas = [delta for result in results for delta in result.abs_deltas]
    kls = [result.kl for result in results]
    own_deltas = [
        abs(result.exo.own - result.reference.own)
        for result in results
        if result.exo.own is not None and result.reference.own is not None
    ]
    return {
        "positions": n,
        "top1_agreement": agree / n,
        "top1_agreement_excluding_near_ties": agree / (n - near_ties)
        if n > near_ties
        else 1.0,
        "near_ties": near_ties,
        "disagreements": n - agree - near_ties,
        "shared_tokens": len(deltas),
        "abs_delta_max": max(deltas, default=None),
        "abs_delta_p99": _percentile(deltas, 99),
        "abs_delta_mean": float(np.mean(deltas)) if deltas else None,
        "kl_mean": float(np.mean(kls)),
        "kl_p99": _percentile(kls, 99),
        "kl_max": max(kls),
        "own_in_reference_top": sum(result.own_in_reference_top for result in results)
        / n,
        "own_compared": len(own_deltas),
        "own_abs_delta_max": max(own_deltas, default=None),
        "own_abs_delta_mean": float(np.mean(own_deltas)) if own_deltas else None,
    }


def _in_band(position: int, first: int, end: int | None) -> bool:
    return first <= position and (end is None or position < end)


@dataclass(frozen=True)
class PromptResult:
    prompt: Prompt
    keys: Keys
    positions: list[PositionResult]

    def summary(self) -> dict[str, Any]:
        return summarise(self.positions)

    def bands(self) -> dict[str, dict[str, Any]]:
        """The summary of each band the prompt reaches"""
        bands: dict[str, dict[str, Any]] = {}
        for name, first, end in BANDS:
            inside = [r for r in self.positions if _in_band(r.position, first, end)]
            if inside:
                bands[name] = summarise(inside)
        return bands

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.prompt.name,
            "kind": self.prompt.kind,
            "length": len(self.prompt.tokens),
            "keys": self.keys,
            "summary": self.summary(),
            "bands": self.bands(),
            "positions": [result.to_json() for result in self.positions],
        }


@dataclass
class Report:
    mode: Mode
    prompts: list[PromptResult]
    # What the run was, as whoever ran it describes it: written into the report as it is
    config: dict[str, Any] = field(default_factory=dict[str, Any])
    tokenisation: list[TokenisationCheck] = field(
        default_factory=list[TokenisationCheck]
    )

    def prompt(self, name: str) -> PromptResult:
        [result] = [result for result in self.prompts if result.prompt.name == name]
        return result

    def to_json(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "mode": self.mode,
            "top_k": TOP_K,
            "near_tie_logprob": NEAR_TIE_LOGPROB,
            "tokenisation": [dataclasses.asdict(check) for check in self.tokenisation],
            "prompts": [result.to_json() for result in self.prompts],
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json()))

    def table(self) -> str:
        """A line for each prompt and each band of it, in columns two spaces apart"""
        columns = [
            ("prompt", 13),
            ("band", 9),
            ("n", 5),
            ("top1", 5),
            ("excl.tie", 8),
            ("ties", 4),
            ("|d| max", 8),
            ("|d| p99", 8),
            ("|d| mean", 8),
            ("KL mean", 8),
            ("KL max", 8),
            ("own@ref", 7),
        ]

        def line(cells: Sequence[str]) -> str:
            return "  ".join(
                cell.ljust(width) if at < 2 else cell.rjust(width)
                for at, (cell, (_, width)) in enumerate(
                    zip(cells, columns, strict=True)
                )
            )

        def number(value: float | None) -> str:
            return "-" if value is None else f"{value:.3g}"

        lines = [
            f"mode {self.mode}, keys by {self._keys()}",
            line([name for name, _ in columns]),
        ]
        for result in self.prompts:
            for band, summary in [("all", result.summary()), *result.bands().items()]:
                lines.append(
                    line(
                        [
                            result.prompt.name,
                            band,
                            str(summary["positions"]),
                            f"{summary['top1_agreement']:.3f}",
                            f"{summary['top1_agreement_excluding_near_ties']:.3f}",
                            str(summary["near_ties"]),
                            number(summary["abs_delta_max"]),
                            number(summary["abs_delta_p99"]),
                            number(summary["abs_delta_mean"]),
                            number(summary["kl_mean"]),
                            number(summary["kl_max"]),
                            f"{summary['own_in_reference_top']:.3f}",
                        ]
                    )
                )
        return "\n".join(lines)

    def _keys(self) -> str:
        return ",".join(sorted({result.keys for result in self.prompts})) or "-"


def compare_prompt(
    exo: Endpoint,
    reference: Endpoint,
    prompt: Prompt,
    *,
    mode: Mode,
    top_k: int = TOP_K,
    max_positions: int = DEFAULT_MAX_POSITIONS,
) -> PromptResult:
    """Both servers' next token at each position of the prompt compared: every position, or
    with a reference asked a position at a time, the sampled ones."""
    tokens = prompt.tokens
    exo_positions = score_prompt(exo, tokens, top_k)

    def exo_at(position: int) -> Mapping[str, Any]:
        scored = exo_positions[position]
        if scored is None:
            raise ComparisonError(f"exo-lm reported nothing at position {position}")
        return scored

    results: list[PositionResult] = []
    if mode == "prompt_logprobs":
        reference_positions = score_prompt(reference, tokens, top_k)
        for position in range(1, len(tokens)):
            scored = reference_positions[position]
            if scored is None:
                raise ComparisonError(
                    f"the reference reported nothing at position {position}"
                )
            own_id = tokens[position]
            results.append(
                compare_position(
                    position,
                    from_prompt_logprobs(exo_at(position), own_id, top_k, "token_id"),
                    from_prompt_logprobs(scored, own_id, top_k, "token_id"),
                    own_id,
                )
            )
        return PromptResult(prompt, "token_id", results)

    seen: set[Keys] = set()
    for position in sample_positions(len(tokens), max_positions):
        top, keys = score_next_token(reference, tokens[:position], top_k)
        seen.add(keys)
        own = own_key(exo_at(position), tokens[position], keys)
        results.append(
            compare_position(
                position,
                from_prompt_logprobs(exo_at(position), tokens[position], top_k, keys),
                NextToken(top, top.get(own)),
                own,
            )
        )
    if len(seen) > 1:
        raise ComparisonError("the reference named tokens by id at some positions only")
    return PromptResult(prompt, seen.pop() if seen else "token_id", results)


def compare(
    exo: Endpoint,
    reference: Endpoint,
    prompts: Sequence[Prompt],
    *,
    mode: Mode | None = None,
    top_k: int = TOP_K,
    max_positions: int = DEFAULT_MAX_POSITIONS,
) -> Report:
    """Every prompt compared, the reference asked as `mode` says or, without one, as it
    turns out to answer (detect_mode)."""
    if mode is None:
        mode = detect_mode(reference, prompts[0].tokens[:PROBE_TOKENS], top_k)
    return Report(
        mode,
        [
            compare_prompt(
                exo,
                reference,
                prompt,
                mode=mode,
                top_k=top_k,
                max_positions=max_positions,
            )
            for prompt in prompts
        ],
    )


def _environment(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


@dataclass(frozen=True)
class ReferenceConfig:
    """A run against a reference, as the environment describes it (tests/test_reference.py
    lists the variables)."""

    url: str
    model: str | None
    mode: Mode | None
    extra: dict[str, object]
    api_key: str | None
    report: Path | None
    lengths: tuple[int, ...]
    max_positions: int
    ranks: int
    sharding: Literal["tensor", "pipeline"]

    @staticmethod
    def is_configured() -> bool:
        return _environment("EXO_LM_REFERENCE_URL") is not None

    @classmethod
    def from_environment(cls) -> "ReferenceConfig":
        url = _environment("EXO_LM_REFERENCE_URL")
        if url is None:
            raise ComparisonError("EXO_LM_REFERENCE_URL is not set")
        mode_name = _environment("EXO_LM_REFERENCE_MODE") or "auto"
        mode: Mode | None
        match mode_name:
            case "auto":
                mode = None
            case "prompt_logprobs" | "per_position":
                mode = mode_name
            case _:
                raise ComparisonError(
                    "EXO_LM_REFERENCE_MODE is auto, prompt_logprobs or per_position, "
                    f"not {mode_name!r}"
                )
        extra_text = _environment("EXO_LM_REFERENCE_EXTRA")
        extra = cast(object, json.loads(extra_text)) if extra_text else {}
        if not isinstance(extra, dict):
            raise ComparisonError("EXO_LM_REFERENCE_EXTRA is a JSON object")
        lengths_text = _environment("EXO_LM_REFERENCE_LENGTHS")
        lengths = (
            tuple(int(length) for length in lengths_text.split(",") if length.strip())
            if lengths_text
            else DEFAULT_LENGTHS
        )
        sharding_name = _environment("EXO_LM_TEST_SHARDING") or "tensor"
        sharding: Literal["tensor", "pipeline"]
        match sharding_name:
            case "tensor" | "pipeline":
                sharding = sharding_name
            case _:
                raise ComparisonError(
                    f"EXO_LM_TEST_SHARDING is tensor or pipeline, not {sharding_name!r}"
                )
        report = _environment("EXO_LM_REFERENCE_REPORT")
        return cls(
            # The client's base is the server's root: /v1 is in the paths asked
            url=url.rstrip("/").removesuffix("/v1"),
            model=_environment("EXO_LM_REFERENCE_MODEL"),
            mode=mode,
            extra=cast(dict[str, object], extra),
            api_key=_environment("EXO_LM_REFERENCE_API_KEY"),
            report=None if report is None else Path(report),
            lengths=lengths,
            max_positions=int(
                _environment("EXO_LM_REFERENCE_POSITIONS") or DEFAULT_MAX_POSITIONS
            ),
            ranks=int(_environment("EXO_LM_TEST_RANKS") or 1),
            sharding=sharding,
        )

    def describe(self) -> dict[str, Any]:
        """The config as the report records it: everything but the key."""
        described = {**vars(self), "report": str(self.report)}
        described["api_key"] = None if self.api_key is None else "(set)"
        return described

    def client(self) -> httpx.Client:
        headers = (
            {} if self.api_key is None else {"Authorization": f"Bearer {self.api_key}"}
        )
        # An 8k-token prompt of a large model, on a busy server
        return httpx.Client(base_url=self.url, headers=headers, timeout=600)


def served_model(client: httpx.Client) -> str:
    """The one model a server serves, from its /v1/models"""
    body = _ok(client.get("/v1/models"), "the reference's models")
    models = [cast(str, model["id"]) for model in body.get("data", [])]
    if len(models) != 1:
        raise ComparisonError(
            f"the reference serves {models}: name one with EXO_LM_REFERENCE_MODEL"
        )
    return models[0]


def failing_positions(result: PromptResult) -> Iterator[dict[str, Any]]:
    """The positions where the top-1 tokens differ beyond a near tie, for an assertion's
    message"""
    for position in result.positions:
        if not position.agree and not position.near_tie:
            yield {
                "position": position.position,
                "exo": list(position.exo.top.items())[:3],
                "reference": list(position.reference.top.items())[:3],
            }
