# Author: Nicola Antonello
"""Reading a model's answer, checking its quotes and applying the decline rule (ADR-0011).

An answer must be JSON in the schema exactly, or it is a format failure. Only its first
three quotes are checked, and a quote is verified when the passage it names was given in
the prompt and its text, after a light cleanup of both, is one continuous span of that
passage with at least five of its words after the passage's first line, the section
heading every passage repeats. The cleanup removes soft hyphens, straightens curly quotes,
turns en and em dashes and the minus sign into hyphens and collapses whitespace; capitals
and every other character must match. In oracle and end-to-end runs a yes or no with no
verified quote becomes not_covered, and the record keeps both; closed-book runs keep the
raw verdict.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from regulator_graded_rag.prompts import MODES, SCHEMA

MAX_QUOTES = 3
MIN_WORDS = 5
OUTCOMES = ("answer", "declined", "gated", "format_failure", "refusal")

_KEYS = list(SCHEMA["properties"])
_QUOTE_KEYS = set(SCHEMA["properties"]["quotes"]["items"]["properties"])
_VERDICTS = SCHEMA["properties"]["verdict"]["enum"]
_MARKS = str.maketrans(
    {
        "­": None,
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "−": "-",
    }
)


class FormatError(ValueError):
    """An answer that is not JSON in the schema."""


@dataclass(frozen=True)
class Quote:
    passage_id: str
    text: str


@dataclass(frozen=True)
class Answer:
    quotes: tuple[Quote, ...]
    explanation: str
    verdict: str


@dataclass(frozen=True)
class QuoteCheck:
    """What checking one quote found: whether its passage was given, whether its text
    is in that passage, and how many of its words lie after the passage's first line."""

    passage_id: str
    given: bool
    found: bool
    words: int

    def reason(self, min_words: int = MIN_WORDS) -> str | None:
        """Why the quote fails at this minimum, or None when it is verified."""
        if not self.given:
            return "passage not given"
        if not self.found:
            return "text not found"
        if self.words < min_words:
            return "too few words"
        return None

    def verified(self, min_words: int = MIN_WORDS) -> bool:
        return self.reason(min_words) is None


def parse_answer(raw: str) -> Answer:
    """The answer in the reply, refused with FormatError unless it is exactly the
    schema: the three keys, each quote's two strings, and a verdict from the enum."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise FormatError(f"not JSON: {error}") from None
    if not isinstance(data, dict) or set(data) != set(_KEYS):
        raise FormatError(f"not an object with exactly the keys {', '.join(_KEYS)}")
    if not isinstance(data["quotes"], list):
        raise FormatError("quotes is not a list")
    quotes = []
    for quote in data["quotes"]:
        if not isinstance(quote, dict) or set(quote) != _QUOTE_KEYS:
            raise FormatError("a quote is not an object with passage_id and text")
        if not isinstance(quote["passage_id"], str) or not isinstance(
            quote["text"], str
        ):
            raise FormatError("a quote's passage_id or text is not a string")
        quotes.append(Quote(quote["passage_id"], quote["text"]))
    if not isinstance(data["explanation"], str):
        raise FormatError("explanation is not a string")
    if data["verdict"] not in _VERDICTS:
        raise FormatError(f"verdict {data['verdict']!r} is not one of the schema's")
    return Answer(tuple(quotes), data["explanation"], data["verdict"])


def in_order(raw: str) -> bool:
    """Whether the reply's top-level keys come in the schema's order."""
    pairs: Any = json.loads(raw, object_pairs_hook=list)
    return isinstance(pairs, list) and [key for key, _ in pairs] == _KEYS


def clean(text: str) -> str:
    """The light cleanup applied to a quote and to its passage before matching."""
    return " ".join(text.translate(_MARKS).split())


def check_quote(quote: Quote, given: Mapping[str, str]) -> QuoteCheck:
    """Check one quote against the corpus passages the prompt gave, by ID. The words
    counted are those of the quote's best occurrence that start after the heading."""
    passage = given.get(quote.passage_id)
    if passage is None:
        return QuoteCheck(quote.passage_id, given=False, found=False, words=0)
    needle, haystack = clean(quote.text), clean(passage)
    if not needle:
        return QuoteCheck(quote.passage_id, given=True, found=True, words=0)
    heading = len(clean(passage.split("\n", 1)[0]))
    starts = [0] + [i + 1 for i, char in enumerate(needle) if char == " "]
    best: int | None = None
    at = haystack.find(needle)
    while at != -1:
        words = sum(at + start >= heading for start in starts)
        best = words if best is None else max(best, words)
        at = haystack.find(needle, at + 1)
    if best is None:
        return QuoteCheck(quote.passage_id, given=True, found=False, words=0)
    return QuoteCheck(quote.passage_id, given=True, found=True, words=best)


def check_answer(answer: Answer, given: Mapping[str, str]) -> tuple[QuoteCheck, ...]:
    """Check the answer's first MAX_QUOTES quotes; later ones are never counted."""
    return tuple(check_quote(quote, given) for quote in answer.quotes[:MAX_QUOTES])


def decide(
    raw_verdict: str,
    checks: Sequence[QuoteCheck],
    mode: str,
    min_words: int = MIN_WORDS,
) -> tuple[str, str]:
    """The final verdict and the outcome: the model's own not_covered is a decline;
    in oracle and end-to-end runs a yes or no without a verified quote is gated to
    not_covered; anything else stands as an answer."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if raw_verdict not in _VERDICTS:
        raise ValueError(f"unknown verdict {raw_verdict!r}")
    if raw_verdict == "not_covered":
        return "not_covered", "declined"
    if mode == "closed_book" or any(check.verified(min_words) for check in checks):
        return raw_verdict, "answer"
    return "not_covered", "gated"
