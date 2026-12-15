# Author: Nicola Antonello
"""Scoring a generation run from the lines it stored (ADR-0012).

Each line keeps the raw verdict, the checks of the quotes and the decision, so a run is
scored again without new calls. The stored decision must be the one the decline rule
gives back; the scores then apply the rule again at a minimum number of words: five for
the main numbers, one and ten to show how much the minimum matters.

On the answerable items, a question is supported when its final verdict is PHMSA's and a
verified quote lies in a section PHMSA cited. Citation precision is the share of verified
quotes in a cited section, averaged over the questions that have one; citation recall is
the share of cited sections with a verified quote, averaged over every question. Of the
raw-correct answers, u is the share not supported, split into u1, with no verified quote,
and u2, whose verified quotes all lie in uncited sections. Format failures and refusals
stay in every denominator, as wrong and unsupported. On the unanswerable items, a final
yes or no is a false answer. Closed-book runs ignore quotes, so they have no supported
verdict, citation scores or u.
"""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from regulator_graded_rag import records
from regulator_graded_rag.answers import MIN_WORDS, OUTCOMES, QuoteCheck, decide
from regulator_graded_rag.gold import TYPES, Item
from regulator_graded_rag.metrics import unit_of

RESCORED = (1, 10)
LENGTHS = ("under_2000", "2000_to_9999", "10000_or_more")
_NO_VERDICT = ("format_failure", "refusal")
_YEAR_MONTH = re.compile(r"\d{4}-\d{2}")


@dataclass(frozen=True)
class AnswerScore:
    id: str
    type: str
    outcome: str
    raw_correct: int
    correct: int
    supported: int | None
    declined: int
    verified: int
    precision: float | None
    recall: float | None
    words: int


@dataclass(frozen=True)
class GenerationSummary:
    type: str
    n: int
    supported: float | None
    accuracy: float
    raw_accuracy: float
    decline_rate: float
    precision: float | None
    recall: float | None
    u: float | None
    u1: float | None
    u2: float | None
    outcomes: dict[str, int]


@dataclass(frozen=True)
class Unanswerable:
    n: int
    false_answers: int
    false_answer_rate: float | None
    format_failures: int
    refusals: int


def _checks(line: Mapping[str, Any]) -> list[QuoteCheck]:
    return [
        QuoteCheck(check["passage_id"], check["given"], check["found"], check["words"])
        for check in line["checks"]
    ]


def _holds(mode: str, line: Mapping[str, Any]) -> bool:
    """Whether the stored decision is the one the rule gives: a line without a raw
    verdict is a format failure or a refusal, with no final verdict."""
    stored = (line["final_verdict"], line["outcome"])
    if line["raw_verdict"] is None:
        return stored[0] is None and stored[1] in _NO_VERDICT
    return decide(line["raw_verdict"], _checks(line), mode) == stored


def _decision(
    mode: str, line: Mapping[str, Any], min_words: int
) -> tuple[str | None, str]:
    if line["raw_verdict"] is None:
        return None, line["outcome"]
    return decide(line["raw_verdict"], _checks(line), mode, min_words)


def _score(
    mode: str,
    item: Item,
    line: Mapping[str, Any],
    decided: tuple[str | None, str],
    min_words: int,
) -> AnswerScore:
    final, outcome = decided
    closed = mode == "closed_book"
    verified = [
        check.passage_id
        for check in ([] if closed else _checks(line))
        if check.verified(min_words)
    ]
    cited = [unit_of(p) for p in verified if unit_of(p) in item.sections]
    correct = int(final == item.answer)
    return AnswerScore(
        id=item.id,
        type=item.type,
        outcome=outcome,
        raw_correct=int(line["raw_verdict"] == item.answer),
        correct=correct,
        supported=None if closed else int(correct == 1 and bool(cited)),
        declined=int(final == "not_covered"),
        verified=len(verified),
        precision=len(cited) / len(verified) if verified else None,
        recall=None if closed else len(set(cited)) / len(item.sections),
        words=line["words"],
    )


def score_lines(
    mode: str,
    items: Sequence[Item],
    lines: Sequence[Mapping[str, Any]],
    min_words: int = MIN_WORDS,
) -> tuple[list[AnswerScore], Unanswerable]:
    """Score each item from its line, with quotes verified at this minimum: the
    answerable items one by one, the unanswerable ones together. Refused unless the
    lines hold exactly these items and store the decisions the rule gives back."""
    if sorted(line["id"] for line in lines) != sorted(item.id for item in items):
        raise ValueError(
            f"the lines hold {len(lines)} questions that differ from the {len(items)}"
            " items: score a complete run of these items"
        )
    for line in lines:
        if not _holds(mode, line):
            raise ValueError(
                f"{line['id']} stores the final verdict {line['final_verdict']!r} and"
                f" the outcome {line['outcome']!r}, which the decline rule does not"
                " give back"
            )
    by_id = {line["id"]: line for line in lines}
    decided = {item.id: _decision(mode, by_id[item.id], min_words) for item in items}
    scores = [
        _score(mode, item, by_id[item.id], decided[item.id], min_words)
        for item in items
        if item.answerable
    ]
    others = [decided[item.id] for item in items if not item.answerable]
    false_answers = sum(final in ("yes", "no") for final, _ in others)
    unanswerable = Unanswerable(
        len(others),
        false_answers,
        false_answers / len(others) if others else None,
        sum(outcome == "format_failure" for _, outcome in others),
        sum(outcome == "refusal" for _, outcome in others),
    )
    return scores, unanswerable


def _mean(values: Sequence[float | None]) -> float | None:
    """The mean of the values that are not None, or None when every one is."""
    present = [value for value in values if value is not None]
    return fmean(present) if present else None


def _row(label: str, scores: Sequence[AnswerScore]) -> GenerationSummary:
    supported = _mean([s.supported for s in scores])
    raw_ok = [s for s in scores if s.raw_correct]
    u = u1 = u2 = None
    if supported is not None and raw_ok:
        u = 1 - sum(s.supported == 1 for s in scores) / len(raw_ok)
        u1 = sum(s.verified == 0 for s in raw_ok) / len(raw_ok)
        u2 = sum(s.verified > 0 and s.precision == 0 for s in raw_ok) / len(raw_ok)
    counts = Counter(s.outcome for s in scores)
    return GenerationSummary(
        label,
        len(scores),
        supported,
        fmean(s.correct for s in scores),
        fmean(s.raw_correct for s in scores),
        fmean(s.declined for s in scores),
        _mean([s.precision for s in scores]),
        _mean([s.recall for s in scores]),
        u,
        u1,
        u2,
        {outcome: counts[outcome] for outcome in OUTCOMES if counts[outcome]},
    )


def summarize_answers(scores: Sequence[AnswerScore]) -> list[GenerationSummary]:
    """The scores over all answerable items, then per question type present, in TYPES
    order; no rows when nothing was scored."""
    if not scores:
        return []
    rows = [_row("all", scores)]
    for kind in TYPES:
        of_kind = [s for s in scores if s.type == kind]
        if of_kind:
            rows.append(_row(kind, of_kind))
    return rows


def _overall(scores: Sequence[AnswerScore]) -> dict[str, Any] | None:
    """The "all" row of these scores, or None when there are none."""
    rows = summarize_answers(scores)
    return asdict(rows[0]) if rows else None


def _length(words: int) -> str:
    if words < 2000:
        return LENGTHS[0]
    return LENGTHS[1] if words < 10000 else LENGTHS[2]


def score_generation(
    folder: Path, items: Sequence[Item], version: str
) -> dict[str, Any]:
    """Score the run in this folder, write its scores.json and return what it holds;
    refused unless the run ran on this version of the gold set, holds exactly these
    items, stores the decisions the rule gives back and states its cutoff as a year
    and month, or not at all."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    ran_on = records.value_at(run, "gold.version")
    if ran_on != version:
        raise ValueError(
            f"{folder.as_posix()} ran on gold set {ran_on}, not {version}: score it"
            " with the items it ran on"
        )
    cutoff = records.value_at(run, "cutoff.date")
    if cutoff and not _YEAR_MONTH.fullmatch(cutoff):
        raise ValueError(
            f"{folder.as_posix()} states the cutoff {cutoff!r}, not YYYY-MM"
        )
    mode = run["mode"]
    text = (folder / "questions.jsonl").read_text(encoding="utf-8")
    lines = [json.loads(line) for line in text.splitlines()]
    scores, unanswerable = score_lines(mode, items, lines)
    answerable = {item.id for item in items if item.answerable}
    failures = Counter(
        reason
        for line in lines
        if line["id"] in answerable
        for check in _checks(line)
        if (reason := check.reason()) is not None
    )
    month = {item.id: item.letter_date[:7] for item in items}
    scored = {
        "gold_version": version,
        "per_question": [asdict(score) for score in scores],
        "summary": [asdict(row) for row in summarize_answers(scores)],
        "unanswerable": asdict(unanswerable),
        "quote_failures": None if mode == "closed_book" else dict(failures),
        "rescored": {
            str(minimum): _overall(score_lines(mode, items, lines, minimum)[0])
            for minimum in RESCORED
        },
        "by_length": None
        if mode != "oracle"
        else {
            label: _overall([s for s in scores if _length(s.words) == label])
            for label in LENGTHS
        },
        "after_cutoff": _overall([s for s in scores if month[s.id] > cutoff])
        if cutoff
        else None,
    }
    records.write_json(folder / "scores.json", scored)
    return scored
