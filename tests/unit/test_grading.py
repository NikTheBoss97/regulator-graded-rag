# Author: Nicola Antonello
import json
from pathlib import Path
from typing import Any

import pytest

from regulator_graded_rag.gold import Item
from regulator_graded_rag.grading import (
    Unanswerable,
    score_generation,
    score_lines,
    summarize_answers,
)


def _item(
    id: str, type: str, answer: str, cites: tuple[str, ...], date: str = "2024-05-01"
) -> Item:
    if type == "unanswerable":
        return Item(
            id, "q", type, "", ("searched",), "", "", "dev", "owner", "owner", "2025"
        )
    source = "https://web.archive.org/x"
    return Item(
        id, "q", type, answer, cites, date, source, "dev", "PHMSA", "owner", "2025"
    )


def _line(
    id: str,
    raw: str | None,
    final: str | None,
    outcome: str,
    checks: tuple[dict[str, Any], ...] = (),
    words: int = 500,
) -> dict[str, Any]:
    return {
        "id": id,
        "words": words,
        "checks": list(checks),
        "raw_verdict": raw,
        "final_verdict": final,
        "outcome": outcome,
    }


def _write_run(
    folder: Path, lines: list[dict[str, Any]], mode: str = "oracle", cutoff: str = ""
) -> Path:
    folder.mkdir(exist_ok=True)
    run = {
        "stage": "generation",
        "mode": mode,
        "gold": {"version": "g1"},
        "cutoff": {"date": cutoff, "source": "the model card"},
    }
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (folder / "questions.jsonl").write_text(text, encoding="utf-8")
    return folder


QUOTE_A = {
    "passage_id": "172.401:1",
    "given": True,
    "found": True,
    "words": 7,
    "reason": None,
}
MISSED_B = {
    "passage_id": "172.402:1",
    "given": True,
    "found": False,
    "words": 0,
    "reason": "text not found",
}
QUOTE_C = {
    "passage_id": "171.8:1",
    "given": True,
    "found": True,
    "words": 6,
    "reason": None,
}
QUOTE_U1 = {
    "passage_id": "171.1:1",
    "given": True,
    "found": True,
    "words": 5,
    "reason": None,
}
SHORT_U1 = {
    "passage_id": "171.1:2",
    "given": True,
    "found": True,
    "words": 2,
    "reason": "too few words",
}

ITEMS = [
    _item("A", "lookup", "yes", ("172.401(a)",)),
    _item("B", "lookup", "no", ("172.402",)),
    _item("C", "multi_passage", "yes", ("173.1", "173.2(b)")),
    _item("D", "table", "no", ("172.101",)),
    _item("U-1", "unanswerable", "", ()),
    _item("U-2", "unanswerable", "", ()),
]
LINES = [
    _line("A", "yes", "yes", "answer", (QUOTE_A,)),
    _line("B", "no", "not_covered", "gated", (MISSED_B,)),
    _line("C", "yes", "yes", "answer", (QUOTE_C,)),
    _line("D", None, None, "format_failure"),
    _line("U-1", "yes", "yes", "answer", (QUOTE_U1, SHORT_U1)),
    _line("U-2", None, None, "refusal"),
]


def test_a_hand_worked_run_scores_as_expected() -> None:
    # A is supported; B's correct "no" is gated; C is right but quotes an uncited
    # section; D's format failure stays in every denominator as wrong.
    scores, unanswerable = score_lines("oracle", ITEMS, LINES)
    overall = summarize_answers(scores)[0]
    assert (overall.n, overall.supported, overall.accuracy, overall.raw_accuracy) == (
        4,
        0.25,
        0.5,
        0.75,
    )
    assert (overall.decline_rate, overall.precision, overall.recall) == (
        0.25,
        0.5,
        0.25,
    )
    assert overall.u == pytest.approx(2 / 3)
    assert overall.u1 == overall.u2 == pytest.approx(1 / 3)
    assert overall.outcomes == {"answer": 2, "gated": 1, "format_failure": 1}
    assert unanswerable == Unanswerable(
        n=2, false_answers=1, false_answer_rate=0.5, format_failures=0, refusals=1
    )


def test_rows_follow_the_type_order() -> None:
    scores, _ = score_lines("oracle", ITEMS, LINES)
    rows = summarize_answers(scores)
    assert [(row.type, row.n) for row in rows] == [
        ("all", 4),
        ("table", 1),
        ("multi_passage", 1),
        ("lookup", 2),
    ]


def test_rescoring_at_one_and_ten_words_moves_the_gate() -> None:
    # A's quote has seven words after the heading: enough at one and five, not at ten.
    for min_words, supported, outcome in (
        (1, 1, "answer"),
        (5, 1, "answer"),
        (10, 0, "gated"),
    ):
        scores, _ = score_lines("oracle", ITEMS, LINES, min_words)
        assert (scores[0].id, scores[0].supported, scores[0].outcome) == (
            "A",
            supported,
            outcome,
        )
    # U-1's five-word quote no longer lets its false answer through at ten.
    _, unanswerable = score_lines("oracle", ITEMS, LINES, 10)
    assert unanswerable.false_answers == 0


def test_closed_book_runs_have_no_supported_verdict() -> None:
    # Without passages a quote is ignored, even one recorded as verified.
    lines = [
        _line("A", "yes", "yes", "answer", (QUOTE_A,)),
        _line("B", "not_covered", "not_covered", "declined"),
        _line("C", "no", "no", "answer"),
        _line("D", None, None, "format_failure"),
        _line("U-1", "no", "no", "answer"),
        _line("U-2", None, None, "refusal"),
    ]
    scores, unanswerable = score_lines("closed_book", ITEMS, lines)
    a = scores[0]
    assert (a.correct, a.supported, a.verified, a.precision, a.recall) == (
        1,
        None,
        0,
        None,
        None,
    )
    overall = summarize_answers(scores)[0]
    assert (overall.supported, overall.precision, overall.recall) == (None, None, None)
    assert (overall.u, overall.u1, overall.u2) == (None, None, None)
    assert (overall.accuracy, overall.raw_accuracy, overall.decline_rate) == (
        0.25,
        0.25,
        0.25,
    )
    assert unanswerable.false_answers == 1


def test_the_unsupported_shares_are_undefined_without_a_raw_correct_answer() -> None:
    # A's wrong "no" quotes the cited section: a verified quote never makes a wrong
    # verdict supported.
    lines = [
        _line("A", "no", "no", "answer", (QUOTE_A,)),
        _line("B", "yes", "not_covered", "gated", (MISSED_B,)),
    ]
    scores, _ = score_lines("oracle", ITEMS[:2], lines)
    overall = summarize_answers(scores)[0]
    assert (overall.supported, overall.raw_accuracy) == (0.0, 0.0)
    assert (overall.u, overall.u1, overall.u2) == (None, None, None)


def test_a_run_without_unanswerable_items_has_no_false_answer_rate() -> None:
    _, unanswerable = score_lines("oracle", ITEMS[:4], LINES[:4])
    assert unanswerable == Unanswerable(
        n=0, false_answers=0, false_answer_rate=None, format_failures=0, refusals=0
    )


@pytest.mark.parametrize(
    "forged",
    [
        # B's only quote was not found, so the rule gates its "no".
        _line("B", "no", "no", "answer", (MISSED_B,)),
        # A format failure has no verdict for the rule to turn into a decline.
        _line("D", None, "not_covered", "declined"),
    ],
)
def test_a_stored_final_verdict_the_rule_does_not_give_is_refused(
    forged: dict[str, Any],
) -> None:
    lines = [forged if line["id"] == forged["id"] else line for line in LINES]
    with pytest.raises(ValueError, match=f"^{forged['id']} stores"):
        score_lines("oracle", ITEMS, lines)


def test_scores_json_holds_the_summary_and_its_breakdowns(tmp_path: Path) -> None:
    folder = _write_run(tmp_path, LINES)
    written = score_generation(folder, ITEMS, "g1")
    assert json.loads((folder / "scores.json").read_text(encoding="utf-8")) == written
    assert written["gold_version"] == "g1"
    assert [row["id"] for row in written["per_question"]] == ["A", "B", "C", "D"]
    assert written["summary"][0]["supported"] == 0.25
    assert written["unanswerable"]["false_answer_rate"] == 0.5
    # Only answerable items' quotes count: B's quote was not found.
    assert written["quote_failures"] == {"text not found": 1}
    assert written["rescored"]["1"]["supported"] == 0.25
    assert written["rescored"]["10"]["supported"] == 0.0


def test_prompt_length_bins_split_at_2000_and_10000(tmp_path: Path) -> None:
    items = [_item(f"L{n}", "lookup", "yes", ("172.401",)) for n in range(4)]
    sizes = (1999, 2000, 9999, 10000)
    lines = [
        _line(f"L{n}", "yes", "yes", "answer", (QUOTE_A,), words)
        for n, words in enumerate(sizes)
    ]
    written = score_generation(_write_run(tmp_path, lines), items, "g1")
    bins = {label: row["n"] for label, row in written["by_length"].items()}
    assert bins == {"under_2000": 1, "2000_to_9999": 2, "10000_or_more": 1}


def test_only_oracle_runs_are_binned_by_length(tmp_path: Path) -> None:
    written = score_generation(
        _write_run(tmp_path, LINES, mode="end_to_end"), ITEMS, "g1"
    )
    assert written["by_length"] is None


def test_letters_after_the_cutoff_are_scored_apart(tmp_path: Path) -> None:
    items = [
        _item("Jan", "lookup", "yes", ("172.401",), "2025-01-31"),
        _item("Feb", "lookup", "no", ("172.401",), "2025-02-01"),
    ]
    lines = [
        _line("Jan", "yes", "yes", "answer", (QUOTE_A,)),
        _line("Feb", "yes", "yes", "answer", (QUOTE_A,)),
    ]
    written = score_generation(
        _write_run(tmp_path, lines, cutoff="2025-01"), items, "g1"
    )
    # Only February's letter comes after January 2025, and its answer is wrong.
    after = written["after_cutoff"]
    assert (after["n"], after["accuracy"]) == (1, 0.0)


def test_no_letters_are_scored_apart_without_a_cutoff_or_after_it(
    tmp_path: Path,
) -> None:
    written = score_generation(_write_run(tmp_path / "none", LINES), ITEMS, "g1")
    assert written["after_cutoff"] is None
    late = _write_run(tmp_path / "late", LINES, cutoff="2030-01")
    assert score_generation(late, ITEMS, "g1")["after_cutoff"] is None


def test_a_cutoff_that_is_not_a_year_and_month_is_refused(tmp_path: Path) -> None:
    folder = _write_run(tmp_path, LINES, cutoff="2025-01-15")
    with pytest.raises(ValueError, match="cutoff"):
        score_generation(folder, ITEMS, "g1")


def test_scores_refuse_another_gold_version_or_item_set(tmp_path: Path) -> None:
    folder = _write_run(tmp_path, LINES)
    with pytest.raises(ValueError, match="gold set"):
        score_generation(folder, ITEMS, "g2")
    with pytest.raises(ValueError, match="differ"):
        score_generation(folder, ITEMS[:5], "g1")
    assert not (folder / "scores.json").exists()
