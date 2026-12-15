# Author: Nicola Antonello
import pytest

from regulator_graded_rag.answers import (
    Answer,
    FormatError,
    Quote,
    QuoteCheck,
    check_answer,
    check_quote,
    clean,
    decide,
    in_order,
    parse_answer,
)

P = (
    "§ 171.8 Definitions and abbreviations.\n"
    "Bulk packaging means a packaging with a capacity greater than 450 L."
)
GIVEN = {"171.8:1": P}


def _check(text: str) -> QuoteCheck:
    return check_quote(Quote("171.8:1", text), GIVEN)


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        ("haz­mat", "hazmat"),
        ("“so”", '"so"'),
        ("‘so’", "'so'"),
        ("a–b", "a-b"),
        ("a—b", "a-b"),
        ("a−b", "a-b"),
        ("a \n\t b", "a b"),
        ("  a b  ", "a b"),
    ],
)
def test_cleanup_applies_each_rule(text: str, cleaned: str) -> None:
    assert clean(text) == cleaned


def test_five_words_after_the_heading_pass_and_four_fail() -> None:
    assert _check("Bulk packaging means a packaging").verified()
    assert _check("Bulk packaging means a").reason() == "too few words"


def test_a_quote_of_the_heading_alone_fails() -> None:
    # Every passage repeats its heading, so the heading alone supports nothing.
    check = _check("§ 171.8 Definitions and abbreviations.")
    assert (check.found, check.words) == (True, 0)
    assert check.reason() == "too few words"


def test_a_quote_may_run_from_the_heading_into_the_text() -> None:
    check = _check("abbreviations. Bulk packaging means a packaging")
    assert check.words == 5
    assert check.verified()


def test_a_changed_capital_fails() -> None:
    assert _check("bulk packaging means a packaging").reason() == "text not found"


def test_an_ellipsis_fails() -> None:
    assert _check("Bulk packaging means ... 450 L.").reason() == "text not found"


def test_a_quote_from_a_passage_not_given_fails() -> None:
    check = check_quote(Quote("171.9:1", "Bulk packaging means a packaging"), GIVEN)
    assert (check.given, check.reason()) == (False, "passage not given")


def test_curly_quotes_dashes_and_line_breaks_in_a_quote_still_match() -> None:
    passage = (
        "§ 171.8 Definitions and abbreviations.\n"
        'The term "bulk packaging" means a packaging - other than a vessel.'
    )
    quote = "“bulk packaging” means a packaging — other\nthan"
    check = check_quote(Quote("171.8:2", quote), {"171.8:2": passage})
    assert (check.found, check.words) == (True, 8)


def test_the_best_occurrence_counts() -> None:
    # The phrase first occurs in the heading, where none of its words count, and
    # again in the text, where all five do.
    passage = (
        "§ 173.1 Purpose and scope of this part.\n"
        "This part prescribes the purpose and scope of this part for shippers."
    )
    check = check_quote(
        Quote("173.1:1", "and scope of this part"), {"173.1:1": passage}
    )
    assert check.words == 5


def test_only_the_first_three_quotes_are_checked() -> None:
    quotes = tuple(Quote(f"171.8:{n}", "Bulk packaging") for n in range(1, 5))
    checks = check_answer(Answer(quotes, "Because.", "yes"), GIVEN)
    assert [check.passage_id for check in checks] == ["171.8:1", "171.8:2", "171.8:3"]


def test_a_full_answer_parses() -> None:
    raw = (
        '{"quotes": [{"passage_id": "171.8:1", "text": "Bulk packaging means"}],'
        ' "explanation": "It says so.", "verdict": "yes"}'
    )
    assert parse_answer(raw) == Answer(
        (Quote("171.8:1", "Bulk packaging means"),), "It says so.", "yes"
    )


def test_an_empty_quote_list_parses() -> None:
    raw = (
        '{"quotes": [], "explanation": "Nothing covers it.", "verdict": "not_covered"}'
    )
    assert parse_answer(raw) == Answer((), "Nothing covers it.", "not_covered")


@pytest.mark.parametrize(
    "raw",
    [
        "yes",
        '{"quotes": [',
        '{"quotes": [], "explanation": "x", "verdict": "no", "extra": 1}',
        '{"quotes": [], "verdict": "no"}',
        '{"quotes": [], "explanation": "x", "verdict": "maybe"}',
        '{"quotes": "none", "explanation": "x", "verdict": "no"}',
        '{"quotes": [{"passage_id": "171.8:1"}], "explanation": "x", "verdict": "no"}',
        (
            '{"quotes": [{"passage_id": "171.8:1", "text": 5}], "explanation": "x",'
            ' "verdict": "no"}'
        ),
        '{"quotes": ["171.8:1"], "explanation": "x", "verdict": "no"}',
        '{"quotes": [], "explanation": null, "verdict": "no"}',
        '[{"quotes": [], "explanation": "x", "verdict": "no"}]',
    ],
)
def test_parse_refuses_answers_outside_the_schema(raw: str) -> None:
    with pytest.raises(FormatError):
        parse_answer(raw)


def test_in_order_reads_the_field_order() -> None:
    assert in_order('{"quotes": [], "explanation": "x", "verdict": "no"}')
    assert not in_order('{"verdict": "no", "quotes": [], "explanation": "x"}')


VERIFIED = QuoteCheck("171.8:1", given=True, found=True, words=5)
NOT_FOUND = QuoteCheck("171.8:1", given=True, found=False, words=0)


@pytest.mark.parametrize(
    ("mode", "raw_verdict", "checks", "decided"),
    [
        ("oracle", "yes", [NOT_FOUND, VERIFIED], ("yes", "answer")),
        ("oracle", "yes", [NOT_FOUND], ("not_covered", "gated")),
        ("end_to_end", "no", [], ("not_covered", "gated")),
        ("oracle", "not_covered", [NOT_FOUND], ("not_covered", "declined")),
        ("closed_book", "no", [], ("no", "answer")),
        ("closed_book", "not_covered", [], ("not_covered", "declined")),
    ],
)
def test_the_decline_rule(
    mode: str, raw_verdict: str, checks: list[QuoteCheck], decided: tuple[str, str]
) -> None:
    assert decide(raw_verdict, checks, mode) == decided
