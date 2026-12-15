# Author: Nicola Antonello
import json
from pathlib import Path
from typing import Any

import pytest

from regulator_graded_rag import contexts
from regulator_graded_rag.bm25 import Hit
from regulator_graded_rag.contexts import ROWS, Context, Contexts, source_hits
from regulator_graded_rag.gold import Item
from regulator_graded_rag.prompts import Given

CORPUS = "c" * 64
GOLD = "g" * 64
# Three sections as the index holds them: (ordinal, id, kind, text), in ordinal order.
# 171.8 has a small table; 172.3 sorts after 172.101 as text but comes before it in the
# regulations; 172.101's table has more rows than an oracle prompt takes.
UNITS: dict[str, list[tuple[int, str, str, str]]] = {
    "171.8": [
        (1, "171.8:1", "text", "§ 171.8 Definitions."),
        (2, "171.8:2", "text", "Bulk packaging means a packaging."),
        (3, "171.8:3", "row", "Term: a"),
        (4, "171.8:4", "row", "Term: b"),
    ],
    "172.3": [(5, "172.3:1", "text", "§ 172.3 Applicability.")],
    "172.101": [
        (10, "172.101:1", "text", "§ 172.101 Purpose and use of the table."),
        (11, "172.101:2", "text", "The table lists materials."),
    ]
    + [(11 + n, f"172.101:{n + 2}", "row", f"Row {n}") for n in range(1, ROWS + 3)],
}
# The table's rows by score for the question: the best are not in regulation order.
BEST = ["172.101:14", "172.101:3", "172.101:9"] + [
    f"172.101:{n}" for n in range(4, 14) if n != 9
]


class FakeBM25:
    def __init__(self, conn: object, *, corpus_version: str, schema: str) -> None:
        assert corpus_version == CORPUS

    def section_rows(self, question: str, unit: str) -> list[Hit]:
        assert unit == "172.101", "a small table needs no scores"
        scored = [Hit(p, 10.0 - i) for i, p in enumerate(BEST)]
        rest = [p for _, p, kind, _ in UNITS[unit] if kind == "row" and p not in BEST]
        return scored + [Hit(p, 0.0) for p in rest]


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    def unit_passages(
        conn: object, unit: str, schema: str
    ) -> list[tuple[int, str, str, str]]:
        return UNITS.get(unit, [])

    def passage_texts(conn: object, ids: list[str], schema: str) -> list[str]:
        return [f"text of {passage}" for passage in ids]

    monkeypatch.setattr(contexts, "BM25", FakeBM25)
    monkeypatch.setattr(contexts, "unit_passages", unit_passages)
    monkeypatch.setattr(contexts, "passage_texts", passage_texts)


def item(item_id: str, evidence: tuple[str, ...], kind: str = "multi_passage") -> Item:
    return Item(
        id=item_id,
        question="May acetone travel by air?",
        type=kind,
        answer="" if kind == "unanswerable" else "yes",
        evidence=evidence,
        letter_date="" if kind == "unanswerable" else "2020-01-02",
        source="" if kind == "unanswerable" else "https://web.archive.org/x",
        split="dev",
        written_by="PHMSA",
        verified="owner",
        edition="2025",
    )


def ranked(n: int) -> list[tuple[str, float]]:
    # IDs in an order unlike their sort order, scores falling.
    return [(f"{900 - i}.1:{i}", 5.0 - i / 10) for i in range(n)]


def made(hits: dict[str, list[tuple[str, float]]] | None, k: int) -> Contexts:
    return Contexts(object(), corpus_version=CORPUS, hits=hits, k=k)  # type: ignore[arg-type]


@pytest.mark.usefixtures("stand_ins")
def test_closed_book_gives_no_passages() -> None:
    assert made(None, 10).for_item(item("20-0001-Q1", ("171.8",)), "closed_book") == (
        Context((), ())
    )


@pytest.mark.usefixtures("stand_ins")
def test_end_to_end_gives_the_top_k_in_rank_order() -> None:
    hits = ranked(50)
    context = made({"20-0001-Q1": hits}, 3).for_item(
        item("20-0001-Q1", ("171.8",)), "end_to_end"
    )
    top = [passage for passage, _ in hits[:3]]
    assert [g.passage_id for g in context.given] == top
    assert context.given[0] == Given(top[0], f"text of {top[0]}")
    assert context.hits == tuple(hits)


@pytest.mark.usefixtures("stand_ins")
def test_an_unanswerable_oracle_item_gets_the_top_ten() -> None:
    # It cites no section, so it gets the end-to-end passages: the top k, which every
    # oracle config sets to 10.
    hits = ranked(12)
    unanswerable = item("U-1", ("searched 171.8",), kind="unanswerable")
    context = made({"U-1": hits}, 10).for_item(unanswerable, "oracle")
    assert [g.passage_id for g in context.given] == [p for p, _ in hits[:10]]
    assert context.hits == tuple(hits)


@pytest.mark.usefixtures("stand_ins")
def test_an_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown mode 'oracle '"):
        made({"20-0001-Q1": ranked(50)}, 10).for_item(
            item("20-0001-Q1", ("171.8",)), "oracle "
        )


@pytest.mark.usefixtures("stand_ins")
def test_an_item_missing_from_the_hits_is_refused() -> None:
    with pytest.raises(ValueError, match="20-0002-Q1"):
        made({"20-0001-Q1": ranked(50)}, 10).for_item(
            item("20-0002-Q1", ("171.8",)), "end_to_end"
        )
    unanswerable = item("U-1", ("searched 171.8",), kind="unanswerable")
    with pytest.raises(ValueError, match="U-1"):
        made(None, 10).for_item(unanswerable, "oracle")


@pytest.mark.usefixtures("stand_ins")
def test_an_oracle_item_gets_its_sections_in_regulation_order() -> None:
    # The sections come as the regulations print them, not as cited or as text sorts
    # them: 171.8 whole with its two rows, 172.3, then 172.101's text and its ten best
    # rows, by ordinal.
    cited = ("172.101", "172.3", "171.8(Bulk%20packaging)")
    context = made(None, 10).for_item(item("20-0001-Q1", cited), "oracle")
    best = set(BEST[:ROWS])
    expected = [p for _, p, _, _ in UNITS["171.8"] + UNITS["172.3"]] + [
        p for _, p, kind, _ in UNITS["172.101"] if kind == "text" or p in best
    ]
    assert [g.passage_id for g in context.given] == expected
    assert context.given[1] == Given("171.8:2", "Bulk packaging means a packaging.")
    assert context.hits == ()


@pytest.mark.usefixtures("stand_ins")
def test_an_oracle_item_with_no_cited_passage_is_refused() -> None:
    # Asked with no passage, the question would run closed-book inside an oracle run.
    with pytest.raises(ValueError, match="999.1"):
        made(None, 10).for_item(item("20-0001-Q1", ("999.1",)), "oracle")
    with pytest.raises(ValueError, match="999.1"):
        made(None, 10).for_item(item("20-0001-Q1", ("171.8", "999.1(a)")), "oracle")


def run_folder(tmp_path: Path, **changes: Any) -> Path:
    # An untuned run, as BM25's: its record has no tuning.
    run: dict[str, Any] = {
        "stage": "retrieval",
        "status": "complete",
        "split": "dev",
        "corpus_version": CORPUS,
        "gold": {"version": GOLD},
    }
    run.update(changes)
    folder = tmp_path / "2026-11-28-rerank-dev-1"
    folder.mkdir(exist_ok=True)
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    lines = [
        {
            "id": "20-0001-Q1",
            "type": "lookup",
            "hits": [["171.8:2", 2.5], ["171.8:1", 1]],
        },
        {"id": "U-1", "type": "unanswerable", "hits": [["172.101:1", -0.5]]},
    ]
    (folder / "questions.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    return folder


def test_a_source_run_gives_each_items_ranked_hits(tmp_path: Path) -> None:
    hits = source_hits(
        run_folder(tmp_path), split="dev", corpus_version=CORPUS, gold_version=GOLD
    )
    assert hits == {
        "20-0001-Q1": [("171.8:2", 2.5), ("171.8:1", 1.0)],
        "U-1": [("172.101:1", -0.5)],
    }


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"split": "heldout"}, "split"),
        ({"corpus_version": "d" * 64}, "corpus_version"),
        ({"gold": {"version": "h" * 64}}, "gold.version"),
        ({"status": "running"}, "not complete"),
        ({"stage": "generation"}, "not a retrieval run"),
    ],
)
def test_a_source_run_of_another_split_or_version_is_refused(
    tmp_path: Path, changes: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        source_hits(
            run_folder(tmp_path, **changes),
            split="dev",
            corpus_version=CORPUS,
            gold_version=GOLD,
        )


def test_a_tuned_source_whose_folds_disagree_is_refused(tmp_path: Path) -> None:
    # Items of different folds would get passages reranked to different depths.
    folder = run_folder(tmp_path, tuning={"folds": {"0": 50.0, "1": 30.0}})
    with pytest.raises(ValueError, match="folds"):
        source_hits(folder, split="dev", corpus_version=CORPUS, gold_version=GOLD)
    agreeing = run_folder(tmp_path, tuning={"folds": {"0": 50.0, "1": 50.0}})
    assert source_hits(agreeing, split="dev", corpus_version=CORPUS, gold_version=GOLD)
