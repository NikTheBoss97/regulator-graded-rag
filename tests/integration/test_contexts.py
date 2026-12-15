# Author: Nicola Antonello
from itertools import pairwise
from pathlib import Path
from typing import Any

import psycopg
import pytest

from regulator_graded_rag.bm25 import BM25
from regulator_graded_rag.contexts import ROWS, Contexts
from regulator_graded_rag.db import connect, database_url
from regulator_graded_rag.gold import Item, load_items
from regulator_graded_rag.index import unit_passages
from regulator_graded_rag.manifest import Manifest

Conn = psycopg.Connection[tuple[Any, ...]]
DEV = Path(__file__).resolve().parents[2] / "eval" / "dev" / "items.jsonl"

# Written for these tests; none is taken from a letter. Every row of §172.101 repeats
# its column labels, "Passenger aircraft" among them, so only a question without such
# words leaves rows that match nothing.
ACETONE = "What about acetone?"
ENTRY = "May acetone, UN1090, travel on a passenger aircraft?"


def item(evidence: tuple[str, ...], question: str = ENTRY) -> Item:
    return Item(
        id="20-0001-Q1",
        question=question,
        type="multi_passage",
        answer="yes",
        evidence=evidence,
        letter_date="2020-01-02",
        source="https://web.archive.org/x",
        split="dev",
        written_by="PHMSA",
        verified="owner",
        edition="2025",
    )


def test_section_rows_score_every_row_and_zero_without_a_match(
    db: Conn, manifest: Manifest, test_index: str
) -> None:
    bm25 = BM25(db, corpus_version=str(manifest.version), schema=test_index)
    rows = bm25.section_rows(ACETONE, "172.101")
    passages = unit_passages(db, "172.101", test_index)
    assert sorted(hit.passage_id for hit in rows) == sorted(
        passage for _, passage, kind, _ in passages if kind == "row"
    )
    # The same sum as a search of the whole corpus, so the corpus-wide statistics.
    everywhere = {hit.passage_id: hit.score for hit in bm25.search(ACETONE, 20_000)}
    matched = [hit for hit in rows if hit.passage_id in everywhere]
    assert 0 < len(matched) < len(rows)
    for hit in matched:
        assert hit.score == pytest.approx(everywhere[hit.passage_id], rel=1e-12)
    assert all(hit.score == 0.0 for hit in rows if hit.passage_id not in everywhere)
    ordinal = {passage: number for number, passage, _, _ in passages}
    assert rows == sorted(rows, key=lambda hit: (-hit.score, ordinal[hit.passage_id]))


def test_table_rows_tie_exactly_whatever_the_plan(
    db: Conn, manifest: Manifest, test_index: str
) -> None:
    # Postgres sums a row's terms in the order its plan delivers them, so rows with the
    # same terms could score apart in the last bit, and a tie would fall to that noise
    # rather than to corpus order. Every large table an answerable dev item cites is
    # scored once grouping by sorting and once grouping by hashing.
    ordinals: dict[str, dict[str, int]] = {}
    cases = []
    for gold in load_items(DEV):
        for unit in sorted(gold.sections) if gold.answerable else ():
            if unit not in ordinals:
                passages = unit_passages(db, unit, test_index)
                ordinals[unit] = {p: n for n, p, kind, _ in passages if kind == "row"}
            if len(ordinals[unit]) > ROWS:
                cases.append((gold.question, unit))
    assert cases
    scored = []
    for setting in ("SET enable_hashagg = off", "SET enable_sort = off"):
        # A connection each, since a prepared statement keeps the plan it was made with.
        with connect(database_url()) as conn:
            conn.execute(setting)
            bm25 = BM25(conn, corpus_version=str(manifest.version), schema=test_index)
            scored.append([bm25.section_rows(q, unit) for q, unit in cases])
    assert scored[0] == scored[1]
    for (_, unit), found in zip(cases, scored[0], strict=True):
        for a, b in pairwise(found):
            assert a.score == b.score or a.score != pytest.approx(b.score, rel=1e-12)
        order = sorted(
            found, key=lambda hit: (-hit.score, ordinals[unit][hit.passage_id])
        )
        assert found == order


def test_a_large_table_gives_its_ten_best_rows(
    db: Conn, manifest: Manifest, test_index: str
) -> None:
    version = str(manifest.version)
    contexts = Contexts(db, corpus_version=version, hits=None, k=10, schema=test_index)
    given = contexts.for_item(item(("172.101",)), "oracle").given
    passages = unit_passages(db, "172.101", test_index)
    kinds = {passage: kind for _, passage, kind, _ in passages}
    texts = [g.passage_id for g in given if kinds[g.passage_id] == "text"]
    rows = [g for g in given if kinds[g.passage_id] == "row"]
    assert texts == [p for _, p, kind, _ in passages if kind == "text"]
    best = BM25(db, corpus_version=version, schema=test_index).section_rows(
        ENTRY, "172.101"
    )
    assert {g.passage_id for g in rows} == {hit.passage_id for hit in best[:ROWS]}
    assert any("UN1090" in g.text and "Acetone" in g.text for g in rows)


def test_oracle_passages_keep_regulation_order(
    db: Conn, manifest: Manifest, test_index: str
) -> None:
    version = str(manifest.version)
    contexts = Contexts(db, corpus_version=version, hits=None, k=10, schema=test_index)
    # §172.3 sorts after §172.101 as text but comes before it in the regulations.
    context = contexts.for_item(
        item(("172.101", "172.3", "171.8(Hazmat%20employee)")), "oracle"
    )
    ordinal = {
        passage: number
        for unit in ("171.8", "172.3", "172.101")
        for number, passage, _, _ in unit_passages(db, unit, test_index)
    }
    numbers = [ordinal[g.passage_id] for g in context.given]
    assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)
    whole = [
        passage
        for unit in ("171.8", "172.3")
        for _, passage, _, _ in unit_passages(db, unit, test_index)
    ]
    assert [g.passage_id for g in context.given][: len(whole)] == whole
    # The ten best rows by score are not already in regulation order, so a prompt that
    # kept the score order would fail the check above.
    best = BM25(db, corpus_version=version, schema=test_index).section_rows(
        ENTRY, "172.101"
    )[:ROWS]
    by_score = [ordinal[hit.passage_id] for hit in best]
    assert by_score != sorted(by_score)


def test_a_hyphenated_section_gives_its_own_passages(
    db: Conn, manifest: Manifest, test_index: str
) -> None:
    # §178.337-9 is a unit of its own; cutting its key to 178.337 would lose it.
    version = str(manifest.version)
    contexts = Contexts(db, corpus_version=version, hits=None, k=10, schema=test_index)
    given = contexts.for_item(item(("178.337-9",)), "oracle").given
    own = [p for _, p, _, _ in unit_passages(db, "178.337-9", test_index)]
    assert [g.passage_id for g in given] == own
    assert own and all(p.startswith("178.337-9:") for p in own)
