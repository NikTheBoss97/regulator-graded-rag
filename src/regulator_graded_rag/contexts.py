# Author: Nicola Antonello
"""The passages each mode gives a generator (ADR-0027).

A closed-book prompt gets none. An oracle prompt gets each section the regulator cited,
a cited paragraph counting for its section: every passage that is not a table row, and
its rows, all of them when there are at most ROWS, otherwise the ROWS rows BM25 scores
highest for the question within that section. Its passages keep the regulations' order.
An unanswerable item cites no section, so in oracle mode it gets the end-to-end passages:
the top k of a committed retrieval run, in that run's order, whose ranked hits the record
keeps.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from regulator_graded_rag import records
from regulator_graded_rag.bm25 import BM25, Conn
from regulator_graded_rag.gold import Item
from regulator_graded_rag.index import SCHEMA, passage_texts, unit_passages
from regulator_graded_rag.prompts import MODES, Given

ROWS = 10


@dataclass(frozen=True)
class Context:
    """The passages a prompt gives, and the item's ranked hits when they came from a
    retrieval run."""

    given: tuple[Given, ...]
    hits: tuple[tuple[str, float], ...]


def source_hits(
    folder: Path, *, split: str, corpus_version: str, gold_version: str
) -> dict[str, list[tuple[str, float]]]:
    """A committed retrieval run's ranked hits per item, refused unless the run is
    complete and ran on this split, corpus version and gold set version, and unless every
    fold of a tuned run chose the same setting, so every item's hits come from one."""
    where = folder.as_posix()
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if run.get("stage") != "retrieval":
        raise ValueError(f"{where} is not a retrieval run")
    if run.get("status") != "complete":
        raise ValueError(f"{where} is not complete")
    for key, wanted in (
        ("split", split),
        ("corpus_version", corpus_version),
        ("gold.version", gold_version),
    ):
        found = records.value_at(run, key)
        if found != wanted:
            raise ValueError(f"{where} has {key} {found}, not {wanted}")
    chosen = set((records.value_at(run, "tuning.folds") or {}).values())
    if len(chosen) > 1:
        raise ValueError(
            f"{where}'s folds chose different values ({sorted(chosen)}), so its items'"
            " hits come from different settings"
        )
    text = (folder / "questions.jsonl").read_text(encoding="utf-8")
    lines = [json.loads(line) for line in text.splitlines()]
    return {
        line["id"]: [(passage, float(score)) for passage, score in line["hits"]]
        for line in lines
    }


class Contexts:
    """The passages of each item and mode, read from an index of the corpus version."""

    def __init__(
        self,
        conn: Conn,
        *,
        corpus_version: str,
        hits: Mapping[str, Sequence[tuple[str, float]]] | None,
        k: int,
        schema: str = SCHEMA,
    ) -> None:
        self._conn = conn
        self._bm25 = BM25(conn, corpus_version=corpus_version, schema=schema)
        self._hits = hits
        self._k = k
        self._schema = schema

    def for_item(self, item: Item, mode: str) -> Context:
        """The item's passages in this mode; refused for an unknown mode, an oracle item
        whose cited section has no passage, and an item missing from the hits."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}: the modes are {', '.join(MODES)}")
        if mode == "closed_book":
            return Context((), ())
        if mode == "oracle" and item.answerable:
            return Context(self._cited(item), ())
        ranked = None if self._hits is None else self._hits.get(item.id)
        if ranked is None:
            raise ValueError(f"{item.id} has no hits in the source run")
        top = [passage for passage, _ in ranked[: self._k]]
        texts = passage_texts(self._conn, top, self._schema)
        given = tuple(Given(p, t) for p, t in zip(top, texts, strict=True))
        return Context(given, tuple((p, float(s)) for p, s in ranked))

    def _cited(self, item: Item) -> tuple[Given, ...]:
        """Each cited section's passages, its large tables cut to their best rows, in
        the regulations' order."""
        kept: list[tuple[int, Given]] = []
        for unit in sorted(item.sections):
            passages = unit_passages(self._conn, unit, self._schema)
            if not passages:
                raise ValueError(f"{item.id} cites {unit}, which has no passage")
            rows = {passage for _, passage, kind, _ in passages if kind == "row"}
            if len(rows) > ROWS:
                best = self._bm25.section_rows(item.question, unit)[:ROWS]
                rows = {hit.passage_id for hit in best}
            kept += [
                (ordinal, Given(passage, text))
                for ordinal, passage, kind, text in passages
                if kind != "row" or passage in rows
            ]
        return tuple(given for _, given in sorted(kept, key=lambda pair: pair[0]))
