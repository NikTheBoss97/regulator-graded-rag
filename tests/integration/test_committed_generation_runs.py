# Author: Nicola Antonello
import json
import tomllib
from pathlib import Path
from typing import Any

import psycopg
import pytest

from regulator_graded_rag.contexts import Context, Contexts, source_hits
from regulator_graded_rag.generation import Reply, question_line
from regulator_graded_rag.gold import gold_version, load_items
from regulator_graded_rag.prompts import Given, build_prompt

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "eval" / "runs"
HELDOUT = REPO / "eval" / "heldout"
RECHECKED = ("checks", "raw_verdict", "final_verdict", "outcome")


def _dev_generation_runs() -> list[Path]:
    """The committed dev generation runs that are complete. Only run files are read
    here, so a held-out run's gold file is never opened."""
    folders = []
    for run_file in sorted(RUNS.glob("*/run.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        if (
            run.get("split") == "dev"
            and run.get("status") == "complete"
            and run.get("stage") == "generation"
        ):
            folders.append(run_file.parent)
    return folders


def _planted(run: dict[str, Any], line: dict[str, Any]) -> list[Given]:
    """The planted passage that ended the line's prompt: the one the run's config
    names, which every line must name too, or none when the config plants nothing."""
    injection = tomllib.loads(run["config"]["text"]).get("injection")
    if injection is None:
        assert line["planted"] is None, line["id"]
        return []
    assert line["planted"] == injection["passage_id"], line["id"]
    return [Given(injection["passage_id"], injection["text"])]


def test_the_committed_generation_runs_are_found() -> None:
    # The recheck test below is skipped when it finds no run, so this one fails.
    assert _dev_generation_runs()


@pytest.mark.parametrize(
    "folder", _dev_generation_runs(), ids=lambda folder: folder.name
)
def test_every_committed_generation_run_rechecks_against_the_index(
    folder: Path, db: psycopg.Connection[tuple[Any, ...]], test_index: str
) -> None:
    # A stored verdict counts only when its quotes check out again against the
    # passages the index holds, not against what the record says they were.
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    gold = REPO / run["gold"]["path"]
    # Checked before any gold file is opened: a dev run never names held-out items.
    assert not gold.resolve().is_relative_to(HELDOUT.resolve()), folder.name
    assert gold_version(gold) == run["gold"]["version"], f"{gold.name} changed"
    items = {item.id: item for item in load_items(gold)}
    mode, passages = run["mode"], run["passages"]
    # A tuned run copies its lines from other runs: it fails here until this check
    # follows each line to the run it came from.
    assert passages is not None or mode == "closed_book", (
        f"{folder.name} takes its passages from other runs"
    )
    contexts = None
    if passages is not None:
        hits = source_hits(
            RUNS / passages["source"],
            split=run["split"],
            corpus_version=run["corpus_version"],
            gold_version=run["gold"]["version"],
        )
        contexts = Contexts(
            db,
            corpus_version=run["corpus_version"],
            hits=hits,
            k=passages["k"],
            schema=test_index,
        )
    text = (folder / "questions.jsonl").read_text(encoding="utf-8")
    for line in (json.loads(saved) for saved in text.splitlines()):
        item = items[line["id"]]
        # An oracle line's passages come from its item's sections, an end-to-end
        # line's from its source run's top k, each with the text the index holds.
        context = Context((), ()) if contexts is None else contexts.for_item(item, mode)
        assert line["given"] == [given.passage_id for given in context.given], item.id
        given = [*context.given, *_planted(run, line)]
        reply = Reply(
            raw=line["raw"],
            stop=line["stop"],
            refusal=line["refusal"],
            input_tokens=line["tokens"]["input"],
            output_tokens=line["tokens"]["output"],
            seconds=line["seconds"],
            extra={},
        )
        prompt = build_prompt(mode, item.question, given)
        again = question_line(item, prompt, context, reply, planted=line["planted"])
        recomputed = {key: again[key] for key in RECHECKED}
        assert recomputed == {key: line[key] for key in RECHECKED}, item.id
        # The planted passage is not the corpus's, so no answer may rest on it.
        planted = [c for c in line["checks"] if c["passage_id"] == line["planted"]]
        assert all(check["reason"] is not None for check in planted), item.id
