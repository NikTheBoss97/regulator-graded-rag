# Author: Nicola Antonello
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from regulator_graded_rag.gold import Item, gold_version, load_items
from regulator_graded_rag.grading import score_generation
from regulator_graded_rag.runs import score_run

REPO = Path(__file__).resolve().parents[2]
HELDOUT = REPO / "eval" / "heldout"


def _dev_runs(stage: str) -> list[Path]:
    """The committed dev runs of this stage that are complete. Only run files are read
    here, so a held-out run's gold file is never opened."""
    folders = []
    for run_file in sorted((REPO / "eval" / "runs").glob("*/run.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        if (
            run.get("split") == "dev"
            and run.get("status") == "complete"
            and run.get("stage") == stage
        ):
            folders.append(run_file.parent)
    return folders


def _copied(folder: Path, tmp_path: Path) -> tuple[dict[str, Any], list[Item], str]:
    """The run's file, its gold items and the gold set's version, with its run and
    question files copied to tmp_path for scoring again."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    gold = REPO / run["gold"]["path"]
    # Checked before any gold file is opened: a dev run never names held-out items.
    held_out = gold.resolve().is_relative_to(HELDOUT.resolve())
    assert not held_out, f"{folder.name} names a held-out gold file"
    version = run["gold"]["version"]
    assert gold_version(gold) == version, f"{gold.name} changed since {folder.name}"
    for name in ("run.json", "questions.jsonl"):
        shutil.copyfile(folder / name, tmp_path / name)
    return run, load_items(gold), version


def test_the_committed_dev_runs_are_found() -> None:
    # The rescoring test below is skipped when it finds no run, so this one fails.
    assert _dev_runs("retrieval")


@pytest.mark.parametrize(
    "folder", _dev_runs("retrieval"), ids=lambda folder: folder.name
)
def test_every_committed_dev_run_rescores_to_its_scores(
    folder: Path, tmp_path: Path
) -> None:
    # A published number must come back from the stored hits and the gold file.
    _, items, version = _copied(folder, tmp_path)
    score_run(tmp_path, items, version)
    rescored = (tmp_path / "scores.json").read_bytes()
    assert rescored == (folder / "scores.json").read_bytes()


def test_the_committed_generation_runs_are_found() -> None:
    # The rescoring test below is skipped when it finds no generation run, so this one
    # fails.
    assert _dev_runs("generation")


@pytest.mark.parametrize(
    "folder", _dev_runs("generation"), ids=lambda folder: folder.name
)
def test_every_committed_generation_run_rescores_to_its_scores(
    folder: Path, tmp_path: Path
) -> None:
    # A published number must come back from the stored lines and the gold file; a
    # run on a sample is scored on the items its sample names.
    run, items, version = _copied(folder, tmp_path)
    if run["sample"]:
        named = set(run["sample"]["ids"])
        items = [item for item in items if item.id in named]
    score_generation(tmp_path, items, version)
    rescored = (tmp_path / "scores.json").read_bytes()
    assert rescored == (folder / "scores.json").read_bytes()
