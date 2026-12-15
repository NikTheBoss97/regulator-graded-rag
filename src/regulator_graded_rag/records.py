# Author: Nicola Antonello
"""Helpers every run record shares, retrieval and generation alike (ADR-0012): the time,
a path as a committed record may show it, a field by its dotted name, JSON written whole,
the question lines saved so far, the 95th percentile of the questions' seconds, and the
money every run has cost."""

import json
import os
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def recorded(path: Path, repo: Path) -> str:
    """A path as a committed record may show it: relative to the repository, or only
    its name when it lies outside, so the user's home folder never reaches git."""
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.name


def value_at(run: dict[str, Any], key: str) -> Any:
    """A field by its dotted name, as JSON gives it back, so a tuple equals its list."""
    value: Any = run
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return json.loads(json.dumps(value))


def write_json(path: Path, data: object) -> None:
    """Sorted, indented JSON with LF, written whole: a run cut off mid-write leaves the
    previous file in place, never half a file."""
    part = path.with_name(path.name + ".part")
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)


def saved_lines(path: Path) -> list[dict[str, Any]]:
    """The questions saved so far. A line is whole once its newline is written, so a
    last line without one was cut off mid-write, even when it parses: it is dropped from
    the file, that question runs again, and the next line starts clean."""
    if not path.exists():
        return []
    whole, newline, cut = path.read_bytes().rpartition(b"\n")
    if cut:
        with path.open("r+b") as file:
            file.truncate(len(whole) + len(newline))
    return [json.loads(line) for line in whole.split(b"\n") if line]


def p95(seconds: Sequence[float]) -> float:
    return statistics.quantiles(seconds, n=20, method="inclusive")[-1]


def spent_usd(root: Path) -> float:
    """The money the runs under root have cost, with the worst case of every batch sent
    and not yet fetched, whatever each run's status: a stopped run's calls were paid
    for too, and a pending batch may still cost its worst case (ADR-0028)."""
    total = 0.0
    for path in sorted(root.glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        total += run.get("cost_usd", 0.0) + run.get("pending_usd", 0.0)
    return total
