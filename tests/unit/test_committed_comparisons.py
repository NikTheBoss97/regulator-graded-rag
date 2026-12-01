# Author: Nicola Antonello
import json
from decimal import Decimal
from pathlib import Path

import pytest

from regulator_graded_rag.compare import (
    compare,
    letter_sums,
    paired_p,
    scores,
    write_comparison,
)

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "eval" / "runs"
COMPARISONS = REPO / "eval" / "comparisons"
REPORTS = REPO / "docs" / "evaluation"
# The report that quotes each comparison's letter-level check.
LETTER_CHECKS = {
    "2026-11-24-bm25-dev-1--2026-11-25-dense-bge-base-dev-1": (
        "0002-dense-gte-modernbert-against-bm25.md"
    ),
    "2026-11-24-bm25-dev-1--2026-11-25-dense-gte-modernbert-dev-1": (
        "0002-dense-gte-modernbert-against-bm25.md"
    ),
    "2026-11-24-bm25-dev-1--2026-11-26-dense-qwen3-embedding-dev-1": (
        "0003-dense-qwen3-embedding-against-bm25.md"
    ),
    "2026-11-24-bm25-dev-1--2026-11-26-hybrid-rrf-qwen3-embedding-dev-1": (
        "0004-hybrid-rrf-qwen3-embedding-against-bm25.md"
    ),
    "2026-11-24-bm25-dev-1--2026-11-26-hybrid-weighted-qwen3-embedding-dev-1": (
        "0005-hybrid-weighted-qwen3-embedding-against-bm25.md"
    ),
    "2026-11-24-bm25-dev-1--2026-11-28-rerank-minilm-bm25-dev-1--precision10": (
        "0006-rerank-minilm-bm25-against-bm25.md"
    ),
    "2026-11-24-bm25-dev-1--2026-11-28-rerank-bge-m3-bm25-dev-1--precision10": (
        "0007-rerank-bge-m3-bm25-against-bm25.md"
    ),
    "2026-11-24-bm25-dev-1--2026-11-28-rerank-qwen3-bm25-dev-1--precision10": (
        "0008-rerank-qwen3-bm25-against-bm25.md"
    ),
    "2026-11-28-rerank-bge-m3-bm25-dev-1--2026-11-28-rerank-qwen3-bm25-dev-1--precision10": (
        "0008-rerank-qwen3-bm25-against-bm25.md"
    ),
}


def _committed() -> list[Path]:
    """The committed comparison records, in name order."""
    return sorted(COMPARISONS.glob("*.json"))


def test_the_committed_comparisons_are_found() -> None:
    # The recompute test below is skipped when it finds no record, so this one fails.
    assert _committed()


@pytest.mark.parametrize("record", _committed(), ids=lambda path: path.stem)
def test_every_committed_comparison_recomputes(record: Path, tmp_path: Path) -> None:
    # A published difference must come back from the two runs it names, on the number
    # the record names; a record that names none is on section recall@10.
    data = json.loads(record.read_text(encoding="utf-8"))
    metric = data.get("metric", "recall10")
    c = compare(RUNS / data["a"], RUNS / data["b"], metric)
    recomputed = write_comparison(tmp_path, c)
    assert recomputed.name == record.name
    assert recomputed.read_bytes() == record.read_bytes()


@pytest.mark.parametrize(("record", "report"), LETTER_CHECKS.items())
def test_the_reports_letter_level_checks_recompute(record: str, report: str) -> None:
    # A report's letter-level p-value must come back from the two runs, on the number
    # the record names, with each letter's questions flipped together, and be printed
    # as the reports print p: two significant digits, in plain decimals.
    data = json.loads((COMPARISONS / f"{record}.json").read_text(encoding="utf-8"))
    metric = data.get("metric", "recall10")
    a, b = (scores(RUNS / data[side], metric) for side in ("a", "b"))
    ids = sorted(a)
    p = paired_p(letter_sums(ids, [b[i][1] - a[i][1] for i in ids]))
    printed = format(Decimal(f"{p:.2g}"), "f")
    # In the bullet that names the check, since the per-question p may print the same.
    text = (REPORTS / report).read_text(encoding="utf-8")
    [bullet] = [part for part in text.split("\n- ") if "compare.letter_sums" in part]
    assert f"p = {printed}" in bullet
