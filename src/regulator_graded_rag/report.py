# Author: Nicola Antonello
"""The README's results table, written from the committed run records (ADR-0012).

Usage: python -m regulator_graded_rag.report [--check], from the repository root.

The table sits in README.md between two markers. Results are compared only on the same
corpus and gold set, so each split, corpus version and gold-set version gets a block of
its own, with a row per complete, scored run: a table of retrieval runs, then one of
generation runs. A run on a sample of the questions stays out, since its numbers are not
the split's. A held-out block also gives the number of held-out runs (ADR-0014). Without
--check it rewrites the block; with --check it changes nothing and exits 1 when the
README differs from what the records give.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from regulator_graded_rag.runs import RUNS, run_files

START = "<!-- results:start -->"
END = "<!-- results:end -->"
EMPTY = (
    "No committed run yet: BM25's first dev run comes with the approved dev questions."
)
README = Path("README.md")

# The two main numbers lead: a first stage's section recall@10 (ADR-0012) and a
# reranker's precision@10 (ADR-0025).
_COLUMNS = (
    "| Run | Retriever | Settings | Recall@10 | Precision@10 | Recall@5 | Recall@20"
    " | Recall@50 | MRR | nDCG@10 | Median seconds |"
)
_ALIGN = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
# A generator's main number leads, then verdict accuracy and the false-answer rate
# (ADR-0012).
_GENERATION_COLUMNS = (
    "| Run | Generator | Mode | Passages | Supported verdict | Verdict accuracy"
    " | Raw accuracy | Decline rate | False-answer rate | Citation precision"
    " | Citation recall | Format failures | Refusals | Median seconds | Cost (USD) |"
)
_GENERATION_ALIGN = "|---|---|---|---|" + "---:|" * 11


def load_runs(root: Path) -> list[dict[str, Any]]:
    """Each complete run under root that has its scores, sorted by name: its run file,
    with its folder's name, its summary rows and, for a generation run, its scores on
    the unanswerable items."""
    runs: list[dict[str, Any]] = []
    for run_file in sorted(root.glob("*/run.json")):
        folder = run_file.parent
        run = json.loads(run_file.read_text(encoding="utf-8"))
        scores = folder / "scores.json"
        if run.get("status") == "complete" and scores.exists():
            scored = json.loads(scores.read_text(encoding="utf-8"))
            parts = {"name": folder.name, "summary": scored["summary"]}
            runs.append(run | parts | {"unanswerable": scored.get("unanswerable")})
    return runs


def _row(run: Mapping[str, Any]) -> str:
    """A run's row; a run that scored nothing, having no answerable item, keeps its row
    with dashes, so no run drops out of the table."""
    overall = next((row for row in run["summary"] if row["type"] == "all"), None)
    if overall is None:
        scores = ["—"] * 7
    else:
        recall = overall["recall"]
        numbers = [recall["10"], overall["precision10"], recall["5"], recall["20"]]
        numbers += [recall["50"], overall["mrr"], overall["ndcg10"]]
        scores = [f"{x:.3f}" for x in numbers]
    if "config" in run:
        # A config run's settings are its file's path and checksums; the committed
        # file holds every setting (ADR-0023).
        path = run["config"]["path"]
        settings = f"[{Path(path).name}]({path})"
    else:
        settings = ", ".join(f"{key}={value}" for key, value in run["settings"].items())
    link = f"[{run['name']}]({RUNS.as_posix()}/{run['name']}/)"
    median = f"{run['seconds']['median']:.3f}"
    return "| " + " | ".join([link, run["retriever"], settings, *scores, median]) + " |"


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _passages(run: Mapping[str, Any]) -> str:
    """What the generator was given: nothing, the top k of a retrieval run, or in an
    oracle run the cited sections, the top k only for unanswerable items."""
    passages = run["passages"]
    if not passages:
        return "none"
    top = f"top {passages['k']} of {passages['retriever']}"
    return f"cited sections; unanswerable: {top}" if run["mode"] == "oracle" else top


def _generation_row(run: Mapping[str, Any]) -> str:
    """A generation run's row. Format failures and refusals count every question, the
    unanswerable items' with the answerable ones'; a score a run lacks is a dash, and so
    is the median of a Claude batch, which has no time per question."""
    overall: Mapping[str, Any] = next(
        (row for row in run["summary"] if row["type"] == "all"), {}
    )
    unanswerable = run["unanswerable"]
    scores = [
        _number(overall.get(key))
        for key in ("supported", "accuracy", "raw_accuracy", "decline_rate")
    ]
    scores.append(_number(unanswerable["false_answer_rate"]))
    scores += [_number(overall.get(key)) for key in ("precision", "recall")]
    outcomes = overall.get("outcomes", {})
    failures = outcomes.get("format_failure", 0) + unanswerable["format_failures"]
    refusals = outcomes.get("refusal", 0) + unanswerable["refusals"]
    cells = [
        f"[{run['name']}]({RUNS.as_posix()}/{run['name']}/)",
        run["generator"],
        run["mode"],
        _passages(run),
        *scores,
        str(failures),
        str(refusals),
        _number(run["seconds"]["median"]),
        f"{run['cost_usd']:.2f}",
    ]
    return "| " + " | ".join(cells) + " |"


def table(runs: Sequence[Mapping[str, Any]], heldout_runs: int = 0) -> str:
    """One block per split, corpus version and gold-set version, dev first: a table of
    its retrieval runs, then one of its generation runs, each run a row; EMPTY when
    there is no run. A run on a sample stays out. A held-out block gives heldout_runs,
    the number of held-out runs ever started."""
    runs = [run for run in runs if not run.get("sample")]
    if not runs:
        return EMPTY
    blocks: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for run in runs:
        key = (run["split"], run["corpus_version"], run["gold"]["version"])
        blocks.setdefault(key, []).append(run)
    parts = []
    for (split, corpus, gold), members in sorted(
        blocks.items(), key=lambda block: block[0][0] != "dev"
    ):
        answerable = members[0]["gold"]["answerable"]
        title = (
            f"{'Dev' if split == 'dev' else 'Held-out'}, corpus {corpus[:8]}…,"
            f" gold set {gold[:8]}…, {answerable} answerable questions"
        )
        if split == "heldout":
            title += f", held-out runs: {heldout_runs}"
        lines = [f"**{title}**"]
        retrieval = [_row(run) for run in members if run["stage"] == "retrieval"]
        if retrieval:
            lines += ["", _COLUMNS, _ALIGN, *retrieval]
        generation = [
            _generation_row(run) for run in members if run["stage"] == "generation"
        ]
        if generation:
            lines += ["", _GENERATION_COLUMNS, _GENERATION_ALIGN, *generation]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def results(root: Path) -> str:
    """The README's results block for the runs under root. Every held-out run counts,
    stopped ones included, since each one looked at the held-out split (ADR-0014)."""
    looks = sum(run.get("split") == "heldout" for run in run_files(root))
    return table(load_runs(root), heldout_runs=looks)


def render(readme: str, block: str) -> str:
    """The README with block between the markers, which stay."""
    start, end = readme.find(START), readme.find(END)
    if start < 0 or end < start:
        raise ValueError(f"README.md needs the markers {START} and then {END}")
    return f"{readme[: start + len(START)]}\n{block}\n{readme[end:]}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m regulator_graded_rag.report",
        description="Write the README's results table from the committed run records.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="change nothing, and exit 1 when the README differs from the records",
    )
    args = parser.parse_args(argv)
    readme = README.read_text(encoding="utf-8")
    written = render(readme, results(RUNS))
    if written == readme:
        print("README.md's results match the run records")
        return 0
    if args.check:
        print(
            "README.md's results differ from the run records:"
            ' run "uv run python -m regulator_graded_rag.report"'
        )
        return 1
    README.write_text(written, encoding="utf-8", newline="\n")
    print("README.md's results table is rewritten from the run records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
