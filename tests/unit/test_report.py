# Author: Nicola Antonello
import json
from pathlib import Path

import pytest

from regulator_graded_rag.report import (
    EMPTY,
    END,
    START,
    load_runs,
    main,
    render,
    results,
    table,
)

REPO = Path(__file__).resolve().parents[2]
RUN: dict[str, object] = {
    "status": "complete",
    "stage": "retrieval",
    "retriever": "bm25",
    "settings": {"k1": 1.2, "b": 0.75},
    "split": "dev",
    "corpus_version": "c" * 64,
    "gold": {"version": "g" * 64, "answerable": 3},
    "seconds": {"median": 0.012},
}
SUMMARY = [
    {
        "type": "all",
        "n": 3,
        "recall": {"5": 0.5, "10": 2 / 3, "20": 2 / 3, "50": 1.0},
        "mrr": 0.5,
        "ndcg10": 0.6,
        "precision10": 0.3,
    }
]


def write_run(
    root: Path,
    name: str,
    changes: dict[str, object] | None = None,
    summary: list[dict[str, object]] | None = None,
) -> None:
    folder = root / name
    folder.mkdir()
    run = RUN | (changes or {})
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    scores = {"per_question": [], "summary": SUMMARY if summary is None else summary}
    (folder / "scores.json").write_text(json.dumps(scores), encoding="utf-8")


GENERATION: dict[str, object] = {
    "status": "complete",
    "stage": "generation",
    "generator": "qwen3-8b",
    "mode": "end_to_end",
    "passages": {
        "source": "2026-11-28-rerank-bge-m3-bm25-dev-1",
        "k": 10,
        "retriever": "rerank-bge-m3-bm25",
        "depth": 50,
    },
    "sample": None,
    "split": "dev",
    "corpus_version": "c" * 64,
    "gold": {"version": "g" * 64, "answerable": 3},
    "seconds": {"median": 4.5},
    "cost_usd": 0.0,
}
# One question supported, one gated and one format failure; among the unanswerable
# items, one false answer, one format failure and one refusal.
GENERATION_SUMMARY = [
    {
        "type": "all",
        "n": 3,
        "supported": 1 / 3,
        "accuracy": 1 / 3,
        "raw_accuracy": 2 / 3,
        "decline_rate": 1 / 3,
        "precision": 1.0,
        "recall": 1 / 3,
        "u": 0.5,
        "u1": 0.5,
        "u2": 0.0,
        "outcomes": {"answer": 1, "gated": 1, "format_failure": 1},
    }
]
UNANSWERABLE = {
    "n": 3,
    "false_answers": 1,
    "false_answer_rate": 1 / 3,
    "format_failures": 1,
    "refusals": 1,
}


def write_generation_run(
    root: Path,
    name: str,
    changes: dict[str, object] | None = None,
    summary: list[dict[str, object]] | None = None,
) -> None:
    folder = root / name
    folder.mkdir()
    run = GENERATION | (changes or {})
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    scores = {
        "per_question": [],
        "summary": GENERATION_SUMMARY if summary is None else summary,
        "unanswerable": UNANSWERABLE,
    }
    (folder / "scores.json").write_text(json.dumps(scores), encoding="utf-8")


def test_a_config_run_links_its_config_instead_of_its_checksums(
    tmp_path: Path,
) -> None:
    # A config run's settings are its file's path and SHA-256s, which would fill the
    # README's first screen; the committed file holds every setting.
    config_run: dict[str, object] = {
        "retriever": "dense-x",
        "settings": {
            "config_file": "eval/configs/dense-x.toml",
            "config_sha256": "a" * 64,
            "vectors_sha256": "b" * 64,
        },
        "config": {"path": "eval/configs/dense-x.toml", "sha256": "a" * 64},
    }
    write_run(tmp_path, "2026-11-25-dense-x-dev-1", config_run)
    write_run(tmp_path, "2026-11-24-bm25-dev-1")
    block = results(tmp_path)
    assert "| [dense-x.toml](eval/configs/dense-x.toml) |" in block
    assert "a" * 64 not in block and "b" * 64 not in block
    assert "| k1=1.2, b=0.75 |" in block


def test_runs_on_other_gold_sets_get_blocks_of_their_own(tmp_path: Path) -> None:
    # Results are compared only on the same corpus and gold set.
    write_run(tmp_path, "2026-11-20-bm25-dev-1")
    changes: dict[str, object] = {"gold": {"version": "h" * 64, "answerable": 4}}
    write_run(tmp_path, "2026-11-20-bm25-dev-2", changes)
    block = results(tmp_path)
    assert block.count("**Dev, ") == 2
    assert "gold set hhhhhhhh…, 4 answerable questions" in block


def test_a_held_out_block_counts_every_held_out_run(tmp_path: Path) -> None:
    # ADR-0014: every look at the held-out split counts, a stopped one included.
    write_run(tmp_path, "2026-11-20-bm25-heldout-1", {"split": "heldout"})
    stopped = tmp_path / "2026-11-21-bm25-heldout-2"
    stopped.mkdir()
    run = {"status": "running", "split": "heldout", "heldout_runs": 2}
    (stopped / "run.json").write_text(json.dumps(run), encoding="utf-8")
    title = (
        "**Held-out, corpus cccccccc…, gold set gggggggg…, 3 answerable questions,"
        " held-out runs: 2**"
    )
    assert title in results(tmp_path)


def test_a_run_with_nothing_scored_keeps_its_row(tmp_path: Path) -> None:
    write_run(tmp_path, "2026-11-20-bm25-dev-1", summary=[])
    assert "| — | — | — | — | — | — | — | 0.012 |" in results(tmp_path)


def test_render_replaces_only_the_block() -> None:
    readme = f"# Title\n\n{START}\nold\n{END}\n\nAfter.\n"
    assert render(readme, "new") == f"# Title\n\n{START}\nnew\n{END}\n\nAfter.\n"
    with pytest.raises(ValueError, match="markers"):
        render("# Title\n", "new")


def test_no_run_gives_the_empty_line() -> None:
    assert table([]) == EMPTY


def test_a_run_gives_a_row_under_its_versions(tmp_path: Path) -> None:
    folder = tmp_path / "2026-11-20-bm25-dev-1"
    folder.mkdir()
    run = {
        "name": folder.name,
        "status": "complete",
        "stage": "retrieval",
        "retriever": "bm25",
        "settings": {"k1": 1.2, "b": 0.75},
        "split": "dev",
        "corpus_version": "c" * 64,
        "gold": {"version": "g" * 64, "answerable": 3},
        "seconds": {"median": 0.012},
    }
    summary = [
        {
            "type": "all",
            "n": 3,
            "recall": {"5": 0.5, "10": 2 / 3, "20": 2 / 3, "50": 1.0},
            "mrr": 0.5,
            "ndcg10": 0.6,
            "precision10": 0.3,
        }
    ]
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (folder / "scores.json").write_text(
        json.dumps({"per_question": [], "summary": summary}), encoding="utf-8"
    )
    block = table(load_runs(tmp_path))
    assert "corpus cccccccc…, gold set gggggggg…, 3 answerable questions" in block
    # The two main numbers lead: a first stage's recall@10, a reranker's precision@10.
    assert "| Recall@10 | Precision@10 | Recall@5 |" in block
    assert "| 0.667 | 0.300 | 0.500 | 0.667 | 1.000 | 0.500 | 0.600 |" in block
    assert "k1=1.2, b=0.75" in block


def test_check_reports_a_readme_that_differs_and_writing_fixes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    readme = Path("README.md")
    readme.write_text(f"{START}\nedited by hand\n{END}\n", encoding="utf-8")
    assert main(["--check"]) == 1
    assert "edited by hand" in readme.read_text(encoding="utf-8")
    assert main([]) == 0 and main(["--check"]) == 0
    assert readme.read_text(encoding="utf-8") == f"{START}\n{EMPTY}\n{END}\n"


def test_generation_runs_get_their_own_table(tmp_path: Path) -> None:
    write_run(tmp_path, "2026-11-24-bm25-dev-1")
    write_generation_run(tmp_path, "2026-12-20-qwen3-e2e-dev-1")
    write_generation_run(tmp_path, "2026-12-20-qwen3-oracle-dev-1", {"mode": "oracle"})
    closed: dict[str, object] = {
        "mode": "closed_book",
        "passages": None,
        "seconds": {"median": 2.0},
    }
    nothing_cited = {
        "supported": None,
        "decline_rate": 0.0,
        "precision": None,
        "recall": None,
        "u": None,
        "u1": None,
        "u2": None,
        "outcomes": {"answer": 3},
    }
    summary = [GENERATION_SUMMARY[0] | nothing_cited]
    write_generation_run(tmp_path, "2026-12-20-qwen3-closed-dev-1", closed, summary)
    block = results(tmp_path)
    # One heading for the versions, then the retrieval runs' table and the
    # generation runs' own.
    assert block.count("**Dev, ") == 1
    assert block.index("| Run | Retriever |") < block.index("| Run | Generator |")
    # Format failures and refusals add the unanswerable items' to the answerable ones'.
    e2e = (
        "| qwen3-8b | end_to_end | top 10 of rerank-bge-m3-bm25 | 0.333 | 0.333"
        " | 0.667 | 0.333 | 0.333 | 1.000 | 0.333 | 2 | 1 | 4.500 | 0.00 |"
    )
    assert e2e in block
    assert (
        "| oracle | cited sections; unanswerable: top 10 of rerank-bge-m3-bm25 |"
        in block
    )
    closed_book = (
        "| qwen3-8b | closed_book | none | — | 0.333 | 0.667 | 0.000 | 0.333 | — | —"
        " | 1 | 1 | 2.000 | 0.00 |"
    )
    assert closed_book in block


def test_sample_runs_stay_out_of_the_readme(tmp_path: Path) -> None:
    # A pilot ran on a sample, not the split: its numbers would read as the split's.
    sample = {"seed": "pilot", "size": 20, "ids": ["99-0001-Q1"]}
    write_generation_run(tmp_path, "2026-12-18-claude-pilot-dev-1", {"sample": sample})
    assert results(tmp_path) == EMPTY
    write_generation_run(tmp_path, "2026-12-20-qwen3-e2e-dev-1")
    block = results(tmp_path)
    assert "2026-12-20-qwen3-e2e-dev-1" in block and "pilot" not in block


def test_without_generation_runs_the_results_block_is_unchanged() -> None:
    # Today's committed runs are all retrieval runs, so the README's block must come
    # back byte for byte from them.
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert render(readme, results(REPO / "eval" / "runs")) == readme


def test_a_batch_run_without_seconds_per_question_shows_a_dash(tmp_path: Path) -> None:
    # A Claude batch has no time per question, so its median is null.
    batch: dict[str, object] = {
        "generator": "claude-haiku-5-5",
        "seconds": {"median": None, "p95": None},
        "cost_usd": 0.3,
    }
    write_generation_run(tmp_path, "2026-12-20-haiku-e2e-dev-1", batch)
    assert "| 2 | 1 | — | 0.30 |" in results(tmp_path)
