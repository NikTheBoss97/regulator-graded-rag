# Author: Nicola Antonello
"""Answer a gold split with a generation config into a run record (ADR-0012, ADR-0023).

Usage: python -m regulator_graded_rag.generate --split {dev,heldout} --config PATH
[--gold PATH] [--resume NAME] [--runs DIR] [--heldout-by-owner], from the repository
root, with DATABASE_URL set as in .env.example when the config's mode gives passages.

The command reads the gold items and the config, takes the sample a config names, and
builds every prompt before the first question, so a prompt that cannot be built stops
the run before anything is asked. It then answers each item with the config's generator
into eval/runs/<YYYY-MM-DD>-<config name>-<split>-<n>/ (see generation), and scores the
run (see grading). A run stopped midway resumes with --resume and the settings it
started with. Held-out runs are started by the owner only, and read only the frozen
items (ADR-0014). Exit code 0 when the run is complete and scored, 1 when it cannot
run, and 2 for a held-out run without the owner's flag.
"""

import argparse
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import date
from pathlib import Path
from typing import Any

from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.contexts import Context, Contexts, source_hits
from regulator_graded_rag.db import connect, database_url
from regulator_graded_rag.generation import (
    Generator,
    generation_header,
    run_generation,
    sample_items,
)
from regulator_graded_rag.generation_configs import (
    GenerationConfig,
    Llama,
    generation_config,
)
from regulator_graded_rag.gold import Item, gold_version, load_items
from regulator_graded_rag.grading import score_generation
from regulator_graded_rag.manifest import DEFAULT_MANIFEST, load_manifest
from regulator_graded_rag.prompts import Prompt, PromptError, build_prompt
from regulator_graded_rag.runs import (
    FROZEN,
    GOLD,
    RUNS,
    ResumeMismatch,
    RunExists,
    frozen_matches,
    run_name,
)


def _prompt(mode: str, item: Item, context: Context) -> Prompt:
    """The item's prompt, refused with the item's ID when it cannot be built."""
    try:
        return build_prompt(mode, item.question, context.given)
    except PromptError as err:
        raise PromptError(f"{item.id}: {err}") from err


def _asks(
    config: GenerationConfig,
    items: Sequence[Item],
    split: str,
    corpus_version: str,
    root: Path,
    version: str,
) -> list[tuple[Item, Prompt, Context]]:
    """Every item's prompt with the passages it gives, built before the first question.
    Closed-book prompts need no database; the others read their passages from the index
    and their ranked hits from the source run."""
    if config.passages is None:
        empty = Context((), ())
        return [(item, _prompt(config.mode, item, empty), empty) for item in items]
    hits = source_hits(
        root / config.passages.source,
        split=split,
        corpus_version=corpus_version,
        gold_version=version,
    )
    with connect(database_url()) as conn:
        contexts = Contexts(
            conn, corpus_version=corpus_version, hits=hits, k=config.passages.k
        )
        given = [(item, contexts.for_item(item, config.mode)) for item in items]
    return [(item, _prompt(config.mode, item, ctx), ctx) for item, ctx in given]


def _generator(config: GenerationConfig) -> AbstractContextManager[Generator]:
    """The config's generator, started for the run and stopped after it."""
    kind = "llama" if isinstance(config.generator, Llama) else "claude"
    raise ConfigError(
        f"{config.name} answers with a {kind} generator, which this command cannot"
        " start yet"
    )


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _table(scored: Mapping[str, Any]) -> str:
    """The run's summary rows, then its counts on the unanswerable items."""
    title = f"{'type':<14}{'n':>5}{'supported':>11}{'accuracy':>10}{'raw':>8}"
    lines = [title + f"{'declined':>10}"]
    for row in scored["summary"]:
        lines.append(
            f"{row['type']:<14}{row['n']:>5}{_number(row['supported']):>11}"
            f"{_number(row['accuracy']):>10}{_number(row['raw_accuracy']):>8}"
            f"{_number(row['decline_rate']):>10}"
        )
    other = scored["unanswerable"]
    lines.append(
        f"unanswerable: {other['n']}, false-answer rate"
        f" {_number(other['false_answer_rate'])}, format failures"
        f" {other['format_failures']}, refusals {other['refusals']}"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m regulator_graded_rag.generate",
        description="Answer a gold split with a generation config into a run record,"
        " then score it.",
    )
    parser.add_argument("--split", required=True, choices=sorted(GOLD))
    parser.add_argument(
        "--config", type=Path, required=True, help="the generation config (ADR-0023)"
    )
    parser.add_argument(
        "--gold", type=Path, help="the gold items (default: the split's)"
    )
    parser.add_argument("--resume", metavar="NAME", help="resume the stopped run NAME")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument(
        "--heldout-by-owner",
        action="store_true",
        help="the owner starts a held-out run (ADR-0014)",
    )
    args = parser.parse_args(argv)
    if args.split == "heldout" and not args.heldout_by_owner:
        print("held-out runs are started by the owner only (ADR-0014)")
        return 2
    gold: Path = args.gold or GOLD[args.split]
    try:
        items = load_items(gold)
    except FileNotFoundError:
        print(f"{gold.as_posix()} is missing: write the {args.split} gold items first")
        return 1
    except ValueError as err:
        print(err)
        return 1
    if not items:
        print(f"{gold.as_posix()} holds no items")
        return 1
    # The items' own split, not only the flag, decides which split a run looks at.
    other = next((item for item in items if item.split != args.split), None)
    if other is not None:
        print(
            f"{gold.as_posix()} holds {other.id} of the {other.split} split,"
            f" not {args.split}: a run reads only its own split's items"
        )
        return 1
    if args.split == "heldout" and not frozen_matches(gold, FROZEN):
        print(
            f"{gold.as_posix()} does not match {FROZEN.as_posix()}: a held-out run"
            " reads only the frozen items (ADR-0014)"
        )
        return 1
    runs: Path = args.runs
    if args.resume and not (runs / args.resume / "run.json").exists():
        print(f"there is no run {args.resume} in {runs.as_posix()} to resume")
        return 1
    try:
        config = generation_config(args.config, runs, Path("."))
        if config.tuned is not None:
            raise ConfigError(
                f"{config.name} is assembled from its source runs, which this command"
                " cannot do yet"
            )
        if config.injection is not None:
            raise ConfigError(
                f"{config.name} plants a passage, which this command cannot place yet"
            )
        if config.sample is not None:
            items = sample_items(items, config.sample.size, config.sample.seed)
        corpus_version = str(load_manifest(DEFAULT_MANIFEST).version)
        version = gold_version(gold)
        asks = _asks(config, items, args.split, corpus_version, runs, version)
    except (OSError, RuntimeError, ValueError) as err:
        print(err)
        return 1
    existing = [path.name for path in runs.iterdir()] if runs.is_dir() else []
    name = args.resume or run_name(date.today(), config.name, args.split, existing)
    folder = runs / name
    start = time.monotonic()

    def show(number: int, total: int, item_id: str) -> None:
        elapsed = int(time.monotonic() - start)
        clock = f"{elapsed // 3600:02}:{elapsed // 60 % 60:02}:{elapsed % 60:02}"
        print(f"[{number}/{total} {clock}] {item_id}", flush=True)

    print(f"run {folder.as_posix()}")
    try:
        with _generator(config) as generator:
            head = generation_header(
                config,
                gold,
                items,
                args.split,
                corpus_version,
                runs,
                Path("."),
                identity=generator.identity(),
            )
            run_generation(generator, asks, folder, head, planted=None, progress=show)
    except (RunExists, ResumeMismatch, ConfigError) as err:
        print(err)
        return 1
    print(_table(score_generation(folder, items, version)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
