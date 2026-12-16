# Author: Nicola Antonello
"""Answer a gold split with a generation config into a run record (ADR-0012, ADR-0023).

Usage: python -m regulator_graded_rag.generate --split {dev,heldout} --config PATH
[--gold PATH] [--resume NAME] [--runs DIR] [--cap USD | --estimate]
[--heldout-by-owner], from the repository root, with DATABASE_URL set as in
.env.example when the config's mode gives passages.

The command reads the gold items and the config, takes the sample a config names, and
builds every prompt before the first question, so a prompt that cannot be built stops
the run before anything is asked. It then answers each item with the config's generator
into eval/runs/<YYYY-MM-DD>-<config name>-<split>-<n>/ (see generation), and scores the
run (see grading). A run stopped midway resumes with --resume and the settings it
started with. Held-out runs are started by the owner only, and read only the frozen
items (ADR-0014). Exit code 0 when the run is complete and scored, 1 when it cannot
run, and 2 for a held-out run without the owner's flag.

A Claude config answers through the Batch API (see claude_batch), with the claude
dependency group installed and the credentials the SDK finds, under the hard cap
--cap gives in USD. Its worst case assumes the pilot's tokens per character until a
complete dev run of the model in that mode has measured them. --estimate prints the
worst case and the money spent so far, and sends nothing. A resumed Claude run keeps
the prices and the cutoff it recorded when it started.

A llama config answers with the pinned llama.cpp build, which the command starts and
stops itself (see llama), with the models dependency group installed to find the
model file. Before the first question it counts every prompt's tokens with the server,
and it stops when a prompt would leave no room for the answer, so no prompt is ever
cut. The run file then records how many replies came back with log-probabilities.
"""

import argparse
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from regulator_graded_rag.claude_batch import (
    MODELS,
    OVERHEAD,
    PILOT_RATIO,
    BatchError,
    Facts,
    NoMeasurement,
    SdkBatches,
    load_models,
    may_send,
    measured_ratio,
    recorded_facts,
    reply_of,
    request,
    run_batches,
    worst_case_usd,
)
from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.contexts import Context, Contexts, source_hits
from regulator_graded_rag.db import connect, database_url
from regulator_graded_rag.generation import (
    BATCH_SAME,
    Generator,
    generation_header,
    open_run,
    record_answers,
    run_generation,
    sample_items,
)
from regulator_graded_rag.generation_configs import (
    Claude,
    GenerationConfig,
    Llama,
    generation_config,
)
from regulator_graded_rag.gold import Item, gold_version, load_items
from regulator_graded_rag.grading import score_generation
from regulator_graded_rag.llama import (
    INSTALL,
    LOGS,
    PIN,
    BuildMismatch,
    BuildMissing,
    LlamaGenerator,
    LlamaServer,
    PortInUse,
    ServerFailed,
    UnexpectedReasoning,
    WrongModel,
    load_pin,
    prompt_tokens,
    too_long,
    verified_binary,
)
from regulator_graded_rag.manifest import DEFAULT_MANIFEST, load_manifest
from regulator_graded_rag.models import WeightsMismatch, WeightsMissing, verified_file
from regulator_graded_rag.prompts import Prompt, PromptError, build_prompt
from regulator_graded_rag.records import saved_lines, spent_usd, write_json
from regulator_graded_rag.runs import (
    FROZEN,
    GOLD,
    RUNS,
    ResumeMismatch,
    RunExists,
    frozen_matches,
    run_name,
)

# What stops a run with a message rather than a traceback: a run that is complete or
# resumes with other settings, a config or a batch that cannot go on, and a local build,
# model file or server that is not the one the config pins.
_STOPPED = (
    RunExists,
    ResumeMismatch,
    ConfigError,
    BatchError,
    BuildMismatch,
    BuildMissing,
    PortInUse,
    ServerFailed,
    UnexpectedReasoning,
    WeightsMismatch,
    WeightsMissing,
    WrongModel,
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


@contextmanager
def _generator(config: GenerationConfig) -> Iterator[Generator]:
    """The config's local generator: llama.cpp's server, started for the run once its
    build and the model file match their pins, and stopped after it (ADR-0026)."""
    local = config.generator
    if not isinstance(local, Llama):
        raise ConfigError(f"{config.name} does not answer with a local model")
    binary, build = verified_binary(load_pin(PIN), INSTALL)
    try:
        model = verified_file(local.repo, local.revision, local.file, local.sha256)
    except WeightsMissing as err:
        raise WeightsMissing(
            f"{local.repo}/{local.file} at {local.revision} is not downloaded: run"
            f" python -m regulator_graded_rag.llama fit --config {config.path}"
            " --download"
        ) from err
    log = LOGS / f"{time.strftime('%Y-%m-%d-%H%M%S')}-{config.name}.log"
    with LlamaServer(binary, model, local, log=log) as server:
        yield LlamaGenerator(server, local, build)


def _require_fit(
    generator: LlamaGenerator, asks: Sequence[tuple[Item, Prompt, Context]]
) -> None:
    """Stop before the first question when a prompt would leave no room in the context
    for the output limit and any reasoning budget, so the server never cuts a prompt."""
    local = generator.llama
    counts = {
        item.id: prompt_tokens(generator.server, prompt, local)
        for item, prompt, _ in asks
    }
    if long := too_long(counts, local):
        raise ConfigError(
            f"{len(long)} prompts would not fit the context of {local.context:,}"
            f" tokens with {local.max_tokens + local.reasoning_budget:,} for the"
            f" answer: {', '.join(long)}"
        )


def _count_logprobs(folder: Path) -> None:
    """Write into a local run's file how many replies came back with log-probabilities:
    a server that sends none with the schema on leaves every line's verdict_logprobs
    None, and the run says so."""
    run_file = folder / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8"))
    lines = saved_lines(folder / "questions.jsonl")
    run["replies_with_logprobs"] = sum(
        line.get("verdict_logprobs") is not None for line in lines
    )
    write_json(run_file, run)


@dataclass(frozen=True)
class _Batch:
    """A Claude run's requests, the model's facts, and the tokens per character its
    worst case assumes, with where that ratio comes from."""

    claude: Claude
    facts: Facts
    ratio: float
    basis: str
    requests: list[dict[str, Any]]
    chars: dict[str, int]

    def worst(self, batch: Sequence[Mapping[str, Any]]) -> float:
        chars = [self.chars[str(each["custom_id"])] for each in batch]
        return worst_case_usd(
            chars, self.claude.max_tokens, self.facts, self.ratio, OVERHEAD
        )

    def identity(self) -> dict[str, object]:
        """The model the run asks for and the batch prices it pays; a resumed run
        keeps both."""
        prices = {
            "input": self.facts.input,
            "output": self.facts.output,
            "up_to": self.facts.up_to,
            "source": self.facts.prices_source,
        }
        return {"model": self.claude.model, "batch_prices": prices}


def _batch(
    claude: Claude,
    mode: str,
    asks: Sequence[tuple[Item, Prompt, Context]],
    runs: Path,
    *,
    resumed: Path | None,
) -> _Batch:
    """What a Claude run sends, with the model's facts as checked today, or as the
    resumed run recorded them when it started."""
    if resumed is not None:
        facts = recorded_facts(resumed)
    else:
        models = load_models(MODELS, date.today())
        if claude.model not in models:
            raise ConfigError(f"{MODELS.as_posix()} holds no facts for {claude.model}")
        facts = models[claude.model]
    folders = [path.parent for path in sorted(runs.glob("*/run.json"))]
    try:
        ratio, basis = measured_ratio(folders, claude.model, mode), "measured"
    except NoMeasurement:
        ratio, basis = PILOT_RATIO, "the pilot's assumption"
    return _Batch(
        claude,
        facts,
        ratio,
        basis,
        [request(item.id, prompt, claude) for item, prompt, _ in asks],
        {item.id: prompt.chars for item, prompt, _ in asks},
    )


def _clock(start: float) -> str:
    elapsed = int(time.monotonic() - start)
    return f"{elapsed // 3600:02}:{elapsed // 60 % 60:02}:{elapsed % 60:02}"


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
    money = parser.add_mutually_exclusive_group()
    money.add_argument(
        "--cap",
        type=float,
        metavar="USD",
        help="a Claude run's hard cap on the money spent so far, pending batches at"
        " their worst case included, plus the run's own worst case (ADR-0028)",
    )
    money.add_argument(
        "--estimate",
        action="store_true",
        help="print a Claude config's worst case and the money spent so far, and send"
        " nothing",
    )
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
    batch: _Batch | None = None
    try:
        config = generation_config(args.config, runs, Path("."))
        claude = config.generator if isinstance(config.generator, Claude) else None
        if claude is None and (args.estimate or args.cap is not None):
            raise ConfigError(
                f"{config.name} answers with a local model: --cap and --estimate are"
                " for Claude configs"
            )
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
        if claude is not None:
            resumed = runs / args.resume if args.resume else None
            batch = _batch(claude, config.mode, asks, runs, resumed=resumed)
    except (OSError, RuntimeError, ValueError) as err:
        print(err)
        return 1
    if batch is not None:
        spent, worst = spent_usd(runs), batch.worst(batch.requests)
        if args.estimate:
            print(
                f"{config.name}: {len(batch.requests)} requests, worst case"
                f" ${worst:.4f}, each prompt at {batch.ratio:.3g} tokens per character"
                f" ({batch.basis}) plus {OVERHEAD:,} and each answer at its"
                f" {batch.claude.max_tokens:,} output tokens; spent so far"
                f" ${spent:.4f}, pending batches at their worst case included"
            )
            return 0
        if args.cap is None:
            print(
                f"{config.name} answers through the Batch API: give it a hard cap with"
                " --cap USD (ADR-0028)"
            )
            return 1
        # A resumed run's batches already count in the money spent.
        if not args.resume and not may_send(spent, worst, args.cap):
            print(
                f"the money spent so far, ${spent:.4f}, and the run's worst case,"
                f" ${worst:.4f}, would pass the cap of ${args.cap:.4f}"
            )
            return 1
    existing = [path.name for path in runs.iterdir()] if runs.is_dir() else []
    name = args.resume or run_name(date.today(), config.name, args.split, existing)
    folder = runs / name
    start = time.monotonic()

    def show(number: int, total: int, item_id: str) -> None:
        print(f"[{number}/{total} {_clock(start)}] {item_id}", flush=True)

    def say(message: str) -> None:
        print(f"[{_clock(start)}] {message}", flush=True)

    print(f"run {folder.as_posix()}")
    try:
        if batch is not None:
            batches = SdkBatches()
            facts = batch.facts
            head = generation_header(
                config,
                gold,
                items,
                args.split,
                corpus_version,
                runs,
                Path("."),
                identity=batch.identity(),
                cutoff={"date": facts.cutoff, "source": facts.cutoff_source},
            )
            open_run(folder, head, same=BATCH_SAME)
            results = run_batches(
                batches,
                batch.requests,
                folder,
                facts=facts,
                worst_of=batch.worst,
                spent_of=lambda: spent_usd(runs),
                cap=args.cap,
                progress=say,
            )
            record_answers(
                lambda item, prompt: reply_of(results[item.id], facts),
                asks,
                folder,
                planted=None,
                progress=show,
            )
        else:
            with _generator(config) as generator:
                if isinstance(generator, LlamaGenerator):
                    _require_fit(generator, asks)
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
                run_generation(
                    generator, asks, folder, head, planted=None, progress=show
                )
                if isinstance(generator, LlamaGenerator):
                    _count_logprobs(folder)
    except _STOPPED as err:
        print(err)
        return 1
    print(_table(score_generation(folder, items, version)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
