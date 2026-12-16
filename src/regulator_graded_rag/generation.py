# Author: Nicola Antonello
"""Generation runs: a generator answers each item's prompt into a run record (ADR-0012).

Each question's line keeps the passages the prompt gave, by ID, the reply as the model
wrote it, the answer read from it, each quote's check and the decision (ADR-0011,
ADR-0027). A reply is read unless the model refused, the output limit cut it off or it
holds no text, and a refusal or a format failure has no verdict. Quotes are checked
against the corpus passages the prompt gave, never a planted one, so no answer can rest
on a passage the index does not hold. A stopped run resumes only with the prompt, the
config, the generator, the gold set, the corpus, the code and the machine it started
with; a complete one never runs again (ADR-0023).

A run on a sample answers the items its seed picks: in the order of each ID's SHA-256
with the seed, the first item of each question type, then the next ones, so every type
is present.
"""

import hashlib
import json
import statistics
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from regulator_graded_rag import records
from regulator_graded_rag.answers import (
    MIN_WORDS,
    FormatError,
    QuoteCheck,
    check_answer,
    decide,
    in_order,
    parse_answer,
)
from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.contexts import Context
from regulator_graded_rag.generation_configs import GenerationConfig, Llama
from regulator_graded_rag.gold import Item, gold_version
from regulator_graded_rag.prompts import Prompt, prompt_version
from regulator_graded_rag.runs import (
    ResumeMismatch,
    RunExists,
    git_state,
    machine,
    run_files,
)

# The stop reasons of a reply cut off at the output limit: llama.cpp's and Claude's.
CUT = ("length", "max_tokens")
REFUSED = "refusal"

# A stopped run resumes only when these are what it started with, and its generator's
# identity too, without the server's /props, which hold values of its own session.
_SAME = (
    "prompt_version",
    "config.sha256",
    "mode",
    "split",
    "gold.version",
    "corpus_version",
    # The code and the machine too: every question then ran under the commit the
    # record names, and the run's times are comparable.
    "git.commit",
    "git.dirty",
    "machine",
    "identity",
)
# A batch run's answers come from Anthropic's servers and it times no question, so its
# resume does not compare the machine (ADR-0028's amendment of 2026-12-16).
BATCH_SAME = tuple(key for key in _SAME if key != "machine")


@dataclass(frozen=True)
class Reply:
    """A generator's reply to one prompt: its text, why it stopped, the refusal's
    category, the tokens in and out, its seconds, and the generator's own fields, which
    join the question's line as they are."""

    raw: str | None
    stop: str
    refusal: str | None
    input_tokens: int
    output_tokens: int
    seconds: float | None
    extra: dict[str, Any]


class Generator(Protocol):
    def identity(self) -> dict[str, object]: ...

    def answer(self, prompt: Prompt) -> Reply: ...


def _check(check: QuoteCheck) -> dict[str, object]:
    return asdict(check) | {"reason": check.reason(MIN_WORDS)}


def question_line(
    item: Item,
    prompt: Prompt,
    context: Context,
    reply: Reply,
    *,
    planted: str | None = None,
) -> dict[str, Any]:
    """The question's line of a generation run. Refused with ValueError unless the
    prompt gave exactly its context's passages, with the planted one besides when one is
    named, and unless the reply's own fields leave the line's alone."""
    corpus = tuple(given for given in prompt.given if given.passage_id != planted)
    unplaced = planted is not None and len(corpus) == len(prompt.given)
    if corpus != context.given or unplaced:
        raise ValueError(
            f"{item.id}: the prompt's passages are not its context's"
            f" with the planted passage {planted!r}"
        )
    answer: dict[str, Any] | None = None
    error: str | None = None
    order_kept: bool | None = None
    raw_verdict: str | None = None
    final: str | None = None
    checks: tuple[QuoteCheck, ...] = ()
    if reply.stop == REFUSED:
        outcome = "refusal"
    elif reply.stop in CUT:
        outcome = "format_failure"
        error = f"cut off at the output limit (stop reason {reply.stop})"
    elif not reply.raw:
        outcome, error = "format_failure", f"no text (stop reason {reply.stop})"
    else:
        try:
            parsed = parse_answer(reply.raw)
        except FormatError as err:
            outcome, error = "format_failure", str(err)
        else:
            answer = {
                "quotes": [asdict(quote) for quote in parsed.quotes],
                "explanation": parsed.explanation,
                "verdict": parsed.verdict,
            }
            order_kept = in_order(reply.raw)
            texts = {given.passage_id: given.text for given in context.given}
            checks = check_answer(parsed, texts)
            raw_verdict = parsed.verdict
            final, outcome = decide(parsed.verdict, checks, prompt.mode)
    line: dict[str, Any] = {
        "id": item.id,
        "type": item.type,
        "given": [given.passage_id for given in context.given],
        "planted": planted,
        "hits": [[passage, score] for passage, score in context.hits],
        "words": prompt.words,
        "chars": prompt.chars,
        "raw": reply.raw,
        "stop": reply.stop,
        "refusal": reply.refusal,
        "answer": answer,
        "error": error,
        "order_kept": order_kept,
        "checks": [_check(check) for check in checks],
        "raw_verdict": raw_verdict,
        "final_verdict": final,
        "outcome": outcome,
        "seconds": reply.seconds,
        "tokens": {"input": reply.input_tokens, "output": reply.output_tokens},
    }
    clash = sorted(set(reply.extra) & set(line))
    if clash:
        raise ValueError(
            f"{item.id}: the reply's own fields {', '.join(clash)} would replace the"
            " line's"
        )
    return line | reply.extra


def sample_items(items: Sequence[Item], size: int, seed: str) -> list[Item]:
    """The items the seed picks, in the order given; refused unless size holds one item
    of each question type present and no more items than there are."""

    def rank(item: Item) -> str:
        return hashlib.sha256(f"{seed}:{item.id}".encode()).hexdigest()

    order = sorted(items, key=rank)
    firsts: dict[str, str] = {}
    for item in order:
        firsts.setdefault(item.type, item.id)
    if not len(firsts) <= size <= len(items):
        raise ValueError(
            f"a sample of {size} cannot hold one item of each of the {len(firsts)}"
            f" question types among {len(items)} items"
        )
    picked = set(firsts.values())
    for item in order:
        if len(picked) == size:
            break
        picked.add(item.id)
    return [item for item in items if item.id in picked]


def _cutoff(config: GenerationConfig, cutoff: dict[str, str] | None) -> dict[str, str]:
    """The model's stated training cutoff, as a year and month, and where it is
    stated; the date is empty when no source states one. A Claude model's comes from
    the models file, so the caller gives it."""
    if cutoff is not None:
        return cutoff
    if not isinstance(config.generator, Llama):
        raise ConfigError(
            f"{config.path}: a Claude model's cutoff comes from the models file"
        )
    return {"date": config.generator.cutoff, "source": config.generator.cutoff_source}


def _depth(source: dict[str, Any]) -> int | None:
    """How many first-stage hits the source run's reranker reordered: the value its
    folds chose when it tuned the depth, otherwise the one its config states, and None
    when it has no reranker."""
    tuning = source.get("tuning") or {}
    if tuning.get("setting") == "depth":
        # Every fold chose the same value, or the passages could not come from the run.
        return int(next(iter(tuning["folds"].values())))
    text = records.value_at(source, "config.text")
    depth = tomllib.loads(text).get("rerank", {}).get("depth") if text else None
    if isinstance(depth, list):
        depth = depth[0] if len(depth) == 1 else None
    return None if depth is None else int(depth)


def generation_header(
    config: GenerationConfig,
    items_path: Path,
    items: Sequence[Item],
    split: str,
    corpus_version: str,
    root: Path,
    repo: Path,
    *,
    identity: dict[str, object],
    cutoff: dict[str, str] | None = None,
) -> dict[str, object]:
    """The run file's fields that are known before the first question: the whole
    config, the generator's identity, the prompt's version, the model's stated cutoff,
    where the passages come from, the sample's items, the gold set, the code, the
    machine and the money."""
    commit, tree, dirty = git_state(repo)
    heldout_runs = sum(run.get("split") == "heldout" for run in run_files(root))
    passages: dict[str, object] | None = None
    if config.passages is not None:
        source_file = root / config.passages.source / "run.json"
        source = json.loads(source_file.read_text(encoding="utf-8"))
        passages = {
            "source": config.passages.source,
            "k": config.passages.k,
            "retriever": source.get("retriever"),
            "depth": _depth(source),
        }
    sample: dict[str, object] | None = None
    if config.sample is not None:
        sample = {
            "seed": config.sample.seed,
            "size": config.sample.size,
            "ids": [item.id for item in items],
        }
    return {
        "stage": "generation",
        "mode": config.mode,
        "generator": config.name,
        "config": {"path": config.path, "sha256": config.sha256, "text": config.text},
        "identity": identity,
        "prompt_version": prompt_version(),
        "cutoff": _cutoff(config, cutoff),
        "passages": passages,
        "sample": sample,
        "split": split,
        "gold": {
            "path": records.recorded(items_path, repo),
            "version": gold_version(items_path),
            "items": len(items),
            "answerable": sum(item.answerable for item in items),
        },
        "corpus_version": corpus_version,
        "git": {"commit": commit, "tree": tree, "dirty": dirty},
        "machine": machine(),
        "started": records.now(),
        "cost_usd": 0.0,
        "pending_usd": 0.0,
        "spent_usd": records.spent_usd(root),
        "heldout_runs": heldout_runs + 1 if split == "heldout" else 0,
    }


def _resumed(run: dict[str, Any], key: str) -> Any:
    """A field a resumed run must keep; the identity without the server's /props."""
    value = records.value_at(run, key)
    if key == "identity" and isinstance(value, dict):
        value.pop("props", None)
    return value


def open_run(
    folder: Path, head: dict[str, object], *, same: Sequence[str] = _SAME
) -> None:
    """Start the run file, or check that a stopped run resumes with what it started
    with in each field `same` names. A complete run never runs again."""
    run_file = folder / "run.json"
    run: dict[str, Any]
    if run_file.exists():
        run = json.loads(run_file.read_text(encoding="utf-8"))
        if run.get("status") == "complete":
            raise RunExists(
                f"{folder.as_posix()} is complete: a new run gets a new name"
            )
        for key in same:
            started, now = _resumed(run, key), _resumed(head, key)
            if started != now:
                raise ResumeMismatch(
                    f"{folder.as_posix()} started with {key} {started!r}, not {now!r}"
                )
    else:
        folder.mkdir(parents=True, exist_ok=True)
        run = {**head, "status": "running"}
    records.write_json(run_file, run)


def run_generation(
    generator: Generator,
    asks: Sequence[tuple[Item, Prompt, Context]],
    folder: Path,
    head: dict[str, object],
    *,
    planted: str | None,
    progress: Callable[[int, int, str], None] | None = None,
) -> None:
    """Open the run, then answer every item not yet saved in it (see record_answers)."""
    open_run(folder, head)
    record_answers(
        lambda item, prompt: generator.answer(prompt),
        asks,
        folder,
        planted=planted,
        progress=progress,
    )


def record_answers(
    answer: Callable[[Item, Prompt], Reply],
    asks: Sequence[tuple[Item, Prompt, Context]],
    folder: Path,
    *,
    planted: str | None,
    progress: Callable[[int, int, str], None] | None = None,
) -> None:
    """Answer every item not yet saved in the open run's folder, saving each line as it
    finishes, then complete the run file, as it then stands, with the seconds and
    tokens of every question. progress hears each question's number, the number of
    items and its ID before it is asked."""
    run_file = folder / "run.json"
    questions = folder / "questions.jsonl"
    saved = records.saved_lines(questions)
    done = {line["id"] for line in saved}
    with questions.open("a", encoding="utf-8", newline="\n") as out:
        for number, (item, prompt, context) in enumerate(asks, start=1):
            if item.id in done:
                continue
            if progress is not None:
                progress(number, len(asks), item.id)
            reply = answer(item, prompt)
            line = question_line(item, prompt, context, reply, planted=planted)
            # ASCII JSON escapes a line separator inside a reply, so scoring, which
            # splits the file with splitlines(), finds exactly one line per question.
            out.write(json.dumps(line) + "\n")
            out.flush()
            saved.append(line)
    times = [float(line["seconds"]) for line in saved if line["seconds"] is not None]
    # Read again: a batch run writes its money into the file once the run is open.
    run = json.loads(run_file.read_text(encoding="utf-8"))
    run |= {
        "status": "complete",
        "finished": records.now(),
        "questions": len(saved),
        "seconds": {
            "total": sum(times) if times else None,
            "median": statistics.median(times) if times else None,
            "p95": records.p95(times) if times else None,
        },
        "tokens": {
            "input": sum(line["tokens"]["input"] for line in saved),
            "output": sum(line["tokens"]["output"] for line in saved),
        },
    }
    records.write_json(run_file, run)
