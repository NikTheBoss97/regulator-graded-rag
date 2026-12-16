# Author: Nicola Antonello
"""Claude's answers through the Message Batches API, under a hard cap (ADR-0028).

Every request states every setting, defaults included, and nothing else: no
temperature, fallbacks, stream or speed. A batch is sent only when three amounts fit
under the cap together: the money spent so far, the worst case of every sent batch not
yet fetched, and its own worst case, which assumes every answer uses its full output
limit. That worst case is written into the run file before the batch is sent, so a
batch sent by a stopped command still counts, and the batch's ID is saved the moment
the API returns it, so a stopped command resumes by ID instead of sending again.
Errored, canceled and expired requests go in follow-up batches, three batches in all; a
request the API finds invalid stops the command. A model's prices and stated cutoff come
from the models file, read from Anthropic's pages on the day the batches are sent.

Only SdkBatches needs the SDK, which the claude dependency group installs, and it
imports it when it is built, so nothing else needs that group.
"""

import json
import math
import re
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from regulator_graded_rag import records
from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.generation import REFUSED, Reply
from regulator_graded_rag.generation_configs import Claude
from regulator_graded_rag.prompts import SCHEMA, Prompt

MODELS = Path("eval/claude-models.toml")
# The pilot's worst-case input: half a token per character of the prompt, plus what
# the API adds to it, such as the answer schema (ADR-0028).
PILOT_RATIO = 0.5
OVERHEAD = 1_000
# A run's batches, the first included: the others resend the requests that failed.
BATCHES = 3
_FAILED = ("errored", "canceled", "expired")
_FACTS = {
    "input",
    "output",
    "up_to",
    "cutoff",
    "checked",
    "prices_source",
    "cutoff_source",
}
_MONTH = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")


class BatchError(RuntimeError):
    """A batch the command cannot send or use: it stops for the owner."""


class NotSent(BatchError):
    """The API refused a batch, so it made none, and none can cost anything."""


class NoMeasurement(ValueError):
    """No complete dev run measured the model's tokens per character in the mode."""


@dataclass(frozen=True)
class Facts:
    """A model's batch prices in USD per million tokens, the input tokens they hold to
    (0 when there is no limit), its stated training cutoff, and the pages that state
    them."""

    input: float
    output: float
    up_to: int
    cutoff: str
    prices_source: str
    cutoff_source: str


def _price(table: dict[str, Any], key: str, where: str) -> float:
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ConfigError(f"{where}: {key} is not a price in USD per million tokens")
    return float(value)


def load_models(path: Path, today: date) -> dict[str, Facts]:
    """Each model's facts. Refused with ConfigError unless every model states exactly
    its facts and was checked today: prices and cutoffs change, so they are read from
    Anthropic's pages on the day the batches are sent (ADR-0028)."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"{path.as_posix()}: {err}") from err
    facts: dict[str, Facts] = {}
    for model, table in data.items():
        where = f"{path.as_posix()} [{model}]"
        if not isinstance(table, dict) or set(table) != _FACTS:
            raise ConfigError(f"{where} states exactly {', '.join(sorted(_FACTS))}")
        up_to, cutoff, checked = table["up_to"], table["cutoff"], table["checked"]
        if isinstance(up_to, bool) or not isinstance(up_to, int) or up_to < 0:
            raise ConfigError(f"{where}: up_to is not a number of tokens, or 0")
        if not isinstance(cutoff, str) or not _MONTH.fullmatch(cutoff):
            raise ConfigError(f"{where}: cutoff is not a year and month")
        sources = (table["prices_source"], table["cutoff_source"])
        if not all(isinstance(source, str) and source for source in sources):
            raise ConfigError(f"{where}: a source is empty")
        # A TOML date-time is a date too, but the run day is a date alone.
        if type(checked) is not date:
            raise ConfigError(f"{where}: checked is not a date")
        if checked != today:
            raise ConfigError(
                f"{where} was checked on {checked}, not today ({today}): read the"
                " prices and the cutoff from Anthropic's pages again"
            )
        facts[model] = Facts(
            input=_price(table, "input", where),
            output=_price(table, "output", where),
            up_to=up_to,
            cutoff=cutoff,
            prices_source=table["prices_source"],
            cutoff_source=table["cutoff_source"],
        )
    return facts


def recorded_facts(folder: Path) -> Facts:
    """The model's facts a Claude run recorded when it started. A resumed run keeps
    them, so a batch sent one day is priced the same when it is fetched on another: a
    run's day is the day it starts (ADR-0028's amendment of 2026-12-16)."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    try:
        prices, cutoff = run["identity"]["batch_prices"], run["cutoff"]
        return Facts(
            input=prices["input"],
            output=prices["output"],
            up_to=prices["up_to"],
            cutoff=cutoff["date"],
            prices_source=prices["source"],
            cutoff_source=cutoff["source"],
        )
    except (KeyError, TypeError) as err:
        raise ConfigError(
            f"{folder.as_posix()} records no batch prices: a Claude config resumes only"
            " a Claude run"
        ) from err


def request(custom_id: str, prompt: Prompt, claude: Claude) -> dict[str, Any]:
    """One prompt's batch request. It states every setting, defaults included, so a
    changed default cannot change a run, and nothing else: a fallback would answer with
    another model, and the batch path takes no stream or speed (ADR-0028)."""
    return {
        "custom_id": custom_id,
        "params": {
            "model": claude.model,
            "max_tokens": claude.max_tokens,
            "system": prompt.system,
            "messages": [{"role": "user", "content": prompt.user}],
            "thinking": {"type": claude.thinking},
            "output_config": {
                "format": {"type": "json_schema", "schema": SCHEMA},
                "effort": claude.effort,
            },
        },
    }


def measured_ratio(runs: Sequence[Path], model: str, mode: str) -> float:
    """1.1 times the largest input tokens per character of the prompt among the lines
    the model answered in the mode, in complete dev runs: a full run's worst case
    starts from what the pilot measured (ADR-0028). A line that read no tokens, as an
    errored request's, measures nothing; NoMeasurement when no line remains."""
    ratios: list[float] = []
    for folder in runs:
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        identity = run.get("identity") or {}
        found = (run.get("status"), run.get("split"), run.get("mode"))
        if found != ("complete", "dev", mode) or identity.get("model") != model:
            continue
        text = (folder / "questions.jsonl").read_text(encoding="utf-8")
        for line in map(json.loads, text.splitlines()):
            if line["tokens"]["input"]:
                ratios.append(line["tokens"]["input"] / line["chars"])
    if not ratios:
        raise NoMeasurement(
            f"no complete dev run measured {model}'s tokens per character in {mode}"
        )
    return 1.1 * max(ratios)


def worst_case_usd(
    chars: Sequence[int], max_tokens: int, facts: Facts, ratio: float, overhead: int
) -> float:
    """The most a batch of prompts this long can cost: each prompt at ratio tokens per
    character plus overhead, and each answer at its full output limit. Refused with
    ValueError when a prompt could read more tokens than its price holds to."""
    inputs = [math.ceil(ratio * count) + overhead for count in chars]
    if facts.up_to and max(inputs, default=0) > facts.up_to:
        raise ValueError(
            f"a prompt could read {max(inputs):,} tokens, past the {facts.up_to:,}"
            " that its batch price holds to"
        )
    return (sum(inputs) * facts.input + len(inputs) * max_tokens * facts.output) / 1e6


def may_send(spent: float, worst: float, cap: float) -> bool:
    """Whether a batch fits under the cap: the money spent so far, every pending batch
    at its worst case included, and this batch's worst case (ADR-0028)."""
    return spent + worst <= cap


def cost_usd(usage: Mapping[str, Any], facts: Facts) -> float:
    """What a reply cost at the batch prices; its output tokens include its thinking.
    Refused with ValueError when it read or wrote the prompt cache, which the requests
    never ask for and whose prices are not the batch's, or when it read more tokens
    than its price holds to."""
    for field in ("cache_creation_input_tokens", "cache_read_input_tokens"):
        if usage.get(field):
            raise ValueError(
                f"a reply used the prompt cache ({field} {usage[field]}), whose prices"
                " are not the batch's"
            )
    read, wrote = int(usage["input_tokens"]), int(usage["output_tokens"])
    if facts.up_to and read > facts.up_to:
        raise ValueError(
            f"a reply read {read:,} tokens, past the {facts.up_to:,} that its batch"
            " price holds to"
        )
    return (read * facts.input + wrote * facts.output) / 1e6


def _cost(result: Mapping[str, Any], facts: Facts) -> float:
    """A result's cost: a reply's usage at the batch prices; a failed request costs
    nothing."""
    outcome = result["result"]
    if outcome["type"] != "succeeded":
        return 0.0
    return cost_usd(outcome["message"]["usage"], facts)


def reply_of(result: Mapping[str, Any], facts: Facts) -> Reply:
    """A batch result as a reply: a message gives its text blocks joined, why it
    stopped, its refusal's category and its tokens; an errored, canceled or expired
    request gives no text, and its kind as the stop. The question's line keeps the
    whole response and its cost, and a batch has no time per question (ADR-0028)."""
    outcome = result["result"]
    extra = {"response": outcome, "cost_usd": _cost(result, facts)}
    if outcome["type"] != "succeeded":
        return Reply(None, outcome["type"], None, 0, 0, None, extra)
    message = outcome["message"]
    text = "".join(
        block["text"] for block in message["content"] if block["type"] == "text"
    )
    stop = message["stop_reason"]
    details = message.get("stop_details") or {}
    refusal = details.get("category") if stop == REFUSED else None
    usage = message["usage"]
    return Reply(
        text, stop, refusal, usage["input_tokens"], usage["output_tokens"], None, extra
    )


class Batches(Protocol):
    def create(self, requests: Sequence[Mapping[str, Any]]) -> str: ...

    def status(self, batch_id: str) -> tuple[str, dict[str, int], float | None]: ...

    def results(self, batch_id: str) -> list[dict[str, Any]]: ...


class SdkBatches:
    """The Batch API through Anthropic's SDK, with the credentials the SDK finds: an
    API key in the environment, or a profile from ant auth login."""

    def __init__(self) -> None:
        try:
            import anthropic
        except ImportError as err:
            raise BatchError(
                "the Batch API needs the claude dependency group: run the command with"
                " uv run --group claude"
            ) from err
        try:
            self._client: Any = anthropic.Anthropic()
            # A free request, so missing credentials stop the command before any run
            # file is written. The SDK finds them when it first sends, and raises a
            # TypeError when there are none.
            self._client.messages.batches.list(limit=1)
        except (anthropic.AnthropicError, TypeError) as err:
            raise BatchError(f"the Batch API cannot be used: {err}") from err

    def create(self, requests: Sequence[Mapping[str, Any]]) -> str:
        """The new batch's ID. Sent once, without the SDK's retries: the API takes no
        idempotency key, so a retry after a lost answer could make a second paid batch.
        NotSent when the API refused the batch, which proves it made none."""
        import anthropic

        client = self._client.with_options(max_retries=0)
        try:
            batch = client.messages.batches.create(requests=[*map(dict, requests)])
        except anthropic.APIStatusError as err:
            if err.status_code < 500:
                raise NotSent(
                    f"the API refused the batch, so it made none: {err}"
                ) from err
            raise BatchError(f"the batch may have been made: {err}") from err
        except anthropic.APIError as err:
            raise BatchError(f"the batch may have been made: {err}") from err
        return str(batch.id)

    def status(self, batch_id: str) -> tuple[str, dict[str, int], float | None]:
        """The batch's state, its requests by state, and once it has ended, its
        seconds from creation to end."""
        batch = self._client.messages.batches.retrieve(batch_id)
        names = ("processing", "succeeded", "errored", "canceled", "expired")
        counts = {name: int(getattr(batch.request_counts, name)) for name in names}
        ended = batch.ended_at
        seconds = None if ended is None else (ended - batch.created_at).total_seconds()
        return str(batch.processing_status), counts, seconds

    def results(self, batch_id: str) -> list[dict[str, Any]]:
        """Each request's result as the API returned it."""
        results = self._client.messages.batches.results(batch_id)
        return [result.to_dict(mode="json") for result in results]


def _counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{state} {count}" for state, count in counts.items())


def _error_type(result: Mapping[str, Any]) -> str | None:
    outcome = result["result"]
    if outcome["type"] != "errored":
        return None
    error = (outcome.get("error") or {}).get("error") or {}
    return error.get("type")


def run_batches(
    batches: Batches,
    requests: Sequence[Mapping[str, Any]],
    folder: Path,
    *,
    facts: Facts,
    worst_of: Callable[[Sequence[Mapping[str, Any]]], float],
    spent_of: Callable[[], float],
    cap: float,
    wait: float = 300.0,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None],
) -> dict[str, dict[str, Any]]:
    """Each request's result by its custom ID, from batches sent under the cap.

    batches.json in the run's folder lists the run's batches, and run.json keeps what
    they cost, the worst case of those not yet fetched and their seconds. A stopped
    command resumes the batches the list names. A batch whose ID was never saved may
    exist, so the command stops until the owner finds it.
    """
    listed = folder / "batches.json"
    entries: list[dict[str, Any]] = (
        json.loads(listed.read_text(encoding="utf-8")) if listed.exists() else []
    )
    for entry in entries:
        if entry["id"] is None:
            raise BatchError(
                f"{listed.as_posix()} lists a batch sent at {entry['sent']} whose ID"
                " was never saved: it may exist and cost up to"
                f" ${entry['worst_usd']:.4f}, which stays counted. Look for it in the"
                " Claude Console, write its ID into the list if it exists or remove its"
                " entry if it does not, then resume the run"
            )
    results: dict[str, dict[str, Any]] = {}

    def save() -> None:
        records.write_json(listed, entries)
        run_file = folder / "run.json"
        run = json.loads(run_file.read_text(encoding="utf-8"))
        ended = [entry["seconds"] for entry in entries if entry["seconds"] is not None]
        run |= {
            "cost_usd": sum(
                entry["cost_usd"] for entry in entries if entry["cost_usd"] is not None
            ),
            "pending_usd": sum(
                entry["worst_usd"] for entry in entries if entry["cost_usd"] is None
            ),
            "batch_seconds": sum(ended) if ended else None,
        }
        records.write_json(run_file, run)

    def collect(entry: dict[str, Any]) -> None:
        """Wait for the batch to end, record its cost, and keep its results."""
        while True:
            state, counts, seconds = batches.status(entry["id"])
            if state == "ended":
                break
            progress(f"batch {entry['id']}: {state}, {_counts(counts)}")
            sleep(wait)
        got = {result["custom_id"]: result for result in batches.results(entry["id"])}
        missing = sorted(set(entry["requests"]) - set(got))
        if missing:
            raise BatchError(
                f"batch {entry['id']} ended without results for {', '.join(missing)}"
            )
        if entry["cost_usd"] is None:
            cost = sum(_cost(result, facts) for result in got.values())
            entry |= {"counts": counts, "seconds": seconds, "cost_usd": cost}
            save()
            progress(f"batch {entry['id']} ended: {_counts(counts)}, ${cost:.4f}")
        results.update(got)
        invalid = sorted(
            custom_id
            for custom_id, result in got.items()
            if _error_type(result) == "invalid_request_error"
        )
        if invalid:
            raise BatchError(
                f"the API found {', '.join(invalid)} invalid (invalid_request_error):"
                " the command stops, since sending it again fails the same way"
            )

    # The run file's money comes from the list: a resume writes it again, in case the
    # command stopped between the two files or the owner corrected the list by hand.
    save()
    for entry in entries:
        collect(entry)
    while len(entries) < BATCHES:
        due = [
            each
            for each in requests
            if each["custom_id"] not in results
            or results[each["custom_id"]]["result"]["type"] in _FAILED
        ]
        if not due:
            break
        spent, worst = spent_of(), worst_of(due)
        if not may_send(spent, worst, cap):
            raise BatchError(
                f"the money spent so far, ${spent:.4f} with every pending batch at its"
                f" worst case, and this batch's worst case, ${worst:.4f}, would pass"
                f" the cap of ${cap:.4f}: the command stops for the owner"
            )
        entry = {
            "id": None,
            "requests": [str(each["custom_id"]) for each in due],
            "worst_usd": worst,
            "sent": records.now(),
            "counts": None,
            "seconds": None,
            "cost_usd": None,
        }
        entries.append(entry)
        save()
        try:
            entry["id"] = batches.create(due)
        except NotSent:
            entries.remove(entry)
            save()
            raise
        save()
        progress(
            f"batch {len(entries)} of at most {BATCHES} is {entry['id']}:"
            f" {len(due)} requests, worst case ${worst:.4f}"
        )
        collect(entry)
    return results
