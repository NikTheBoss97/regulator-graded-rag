# Author: Nicola Antonello
import json
import sys
import types
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from regulator_graded_rag import generate, generation
from regulator_graded_rag.claude_batch import (
    OVERHEAD,
    PILOT_RATIO,
    BatchError,
    Facts,
    NoMeasurement,
    NotSent,
    SdkBatches,
    cost_usd,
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
from regulator_graded_rag.contexts import Context
from regulator_graded_rag.generation import question_line
from regulator_graded_rag.generation_configs import Claude
from regulator_graded_rag.prompts import SCHEMA, Given, build_prompt
from regulator_graded_rag.records import spent_usd
from tests.unit.test_generation import (
    ASK,
    CONTEXT,
    ITEMS,
    PROMPT,
    item,
    lines,
    write_config,
    write_gold,
    write_run,
)

FIXTURES = Path(__file__).parent / "fixtures" / "claude"
PRICES = "https://www.example.com/pricing"
CUTOFFS = "https://www.example.com/models"
FACTS = Facts(
    input=1.0,
    output=5.0,
    up_to=0,
    cutoff="2026-06",
    prices_source=PRICES,
    cutoff_source=CUTOFFS,
)
HAIKU = Facts(
    input=0.05,
    output=0.25,
    up_to=100_000,
    cutoff="2026-06",
    prices_source=PRICES,
    cutoff_source=CUTOFFS,
)
CLAUDE = Claude("claude-haiku-5-5", "disabled", "medium", 2048)
REQUEST = request(ASK.id, PROMPT, CLAUDE)
IDS = [it.id for it in ITEMS]
# The recorded success is Opus's end-to-end answer to 24-0007-Q1 in the Claude pilot,
# a thinking block and then the text. Its context holds the item's question and the
# text the index holds for the passage it quotes.
RECORDED = json.loads((FIXTURES / "succeeded_context.json").read_text(encoding="utf-8"))
RECORDED_GIVEN = [Given(p["passage_id"], p["text"]) for p in RECORDED["given"]]
RECORDED_ASK = item(RECORDED["id"], RECORDED["question"])
RECORDED_PROMPT = build_prompt(RECORDED["mode"], RECORDED_ASK.question, RECORDED_GIVEN)
RECORDED_CONTEXT = Context(tuple(RECORDED_GIVEN), ())
# What the recorded success cost at FACTS's prices: 5,686 tokens in, 364 out.
EACH = (5_686 * 1.0 + 364 * 5.0) / 1_000_000


def recorded(kind: str, custom_id: str = ASK.id) -> dict[str, Any]:
    """A result as the API returns it: a recorded fixture, an expired or canceled
    request, or a request the API found invalid."""
    if kind in ("canceled", "expired"):
        return {"custom_id": custom_id, "result": {"type": kind}}
    name = "errored" if kind == "invalid" else kind
    text = (FIXTURES / f"{name}.json").read_text(encoding="utf-8")
    result: dict[str, Any] = json.loads(text)
    if kind == "invalid":
        result["result"]["error"]["error"] = {
            "type": "invalid_request_error",
            "message": "output_config.format.schema: a keyword is not supported",
        }
    return {**result, "custom_id": custom_id}


class FakeBatches:
    """The Batch API as a script: each request's result in each batch that holds it.
    A batch is in progress for its first `polls` checks, then ends after 90 seconds;
    with `error`, the API answers create with that error."""

    def __init__(
        self,
        script: Mapping[str, Sequence[str]],
        *,
        polls: int = 0,
        error: Exception | None = None,
    ) -> None:
        self.script = script
        self.polls = polls
        self.error = error
        self.sent: list[list[str]] = []
        self.checks: Counter[str] = Counter()

    def create(self, requests: Sequence[Mapping[str, Any]]) -> str:
        if self.error is not None:
            raise self.error
        self.sent.append([str(each["custom_id"]) for each in requests])
        return f"msgbatch_{len(self.sent)}"

    def status(self, batch_id: str) -> tuple[str, dict[str, int], float | None]:
        self.checks[batch_id] += 1
        if self.checks[batch_id] <= self.polls:
            return "in_progress", {"processing": len(self._ids(batch_id))}, None
        kinds = Counter(each["result"]["type"] for each in self.results(batch_id))
        return "ended", dict(kinds), 90.0

    def results(self, batch_id: str) -> list[dict[str, Any]]:
        number = int(batch_id.removeprefix("msgbatch_"))
        earlier = self.sent[: number - 1]
        return [
            recorded(self.script[id_][sum(id_ in batch for batch in earlier)], id_)
            for id_ in self._ids(batch_id)
        ]

    def _ids(self, batch_id: str) -> list[str]:
        return self.sent[int(batch_id.removeprefix("msgbatch_")) - 1]


class Stopped(Exception):
    """The command stopped while it waited, as when the laptop closes."""


def stop(seconds: float) -> None:
    raise Stopped


def start_run(root: Path, name: str = "r") -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    run = {"status": "running", "cost_usd": 0.0, "pending_usd": 0.0}
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return folder


def run_file(folder: Path) -> dict[str, Any]:
    run: dict[str, Any] = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    return run


def send(
    fake: FakeBatches,
    folder: Path,
    requests: Sequence[dict[str, Any]] = (REQUEST,),
    *,
    worst: float = 0.1,
    cap: float = 1.0,
    sleep: Callable[[float], None] = lambda seconds: None,
) -> dict[str, dict[str, Any]]:
    """Send the requests under the cap, each at a worst case of `worst`, with the money
    spent read from every run next to the folder."""
    return run_batches(
        fake,
        requests,
        folder,
        facts=FACTS,
        worst_of=lambda batch: worst * len(batch),
        spent_of=lambda: spent_usd(folder.parent),
        cap=cap,
        sleep=sleep,
        progress=lambda message: None,
    )


def toml(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def write_models(folder: Path, **change: object) -> Path:
    """Haiku's facts, checked today unless the change says otherwise; a fact changed to
    None is left out."""
    facts: dict[str, object] = {
        "input": 0.05,
        "output": 0.25,
        "up_to": 100_000,
        "cutoff": "2026-06",
        "checked": date.today(),
        "prices_source": PRICES,
        "cutoff_source": CUTOFFS,
    } | change
    body = "".join(
        f"{key} = {toml(value)}\n" for key, value in facts.items() if value is not None
    )
    path = folder / "claude-models.toml"
    path.write_text(f"[claude-haiku-5-5]\n{body}", encoding="utf-8")
    return path


def pilot_run(
    root: Path,
    name: str,
    measured: Sequence[tuple[int, int]],
    *,
    model: str = "claude-haiku-5-5",
    mode: str = "oracle",
    split: str = "dev",
) -> Path:
    """A complete run whose lines read these characters and input tokens."""
    folder = root / name
    folder.mkdir(parents=True)
    run = {
        "status": "complete",
        "mode": mode,
        "split": split,
        "identity": {"model": model},
    }
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    text = "".join(
        json.dumps(
            {"id": f"q{n}", "chars": chars, "tokens": {"input": got, "output": 9}}
        )
        + "\n"
        for n, (chars, got) in enumerate(measured)
    )
    (folder / "questions.jsonl").write_text(text, encoding="utf-8")
    return folder


def test_a_request_states_every_setting_and_nothing_else() -> None:
    # Every setting is stated, defaults included, so a changed default cannot change a
    # run; a fallback would answer with another model (ADR-0028).
    sonnet = Claude("claude-sonnet-5-5", "between_tools", "high", 2048)
    sent = request(ASK.id, PROMPT, sonnet)
    assert sent == {
        "custom_id": "99-0001-Q1",
        "params": {
            "model": "claude-sonnet-5-5",
            "max_tokens": 2048,
            "system": PROMPT.system,
            "messages": [{"role": "user", "content": PROMPT.user}],
            "thinking": {"type": "between_tools"},
            "output_config": {
                "format": {"type": "json_schema", "schema": SCHEMA},
                "effort": "high",
            },
        },
    }
    assert not {"temperature", "fallbacks", "stream", "speed"} & set(sent["params"])


def test_the_worst_case_uses_the_full_output_limit() -> None:
    # 1,001 characters at half a token each round up to 501 tokens, plus 1,000; every
    # answer is assumed to use all of its 2,048 output tokens.
    worst = worst_case_usd([1_001, 3_000], 2_048, FACTS, PILOT_RATIO, OVERHEAD)
    assert worst == pytest.approx(((1_501 + 2_500) * 1.0 + 2 * 2_048 * 5.0) / 1e6)


def test_a_prompt_that_could_pass_the_price_limit_is_refused() -> None:
    # Haiku's batch price holds for prompts of up to 100,000 tokens.
    assert worst_case_usd([198_000], 2_048, HAIKU, PILOT_RATIO, OVERHEAD) > 0
    with pytest.raises(ValueError, match="100,000"):
        worst_case_usd([198_002], 2_048, HAIKU, PILOT_RATIO, OVERHEAD)
    with pytest.raises(ValueError, match="100,000"):
        cost_usd({"input_tokens": 100_001, "output_tokens": 10}, HAIKU)


def test_a_batch_over_the_cap_is_not_sent(tmp_path: Path) -> None:
    assert may_send(0.4, 0.6, 1.0) and not may_send(0.41, 0.6, 1.0)
    write_run(tmp_path, "earlier", {"cost_usd": 0.5, "pending_usd": 0.0})
    folder = start_run(tmp_path)
    fake = FakeBatches({ASK.id: ["succeeded"]})
    with pytest.raises(BatchError, match="cap"):
        send(fake, folder, worst=0.6)
    assert fake.sent == [] and run_file(folder)["pending_usd"] == 0.0


def test_a_pending_batch_counts_as_spent_at_its_worst_case(tmp_path: Path) -> None:
    # A command stopped while its batch runs leaves the batch's worst case in its run
    # file, so no later run can pass the cap by forgetting a batch that may still cost.
    first = start_run(tmp_path, "first")
    with pytest.raises(Stopped):
        send(
            FakeBatches({ASK.id: ["succeeded"]}, polls=1), first, worst=0.6, sleep=stop
        )
    assert spent_usd(tmp_path) == pytest.approx(0.6)
    second = start_run(tmp_path, "second")
    fake = FakeBatches({ASK.id: ["succeeded"]})
    with pytest.raises(BatchError, match="cap"):
        send(fake, second, worst=0.6)
    assert fake.sent == []


def test_a_saved_batch_id_is_resumed_not_resent(tmp_path: Path) -> None:
    folder = start_run(tmp_path)
    fake = FakeBatches({ASK.id: ["succeeded"]}, polls=1)
    with pytest.raises(Stopped):
        send(fake, folder, sleep=stop)
    saved = json.loads((folder / "batches.json").read_text(encoding="utf-8"))
    assert [entry["id"] for entry in saved] == ["msgbatch_1"]
    results = send(fake, folder)
    assert fake.sent == [[ASK.id]]
    assert results == {ASK.id: recorded("succeeded")}
    run = run_file(folder)
    assert (run["pending_usd"], run["batch_seconds"]) == (0.0, 90.0)
    assert run["cost_usd"] == pytest.approx(EACH)


def test_errored_requests_go_in_a_follow_up_batch(tmp_path: Path) -> None:
    folder = start_run(tmp_path)
    script = {
        IDS[0]: ["succeeded"],
        IDS[1]: ["errored", "expired", "succeeded"],
        IDS[2]: ["canceled", "succeeded"],
    }
    fake = FakeBatches(script)
    sizes: list[int] = []
    spent: list[float] = []

    def worst_of(batch: Sequence[Mapping[str, Any]]) -> float:
        sizes.append(len(batch))
        return 0.1 * len(batch)

    def spent_of() -> float:
        spent.append(spent_usd(tmp_path))
        return spent[-1]

    results = run_batches(
        fake,
        [request(id_, PROMPT, CLAUDE) for id_ in IDS],
        folder,
        facts=FACTS,
        worst_of=worst_of,
        spent_of=spent_of,
        cap=1.0,
        progress=lambda message: None,
    )
    assert fake.sent == [IDS, IDS[1:], IDS[1:2]]
    # The check is redone before every batch, on that batch alone, with what the
    # batches before it cost.
    assert sizes == [3, 2, 1]
    assert spent == pytest.approx([0.0, EACH, 2 * EACH])
    assert {
        id_: got["result"]["type"] for id_, got in results.items()
    } == dict.fromkeys(IDS, "succeeded")
    assert run_file(folder)["cost_usd"] == pytest.approx(3 * EACH)


def test_failures_after_three_batches_keep_their_last_result(tmp_path: Path) -> None:
    fake = FakeBatches({ASK.id: ["errored", "errored", "expired"]})
    results = send(fake, start_run(tmp_path))
    assert len(fake.sent) == 3
    assert results[ASK.id]["result"] == {"type": "expired"}


def test_an_invalid_request_stops_the_command(tmp_path: Path) -> None:
    # A request the API finds invalid fails the same way each time it is sent, so the
    # command stops instead of resending it, once the batch's cost is recorded.
    folder = start_run(tmp_path)
    fake = FakeBatches({IDS[0]: ["succeeded"], IDS[1]: ["invalid"]})
    with pytest.raises(BatchError, match="invalid_request_error"):
        send(fake, folder, [request(id_, PROMPT, CLAUDE) for id_ in IDS[:2]])
    assert len(fake.sent) == 1
    run = run_file(folder)
    assert run["pending_usd"] == 0.0 and run["cost_usd"] == pytest.approx(EACH)


def test_a_batch_the_api_refused_is_not_counted(tmp_path: Path) -> None:
    # An answer of 4xx proves the API made no batch, so its worst case is not spent.
    folder = start_run(tmp_path)
    fake = FakeBatches({}, error=NotSent("the API refused the batch (400)"))
    with pytest.raises(NotSent):
        send(fake, folder, worst=0.6)
    assert json.loads((folder / "batches.json").read_text(encoding="utf-8")) == []
    assert run_file(folder)["pending_usd"] == 0.0


def test_a_batch_that_may_have_been_made_stays_counted(tmp_path: Path) -> None:
    # Without the API's answer the batch may exist: its worst case stays spent, and the
    # run waits for the owner rather than send it again.
    folder = start_run(tmp_path)
    lost = FakeBatches({}, error=BatchError("the batch may have been made: timed out"))
    with pytest.raises(BatchError, match="may have been made"):
        send(lost, folder, worst=0.6)
    assert run_file(folder)["pending_usd"] == pytest.approx(0.6)
    again = FakeBatches({ASK.id: ["succeeded"]})
    with pytest.raises(BatchError, match="batches.json"):
        send(again, folder)
    assert again.sent == []


def test_a_list_corrected_by_hand_counts_only_its_own_batches(tmp_path: Path) -> None:
    # The Console shows no such batch, so the owner removes its entry as the message
    # says: the resume counts the batch that sends its requests again, not the removed
    # one's worst case on top.
    folder = start_run(tmp_path)
    lost = FakeBatches({}, error=BatchError("the batch may have been made: timed out"))
    with pytest.raises(BatchError, match="may have been made"):
        send(lost, folder, worst=0.6)
    (folder / "batches.json").write_text("[]", encoding="utf-8")
    fake = FakeBatches({ASK.id: ["succeeded"]})
    assert send(fake, folder, worst=0.6) == {ASK.id: recorded("succeeded")}
    assert fake.sent == [[ASK.id]]
    assert run_file(folder)["pending_usd"] == 0.0


def test_a_resume_takes_the_money_from_the_list(tmp_path: Path) -> None:
    # A stop between the list and the run file leaves the batch's cost in the list
    # alone: the resume writes the run file's money from the list again.
    folder = start_run(tmp_path)
    fake = FakeBatches({ASK.id: ["succeeded"]})
    send(fake, folder, worst=0.6)
    stale = {"cost_usd": 0.0, "pending_usd": 0.6, "batch_seconds": None}
    (folder / "run.json").write_text(
        json.dumps(run_file(folder) | stale), encoding="utf-8"
    )
    send(fake, folder, worst=0.6)
    assert fake.sent == [[ASK.id]]
    run = run_file(folder)
    assert (run["pending_usd"], run["batch_seconds"]) == (0.0, 90.0)
    assert run["cost_usd"] == pytest.approx(EACH)


def test_a_refusal_keeps_its_category() -> None:
    reply = reply_of(recorded("refusal"), FACTS)
    assert (reply.raw, reply.stop, reply.refusal) == ("", "refusal", "general_harms")
    line = question_line(ASK, PROMPT, CONTEXT, reply)
    assert (line["outcome"], line["refusal"], line["final_verdict"]) == (
        "refusal",
        "general_harms",
        None,
    )


def test_cost_is_usage_times_the_batch_prices() -> None:
    usage = {
        "input_tokens": 2_000_000,
        "output_tokens": 100_000,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": None,
    }
    assert cost_usd(usage, FACTS) == pytest.approx(2.0 + 0.5)


@pytest.mark.parametrize(
    "field", ["cache_creation_input_tokens", "cache_read_input_tokens"]
)
def test_cache_tokens_are_refused(field: str) -> None:
    # The requests never ask for the prompt cache, whose prices are not the batch's.
    with pytest.raises(ValueError, match=field):
        cost_usd({"input_tokens": 10, "output_tokens": 1, field: 5}, FACTS)


def test_facts_not_checked_today_are_refused(tmp_path: Path) -> None:
    path = write_models(tmp_path, checked=date(2026, 12, 15))
    with pytest.raises(ConfigError, match="2026-12-15"):
        load_models(path, date(2026, 12, 16))
    assert load_models(path, date(2026, 12, 15)) == {"claude-haiku-5-5": HAIKU}


def test_a_resume_needs_the_prices_its_run_recorded(tmp_path: Path) -> None:
    # A local model's run records no batch prices, so a Claude config cannot resume it.
    with pytest.raises(ConfigError, match="no batch prices"):
        recorded_facts(start_run(tmp_path))


@pytest.mark.parametrize(
    "change",
    [
        {"input": None},
        {"tier": "batch"},
        {"output": True},
        {"input": 0},
        {"up_to": -1},
        {"up_to": 1.5},
        {"cutoff": "2026-13"},
        {"checked": "2026-12-16"},
        {"prices_source": ""},
    ],
)
def test_a_models_file_states_every_fact(
    tmp_path: Path, change: dict[str, object]
) -> None:
    with pytest.raises(ConfigError, match="claude-haiku-5-5"):
        load_models(write_models(tmp_path, **change), date.today())


@pytest.mark.parametrize(
    ("kind", "outcome", "stop", "verdict", "tokens"),
    [
        ("succeeded", "answer", "end_turn", "no", (5_686, 364)),
        ("refusal", "refusal", "refusal", None, (1_234, 3)),
        ("cut_off", "format_failure", "max_tokens", None, (1_234, 2_048)),
        ("errored", "format_failure", "errored", None, (0, 0)),
        ("expired", "format_failure", "expired", None, (0, 0)),
    ],
)
def test_a_recorded_result_replays_to_its_question_line(
    kind: str, outcome: str, stop: str, verdict: str | None, tokens: tuple[int, int]
) -> None:
    result = recorded(kind)
    reply = reply_of(result, FACTS)
    line = question_line(RECORDED_ASK, RECORDED_PROMPT, RECORDED_CONTEXT, reply)
    assert (line["outcome"], line["stop"], line["final_verdict"]) == (
        outcome,
        stop,
        verdict,
    )
    assert (line["tokens"]["input"], line["tokens"]["output"]) == tokens
    # A failed request has no text; the line keeps the whole response and its cost at
    # the batch prices, and a batch has no time per question.
    assert (line["raw"] is None) == (kind in ("errored", "expired"))
    assert line["response"] == result["result"]
    assert line["cost_usd"] == pytest.approx((tokens[0] * 1.0 + tokens[1] * 5.0) / 1e6)
    assert line["seconds"] is None


def test_a_verified_quote_replays_as_verified() -> None:
    # The answer's thinking block is not its text: only the text block is read.
    reply = reply_of(recorded("succeeded"), FACTS)
    line = question_line(RECORDED_ASK, RECORDED_PROMPT, RECORDED_CONTEXT, reply)
    assert line["order_kept"] is True
    assert [check["reason"] for check in line["checks"]] == [None, None]


def test_the_measured_ratio_is_a_tenth_above_the_largest(tmp_path: Path) -> None:
    # Only the model's complete dev runs in that mode count; a line that read no
    # tokens, as an errored request's, says nothing about the ratio.
    runs = [
        pilot_run(tmp_path, "a", [(1_000, 400), (2_000, 600), (500, 0)]),
        pilot_run(tmp_path, "b", [(100, 90)], mode="closed_book"),
        pilot_run(tmp_path, "c", [(100, 90)], model="claude-opus-5-5"),
        pilot_run(tmp_path, "d", [(100, 90)], split="heldout"),
    ]
    assert measured_ratio(runs, "claude-haiku-5-5", "oracle") == pytest.approx(0.44)
    with pytest.raises(NoMeasurement):
        measured_ratio(runs[1:], "claude-haiku-5-5", "oracle")
    errored = pilot_run(tmp_path, "e", [(500, 0)])
    with pytest.raises(NoMeasurement):
        measured_ratio([errored], "claude-haiku-5-5", "oracle")


def fake_anthropic(
    monkeypatch: pytest.MonkeyPatch, failure: str | None = None
) -> list[tuple[str, int]]:
    """A stand-in for the SDK, which the unit tests never install. It records each
    call with the retries in effect, and fails as `failure` says: a status code, a
    lost connection, or missing credentials."""
    calls: list[tuple[str, int]] = []

    class AnthropicError(Exception):
        pass

    class APIError(AnthropicError):
        pass

    class APIStatusError(APIError):
        def __init__(self, status_code: int) -> None:
            super().__init__(f"Error code: {status_code}")
            self.status_code = status_code

    class APIConnectionError(APIError):
        pass

    class Anthropic:
        def __init__(self, *, max_retries: int = 2) -> None:
            self.max_retries = max_retries
            self.messages = types.SimpleNamespace(batches=self)

        def with_options(self, *, max_retries: int) -> Anthropic:
            return Anthropic(max_retries=max_retries)

        def list(self, *, limit: int) -> Sequence[object]:
            calls.append(("list", self.max_retries))
            if failure == "credentials":
                raise TypeError('"Could not resolve authentication method."')
            return []

        def create(self, *, requests: Sequence[Mapping[str, Any]]) -> object:
            calls.append(("create", self.max_retries))
            if failure == "connection":
                raise APIConnectionError("Connection error.")
            if failure is not None:
                raise APIStatusError(int(failure))
            return types.SimpleNamespace(id="msgbatch_1")

    module = types.ModuleType("anthropic")
    vars(module).update(
        Anthropic=Anthropic,
        AnthropicError=AnthropicError,
        APIError=APIError,
        APIStatusError=APIStatusError,
        APIConnectionError=APIConnectionError,
    )
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return calls


def test_the_sdk_sends_each_batch_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # The API takes no idempotency key, so a create the SDK retried after a lost answer
    # could start a second paid batch: it runs without retries, after a free request
    # has checked the credentials.
    calls = fake_anthropic(monkeypatch)
    assert SdkBatches().create([REQUEST]) == "msgbatch_1"
    assert calls == [("list", 2), ("create", 0)]


@pytest.mark.parametrize(
    ("failure", "made"),
    [("400", False), ("429", False), ("500", None), ("connection", None)],
)
def test_only_a_refusal_proves_no_batch_was_made(
    monkeypatch: pytest.MonkeyPatch, failure: str, made: bool | None
) -> None:
    fake_anthropic(monkeypatch, failure)
    with pytest.raises(BatchError) as raised:
        SdkBatches().create([REQUEST])
    assert isinstance(raised.value, NotSent) == (made is False)


def test_the_sdk_stops_the_command_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_anthropic(monkeypatch, "credentials")
    with pytest.raises(BatchError, match="authentication"):
        SdkBatches()


def test_the_sdk_is_needed_only_to_send(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(BatchError, match="--group claude"):
        SdkBatches()


def write_claude_config(folder: Path, name: str) -> Path:
    path = folder / f"{name}.toml"
    path.write_text(
        f'name = "{name}"\nmode = "closed_book"\n\n[generator]\nkind = "claude"\n'
        'model = "claude-haiku-5-5"\nthinking = "disabled"\neffort = "medium"\n'
        "max_tokens = 2048\n",
        encoding="utf-8",
    )
    return path


def claude_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sdk: Callable[[], object]
) -> list[str]:
    """The command for a closed-book Haiku run over ITEMS, with today's facts and sdk
    in place of the Batch API."""
    gold = write_gold(tmp_path, ITEMS)
    config = write_claude_config(tmp_path, "closed-book-haiku")
    monkeypatch.setattr(generate, "MODELS", write_models(tmp_path))
    monkeypatch.setattr(generate, "SdkBatches", sdk)
    runs = tmp_path / "runs"
    return ["--split", "dev", "--config", str(config), "--gold", str(gold)] + [
        "--runs",
        str(runs),
    ]


def no_sdk() -> object:
    pytest.fail("the command reached for the Batch API")


def test_an_estimate_prints_the_worst_case_and_sends_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = claude_command(tmp_path, monkeypatch, no_sdk)
    earlier = {"cost_usd": 0.25, "pending_usd": 0.5}
    write_run(tmp_path / "runs", "2026-12-01-earlier-dev-1", earlier)
    assert generate.main([*argv, "--estimate"]) == 0
    chars = [build_prompt("closed_book", it.question, ()).chars for it in ITEMS]
    worst = worst_case_usd(chars, 2048, HAIKU, PILOT_RATIO, OVERHEAD)
    out = capsys.readouterr().out
    assert f"${worst:.4f}" in out and "$0.7500" in out
    assert "0.5 tokens per character" in out
    names = [path.name for path in (tmp_path / "runs").iterdir()]
    assert names == ["2026-12-01-earlier-dev-1"]


def test_an_estimate_uses_the_ratio_the_pilot_measured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = claude_command(tmp_path, monkeypatch, no_sdk)
    name = "2026-12-16-pilot-haiku-closed-book-dev-1"
    pilot_run(tmp_path / "runs", name, [(2_000, 800)], mode="closed_book")
    assert generate.main([*argv, "--estimate"]) == 0
    assert "0.44 tokens per character" in capsys.readouterr().out


def test_a_claude_run_needs_a_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = claude_command(tmp_path, monkeypatch, no_sdk)
    assert generate.main(argv) == 1
    assert "--cap" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()


def test_a_claude_run_over_its_cap_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = claude_command(tmp_path, monkeypatch, no_sdk)
    assert generate.main([*argv, "--cap", "0.001"]) == 1
    assert "cap" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()


def test_a_claude_run_records_each_answer_with_its_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBatches({id_: ["succeeded"] for id_ in IDS})
    argv = claude_command(tmp_path, monkeypatch, lambda: fake)
    assert generate.main([*argv, "--cap", "1"]) == 0
    assert fake.sent == [IDS]
    [folder] = (tmp_path / "runs").iterdir()
    run = run_file(folder)
    each = (5_686 * 0.05 + 364 * 0.25) / 1_000_000
    assert (run["status"], run["questions"], run["pending_usd"]) == ("complete", 3, 0.0)
    assert run["cost_usd"] == pytest.approx(3 * each)
    prices = {"input": 0.05, "output": 0.25, "up_to": 100_000, "source": PRICES}
    assert run["identity"] == {"model": "claude-haiku-5-5", "batch_prices": prices}
    assert run["cutoff"] == {"date": "2026-06", "source": CUTOFFS}
    # A batch has no time per question: the run keeps the batch's own time instead.
    assert (run["seconds"]["total"], run["batch_seconds"]) == (None, 90.0)
    saved = lines(folder)
    assert [line["seconds"] for line in saved] == [None, None, None]
    assert [line["cost_usd"] for line in saved] == pytest.approx([each] * 3)
    assert (folder / "scores.json").exists()


class Closing(FakeBatches):
    """The Batch API while the laptop closes: the command stops at its first check of
    a batch, which goes on running."""

    closing = True

    def status(self, batch_id: str) -> tuple[str, dict[str, int], float | None]:
        if self.closing:
            raise Stopped
        return super().status(batch_id)


def test_a_stopped_claude_run_resumes_later_at_the_prices_it_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A batch may run for a day while the laptop closes and updates. The resume needs
    # no models file checked that day, prices the batch at the facts the run recorded
    # whatever the file says now, and a new machine writes none of its answers. The
    # cap lets the run's worst case pass once, not again for its pending batch.
    fake = Closing({id_: ["succeeded"] for id_ in IDS})
    argv = claude_command(tmp_path, monkeypatch, lambda: fake)
    chars = [build_prompt("closed_book", it.question, ()).chars for it in ITEMS]
    cap = str(1.5 * worst_case_usd(chars, 2048, HAIKU, PILOT_RATIO, OVERHEAD))
    with pytest.raises(Stopped):
        generate.main([*argv, "--cap", cap])
    [folder] = (tmp_path / "runs").iterdir()
    yesterday = date.today() - timedelta(days=1)
    write_models(tmp_path, checked=yesterday, input=0.5, output=2.5)
    updated = {
        "platform": "Windows-11-10.0.26301-SP0",
        "python": "3.14.7",
        "processor": "Intel64",
    }
    monkeypatch.setattr(generation, "machine", lambda: updated)
    fake.closing = False
    assert generate.main([*argv, "--cap", cap, "--resume", folder.name]) == 0
    assert fake.sent == [IDS]
    run = run_file(folder)
    each = (5_686 * 0.05 + 364 * 0.25) / 1_000_000
    assert (run["status"], run["pending_usd"]) == ("complete", 0.0)
    assert run["cost_usd"] == pytest.approx(3 * each)


@pytest.mark.parametrize("flag", [["--estimate"], ["--cap", "1"]])
def test_the_claude_flags_are_refused_for_a_local_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: list[str],
) -> None:
    gold = write_gold(tmp_path, ITEMS)
    config = write_config(tmp_path, "closed-book-local", "closed_book")

    def started(config: object) -> object:
        pytest.fail("the command started a local generator")

    monkeypatch.setattr(generate, "_generator", started)
    argv = ["--split", "dev", "--config", str(config), "--gold", str(gold)]
    assert generate.main([*argv, "--runs", str(tmp_path / "runs"), *flag]) == 1
    assert "Claude" in capsys.readouterr().out
