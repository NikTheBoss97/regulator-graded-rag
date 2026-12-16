# Author: Nicola Antonello
"""llama.cpp's smoke test (ADR-0026): the pinned build and a llama config's model answer
two questions that are not gold items, given their corpus passages. It takes the GPU
for a minute or two, so it runs only with RGR_LLAMA_SMOKE=1 and RGR_LLAMA_CONFIG naming
the config, under the models dependency group and with -s to see what it prints; it is
skipped where the build or the model file is absent, and CI replays recorded replies.

It checks that the chat template turns reasoning off, and on with a budget; that each
answer parses with its keys in the schema's order and holds a verified quote; and that
with a budget the reasoning comes back apart from an answer that still parses. It prints
each answer's verdict and tokens per second. With RGR_LLAMA_RECORD naming a folder, it
saves there the server's /props and its replies to the first question, reasoning off
and on, as unit fixtures, every local path spelled as a run records it. The reply with
reasoning keeps the log-probabilities of its answer and of the 16 tokens before it.
"""

import json
import os
from bisect import bisect_right
from collections.abc import Iterator, Mapping
from dataclasses import replace
from itertools import accumulate
from pathlib import Path
from typing import Any

import pytest

from regulator_graded_rag import llama
from regulator_graded_rag.answers import check_answer, in_order, parse_answer
from regulator_graded_rag.generation import Reply
from regulator_graded_rag.generation_configs import Llama, load_generation_config
from regulator_graded_rag.llama import (
    INSTALL,
    LOGS,
    PIN,
    BuildMissing,
    LlamaGenerator,
    LlamaServer,
    chat_request,
    load_pin,
    verified_binary,
)
from regulator_graded_rag.models import WeightsMissing, verified_file
from regulator_graded_rag.prompts import Given, Prompt, build_prompt

SMOKE = Path(__file__).parent / "fixtures" / "smoke.json"
BUDGET = 2048  # E13's reasoning budget
RECORD = os.environ.get("RGR_LLAMA_RECORD")
# Qwen's chat template closes an empty thought when reasoning is off.
EMPTY_THOUGHT = "<think>\n\n</think>\n\n"
KEPT = 16  # a recorded thought's tokens kept before its answer


class Local:
    """The pinned build, the config's model file and settings, and the build's record."""

    def __init__(
        self, binary: Path, model: Path, config: Llama, build: dict[str, str]
    ) -> None:
        self.binary = binary
        self.model = model
        self.config = config
        self.build = build

    def server(self, config: Llama, name: str, http: Any = None) -> LlamaServer:
        log = LOGS / f"smoke-{name}.log"
        return LlamaServer(self.binary, self.model, config, log=log, http=http)


class Recorder:
    """The server's own requests, keeping the body of each reply to a chat request."""

    def __init__(self) -> None:
        self.replies: list[Any] = []

    def __call__(self, path: str, body: Mapping[str, Any] | None) -> tuple[int, Any]:
        status, answer = llama._http(path, body)
        if path == "/v1/chat/completions":
            self.replies.append(answer)
        return status, answer


@pytest.fixture(scope="module")
def local() -> Local:
    if os.environ.get("RGR_LLAMA_SMOKE") != "1":
        pytest.skip("llama.cpp's smoke test runs with RGR_LLAMA_SMOKE=1")
    path = os.environ.get("RGR_LLAMA_CONFIG")
    if not path:
        pytest.fail("RGR_LLAMA_CONFIG names no llama config", pytrace=False)
    config = load_generation_config(Path(path))
    model = config.generator
    if not isinstance(model, Llama):
        pytest.fail(f"{config.name} does not answer with a local model", pytrace=False)
    try:
        binary, build = verified_binary(load_pin(PIN), INSTALL)
        file = verified_file(model.repo, model.revision, model.file, model.sha256)
    except (BuildMissing, WeightsMissing) as err:
        pytest.skip(str(err))
    return Local(binary, file, model, build)


def questions() -> list[tuple[str, Prompt, str]]:
    """Each smoke question's ID, its oracle prompt and its expected verdict."""
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    return [
        (
            question["id"],
            build_prompt(
                "oracle",
                question["question"],
                [Given(p["passage_id"], p["text"]) for p in question["passages"]],
            ),
            question["verdict"],
        )
        for question in smoke["questions"]
    ]


def strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, inner in value.items():
            yield from strings(key)
            yield from strings(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from strings(inner)


def record(name: str, value: Any) -> None:
    """Save the value, its local paths spelled as a run records them, as a unit
    fixture: refused if it still holds the home folder. A reply's tokens go one to a
    line."""
    assert RECORD is not None
    home = (str(Path.home()), Path.home().as_posix())
    assert not [text for text in strings(value) if any(h in text for h in home)]
    tokens = (value.get("choices") or [{}])[0].get("logprobs", {}).get("content")
    if tokens:
        value = copy_with(value, "{tokens}")
    text = json.dumps(value, indent=2, ensure_ascii=False)
    if tokens:
        lines = ",\n".join(
            "          " + json.dumps(token, ensure_ascii=False) for token in tokens
        )
        text = text.replace('"{tokens}"', "[\n" + lines + "\n        ]")
        assert json.loads(text)["choices"][0]["logprobs"]["content"] == tokens
    out = Path(RECORD) / name
    with out.open("w", encoding="utf-8", newline="\n") as file:
        file.write(text + "\n")


def copy_with(reply: dict[str, Any], tokens: Any) -> dict[str, Any]:
    """The reply with its tokens' list replaced."""
    [choice] = reply["choices"]
    logprobs = {**choice["logprobs"], "content": tokens}
    return {**reply, "choices": [{**choice, "logprobs": logprobs}]}


def cut(reply: dict[str, Any]) -> dict[str, Any]:
    """The reply with the log-probabilities of its answer and of the KEPT tokens before
    it only. Each token carries its five likeliest alternatives, so a reply that reasons
    for 2,000 tokens would make a fixture of over a megabyte; the tokens kept still put
    the thought's end before the answer."""
    [choice] = reply["choices"]
    tokens = choice["logprobs"]["content"]
    pieces = [bytes(token["bytes"]) for token in tokens]
    start = b"".join(pieces).rfind(choice["message"]["content"].encode("utf-8"))
    first = bisect_right(list(accumulate(map(len, pieces))), start)
    return copy_with(reply, tokens[max(first - KEPT, 0) :])


def report(item: str, reply: Reply, verdict: str, expected: str) -> None:
    timings = reply.extra["timings"]
    print(
        f"\n{item}: {verdict} (expected {expected}),"
        f" {timings['prompt_per_second']:,.1f} prompt tokens/s,"
        f" {timings['predicted_per_second']:,.1f} generated tokens/s,"
        f" {reply.output_tokens} tokens, stop {reply.stop}"
    )


def test_the_template_turns_reasoning_off_and_a_budget_turns_it_on(
    local: Local,
) -> None:
    [(_, prompt, _), *_] = questions()
    off = replace(local.config, reasoning_budget=0)
    on = replace(local.config, reasoning_budget=BUDGET)
    with local.server(off, "template") as server:
        quiet = server.call("/apply-template", chat_request(prompt, off))["prompt"]
        thinking = server.call("/apply-template", chat_request(prompt, on))["prompt"]
    if local.config.family == "qwen":
        assert quiet.endswith(EMPTY_THOUGHT)
        assert not thinking.endswith(EMPTY_THOUGHT)
    else:
        assert "<|think|>" not in quiet
        assert "<|think|>" in thinking


def test_each_answer_parses_in_order_with_a_verified_quote(local: Local) -> None:
    off = replace(local.config, reasoning_budget=0)
    recorder = Recorder()
    with local.server(off, "answers", http=recorder) as server:
        generator = LlamaGenerator(server, off, local.build)
        props = generator.identity()["props"]
        for item, prompt, expected in questions():
            reply = generator.answer(prompt)
            assert reply.raw is not None and in_order(reply.raw), reply.raw
            answer = parse_answer(reply.raw)
            given = {passage.passage_id: passage.text for passage in prompt.given}
            report(item, reply, answer.verdict, expected)
            assert any(check.verified() for check in check_answer(answer, given))
            assert reply.extra["verdict_logprobs"], "no log-probabilities came back"
            assert reply.extra["reasoning"] == {"text": None, "tokens": 0}
    if RECORD:
        record("props.json", props)
        record("reply.json", server.recorded(recorder.replies[0]))


def test_with_a_budget_the_reasoning_comes_apart_from_an_answer_that_parses(
    local: Local,
) -> None:
    on = replace(local.config, reasoning_budget=BUDGET)
    [(item, prompt, expected), *_] = questions()
    recorder = Recorder()
    with local.server(on, "reasoning", http=recorder) as server:
        reply = LlamaGenerator(server, on, local.build).answer(prompt)
    assert reply.raw is not None
    answer = parse_answer(reply.raw)
    report(item, reply, answer.verdict, expected)
    reasoning = reply.extra["reasoning"]
    print(f"{item}: {reasoning['tokens']} reasoning tokens")
    assert reasoning["text"] and reasoning["tokens"] > 0
    assert reply.extra["verdict_logprobs"], "no log-probabilities came back"
    if RECORD:
        record("reply-reasoning.json", cut(server.recorded(recorder.replies[0])))
