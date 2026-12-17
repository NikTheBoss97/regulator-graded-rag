# Author: Nicola Antonello
"""The pinned llama.cpp build (ADR-0026): downloaded only when asked for, kept only when
each zip matches its pin, extracted only inside its folder, and used only while every
installed file matches the record its install wrote."""

import copy
import hashlib
import io
import json
import re
import subprocess
import zipfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO

import pytest

from regulator_graded_rag import generate, llama
from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.generation import Reply
from regulator_graded_rag.generation_configs import Llama
from regulator_graded_rag.llama import (
    HOST,
    PIN,
    PORT,
    Asset,
    BuildMismatch,
    BuildMissing,
    LlamaGenerator,
    LlamaServer,
    Pin,
    PortInUse,
    ServerFailed,
    UnexpectedReasoning,
    WrongModel,
    chat_request,
    download_file,
    fitted_context,
    gpus,
    install,
    largest_layers,
    load_pin,
    server_command,
    too_long,
    verdict_logprobs,
    verified_binary,
)
from regulator_graded_rag.models import WeightsMissing
from regulator_graded_rag.prompts import SCHEMA, Given, build_prompt
from tests.unit.test_generation import ITEMS, write_config, write_gold


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


SERVER_ZIP = zip_bytes({"llama-server.exe": b"server", "ggml.dll": b"ggml"})
RUNTIME_ZIP = zip_bytes({"cudart64_12.dll": b"cudart"})
ZIPS = {"llama-b1-bin.zip": SERVER_ZIP, "cudart-llama-bin.zip": RUNTIME_ZIP}


def pin_of(zips: dict[str, bytes]) -> Pin:
    return Pin(
        tag="b1",
        commit="0" * 40,
        assets=tuple(
            Asset(name=name, size=len(data), sha256=hashlib.sha256(data).hexdigest())
            for name, data in zips.items()
        ),
    )


class Release:
    """The release's download page: it serves each zip's bytes and keeps the URLs it was
    asked for."""

    def __init__(self, served: dict[str, bytes]) -> None:
        self.served = served
        self.asked: list[str] = []

    def __call__(self, url: str, dest: Path) -> None:
        self.asked.append(url)
        dest.write_bytes(self.served[url.rsplit("/", 1)[1]])


def test_the_committed_pin_is_the_release_adr_0026_names() -> None:
    pin = load_pin(PIN)
    assert (pin.tag, pin.commit) == (
        "b13171",
        "88405c1afe4557e6e90e078650d94d61a3a568aa",
    )
    assert pin.assets == (
        Asset(
            name="llama-b13171-bin-win-cuda-12.4-x64.zip",
            size=377_856_069,
            sha256="eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b",
        ),
        Asset(
            name="cudart-llama-bin-win-cuda-12.4-x64.zip",
            size=391_443_627,
            sha256="8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        ),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": '"../llama.zip"'}, "name"),
        ({"name": '"bin/llama.zip"'}, "name"),
        ({"size": "0"}, "size"),
        ({"sha256": '"' + "EEB7" * 16 + '"'}, "sha256"),
    ],
)
def test_a_pin_that_names_no_plain_zip_is_refused(
    tmp_path: Path, change: dict[str, str], message: str
) -> None:
    # An asset's name becomes a file name under the install folder, so a name with a
    # folder in it is refused before anything is written. Values are TOML as written.
    asset = {
        "name": '"llama.zip"',
        "size": "1",
        "sha256": '"' + "e" * 64 + '"',
    } | change
    lines = [f"{key} = {value}" for key, value in asset.items()]
    path = tmp_path / "llama-cpp.toml"
    path.write_text(
        'tag = "b1"\ncommit = "' + "0" * 40 + '"\n\n[[assets]]\n' + "\n".join(lines),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=message):
        load_pin(path)


def test_an_installed_build_gives_its_binary_and_record(tmp_path: Path) -> None:
    pin = pin_of(ZIPS)
    release = Release(ZIPS)
    binary = install(pin, tmp_path, download=True, fetch=release)
    releases = "https://github.com/ggml-org/llama.cpp/releases/download/b1"
    assert release.asked == [f"{releases}/{name}" for name in ZIPS]
    assert binary == tmp_path / "b1" / "bin" / "llama-server.exe"
    assert binary.read_bytes() == b"server"
    assert verified_binary(pin, tmp_path) == (
        binary,
        {
            "commit": "0" * 40,
            "cudart-llama-bin.zip": hashlib.sha256(RUNTIME_ZIP).hexdigest(),
            "llama-b1-bin.zip": hashlib.sha256(SERVER_ZIP).hexdigest(),
            "llama-server.exe": hashlib.sha256(b"server").hexdigest(),
            "tag": "b1",
        },
    )
    # The zips are kept, so installing again downloads nothing.
    assert install(pin, tmp_path, download=False, fetch=release) == binary
    assert len(release.asked) == 2


@pytest.mark.parametrize(
    "served", [b"x" * len(SERVER_ZIP), SERVER_ZIP[:-1]], ids=["digest", "size"]
)
def test_a_zip_with_another_digest_is_refused_and_removed(
    tmp_path: Path, served: bytes
) -> None:
    release = Release(ZIPS | {"llama-b1-bin.zip": served})
    with pytest.raises(BuildMismatch, match="llama-b1-bin.zip"):
        install(pin_of(ZIPS), tmp_path, download=True, fetch=release)
    # Neither the zip nor its .part is left to pass for a download.
    assert list((tmp_path / "b1").iterdir()) == []


def test_a_kept_zip_that_changed_is_refused_and_removed(tmp_path: Path) -> None:
    (tmp_path / "b1").mkdir()
    kept = tmp_path / "b1" / "llama-b1-bin.zip"
    kept.write_bytes(b"x" * len(SERVER_ZIP))
    with pytest.raises(BuildMismatch, match="SHA-256"):
        install(pin_of(ZIPS), tmp_path, download=False, fetch=Release(ZIPS))
    assert not kept.exists()


@pytest.mark.parametrize(
    "name",
    [
        "../evil.dll",
        "/evil.dll",
        "sub/../../evil.dll",
        "C:/evil.dll",
        "C:evil.dll",
        "..\\evil.dll",
    ],
)
def test_members_outside_the_folder_are_refused(tmp_path: Path, name: str) -> None:
    zips = ZIPS | {
        "cudart-llama-bin.zip": zip_bytes({"cudart64_12.dll": b"c", name: b"x"})
    }
    root = tmp_path / "root"
    with pytest.raises(BuildMismatch, match="outside"):
        install(pin_of(zips), root, download=True, fetch=Release(zips))
    # Nothing is extracted, from either zip.
    assert sorted(path.name for path in (root / "b1").iterdir()) == sorted(zips)
    assert not [path for path in tmp_path.rglob("*") if path.suffix == ".dll"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("changed", "ggml.dll changed"),
        ("removed", "ggml.dll is missing"),
        ("added", "version.dll"),
    ],
)
def test_a_changed_installed_file_is_refused(
    tmp_path: Path, change: str, message: str
) -> None:
    # An added file counts too: Windows loads a DLL from the program's own folder first.
    pin = pin_of(ZIPS)
    install(pin, tmp_path, download=True, fetch=Release(ZIPS))
    folder = tmp_path / "b1" / "bin"
    if change == "changed":
        (folder / "ggml.dll").write_bytes(b"other")
    elif change == "removed":
        (folder / "ggml.dll").unlink()
    else:
        (folder / "version.dll").write_bytes(b"planted")
    with pytest.raises(BuildMismatch, match=message):
        verified_binary(pin, tmp_path)


def test_a_build_installed_from_other_zips_is_refused(tmp_path: Path) -> None:
    # The record names the pinned zips, so it must not vouch for a build made from others.
    install(pin_of(ZIPS), tmp_path, download=True, fetch=Release(ZIPS))
    repinned = pin_of(
        ZIPS | {"cudart-llama-bin.zip": zip_bytes({"cudart64_12.dll": b"new"})}
    )
    with pytest.raises(BuildMismatch, match="another build"):
        verified_binary(repinned, tmp_path)


def test_without_download_a_missing_zip_is_refused(tmp_path: Path) -> None:
    release = Release(ZIPS)
    with pytest.raises(BuildMissing, match="--download"):
        install(pin_of(ZIPS), tmp_path, download=False, fetch=release)
    assert release.asked == []


def test_a_build_never_installed_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BuildMissing, match="not installed"):
        verified_binary(pin_of(ZIPS), tmp_path)


def test_the_install_command_downloads_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(llama, "INSTALL", tmp_path)
    monkeypatch.setattr(llama, "download_file", lambda url, dest: asked.append(url))
    assert llama.main(["install"]) == 1
    assert "--download" in capsys.readouterr().err
    assert asked == []


def test_a_download_streams_to_its_file(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    source.write_bytes(SERVER_ZIP)
    dest = tmp_path / "dest.zip.part"
    download_file(source.as_uri(), dest)
    assert dest.read_bytes() == SERVER_ZIP


# The server and the local generator. The fixtures are what the smoke test recorded from
# the baseline model, Qwen3.5-4B at 4 bits: its server's /props and its replies to the
# first smoke question with reasoning off and with a 2,048-token budget, the second cut
# to the log-probabilities of its answer and of the 16 tokens before it.
FIXTURES = Path(__file__).parent / "fixtures" / "llama"
REPLY: dict[str, Any] = json.loads(
    (FIXTURES / "reply.json").read_text(encoding="utf-8")
)
REASONING: dict[str, Any] = json.loads(
    (FIXTURES / "reply-reasoning.json").read_text(encoding="utf-8")
)
PROPS: dict[str, Any] = json.loads(
    (FIXTURES / "props.json").read_text(encoding="utf-8")
)
LLAMA = Llama(
    repo="ggml-org/Qwen3.5-4B-GGUF",
    revision="8d43d974efc48399cb58957ad49c8b26bf5a109c",
    file="Qwen3.5-4B-Q4_K_M.gguf",
    sha256="217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14",
    family="qwen",
    context=32768,
    gpu_layers=99,
    cpu_moe=False,
    max_tokens=1024,
    reasoning_budget=0,
    seed=0,
    cutoff="",
    cutoff_source="model card at the pinned revision: none stated",
)
BINARY = Path(".cache/llama/b1/bin/llama-server.exe")
# The Hugging Face cache keeps the model under the owner's home folder.
MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--ggml-org--Qwen3.5-4B-GGUF/snapshots"
    / LLAMA.revision
    / LLAMA.file
)
BUILD = {
    "commit": "0" * 40,
    "tag": "b1",
    "llama-b1-bin.zip": "a" * 64,
    "llama-server.exe": "b" * 64,
}
GPUS = [{"name": "NVIDIA GeForce RTX 4060 Laptop GPU", "driver": "621.47"}]
PROMPT = build_prompt(
    "oracle",
    "Is a cargo tank a bulk packaging?",
    [
        Given(
            "171.8:1",
            "§ 171.8 Definitions.\nBulk packaging means a packaging, other than a"
            " vessel or a barge.",
        )
    ],
)


class Server:
    """llama-server's stand-in: each path answers with its route, a reply or a function
    of the request's body, and every request is kept."""

    def __init__(self, routes: Mapping[str, Any]) -> None:
        self.routes = dict(routes)
        self.asked: list[tuple[str, Any]] = []

    def __call__(self, path: str, body: Mapping[str, Any] | None) -> tuple[int, Any]:
        self.asked.append((path, body))
        route = self.routes[path]
        return route(body) if callable(route) else (200, route)

    def bodies(self, path: str) -> list[Any]:
        return [body for asked, body in self.asked if asked == path]


class Process:
    """A started server's stand-in: it runs until it is stopped, or ends with a code."""

    def __init__(self, code: int | None = None) -> None:
        self.code = code
        self.stopped = False

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.stopped = True

    def kill(self) -> None:
        self.stopped = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


def ready(model: Path = MODEL) -> dict[str, Any]:
    """The routes of a server that has loaded the model."""
    return {"/health": {"status": "ok"}, "/props": {**PROPS, "model_path": str(model)}}


def closed(host: str, port: int) -> bool:
    return False


def started(
    tmp_path: Path, server: Server, config: Llama = LLAMA, *, binary: Path = BINARY
) -> LlamaServer:
    return LlamaServer(
        binary,
        MODEL,
        config,
        log=tmp_path / "server.log",
        http=server,
        spawn=lambda command, log: Process(),
        port_open=closed,
    )


def ask(
    tmp_path: Path,
    reply: Mapping[str, Any],
    config: Llama = LLAMA,
    more: Mapping[str, Any] | None = None,
) -> tuple[Reply, Server]:
    """The generator's reply to PROMPT when the server sends this reply, and the
    server."""
    server = Server({**ready(), "/v1/chat/completions": reply, **(more or {})})
    with started(tmp_path, server, config) as running:
        return LlamaGenerator(running, config, BUILD).answer(PROMPT), server


def strings(value: object) -> Iterator[str]:
    """Every string in a record, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, inner in value.items():
            yield from strings(key)
            yield from strings(inner)
    elif isinstance(value, list | tuple):
        for inner in value:
            yield from strings(inner)


def test_the_server_command_is_stated_in_full() -> None:
    assert (HOST, PORT) == ("127.0.0.1", 18080)
    command = server_command(BINARY, MODEL, LLAMA)
    assert command[:3] == [str(BINARY), "-m", str(MODEL)]
    assert command[3:] == [
        *("--host", "127.0.0.1", "--port", "18080", "--no-webui", "--fit", "off"),
        *("-c", "32768", "-ngl", "99", "-np", "1", "--no-cache-prompt"),
        *("--temp", "0", "--seed", "0", "--reasoning-format", "deepseek"),
        *("--reasoning-budget", "0"),
    ]
    moe = replace(LLAMA, cpu_moe=True, reasoning_budget=2048)
    assert server_command(BINARY, MODEL, moe)[-3:] == [
        "--reasoning-budget",
        "2048",
        "--cpu-moe",
    ]


def test_a_server_already_on_the_port_is_refused(tmp_path: Path) -> None:
    def spawn(command: list[str], log: BinaryIO) -> Process:
        pytest.fail("a second server was started")

    taken = LlamaServer(
        BINARY,
        MODEL,
        LLAMA,
        log=tmp_path / "server.log",
        http=Server(ready()),
        spawn=spawn,
        port_open=lambda host, port: (host, port) == (HOST, PORT),
    )
    with pytest.raises(PortInUse, match="18080"), taken:
        pytest.fail("the run went on beside another server")


def test_props_naming_another_model_is_refused(tmp_path: Path) -> None:
    process = Process()
    other = {**ready(), "/props": {**PROPS, "model_path": "D:/models/other.gguf"}}
    server = LlamaServer(
        BINARY,
        MODEL,
        LLAMA,
        log=tmp_path / "server.log",
        http=Server(other),
        spawn=lambda command, log: process,
        port_open=closed,
    )
    with pytest.raises(WrongModel, match="other.gguf"), server:
        pytest.fail("the run went on with another model")
    assert process.stopped


def test_props_naming_the_same_file_in_another_folder_is_refused(
    tmp_path: Path,
) -> None:
    # A GGUF file's name repeats across revisions and publishers, so /props must name
    # the verified file's whole path, not only its name.
    elsewhere = MODEL.parent.parent / ("1" * 40) / MODEL.name
    with pytest.raises(WrongModel), started(tmp_path, Server(ready(elsewhere))):
        pytest.fail("the run went on with another copy of the model")


def test_a_server_that_stops_while_loading_is_refused(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "server.log"
    server = LlamaServer(
        BINARY,
        MODEL,
        LLAMA,
        log=log,
        http=Server({"/health": lambda body: (503, {"error": {"code": 503}})}),
        spawn=lambda command, log: Process(code=1),
        port_open=closed,
    )
    with pytest.raises(ServerFailed, match="exit code 1"), server:
        pytest.fail("the run went on without a server")
    assert log.exists()


def test_recorded_paths_never_hold_the_home_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llama, "gpus", lambda: GPUS)
    binary = tmp_path / "bin" / "llama-server.exe"
    # The server names its model by the -m argument, which any field of /props may
    # repeat, inside a longer text too.
    echoed = {"model_alias": str(MODEL), "note": f"loaded {MODEL.as_posix()} at start"}
    routes = {**ready(), "/props": {**ready()["/props"], **echoed}}
    with started(tmp_path, Server(routes), binary=binary) as running:
        identity = LlamaGenerator(running, LLAMA, BUILD).identity()
    home = (str(Path.home()), Path.home().as_posix())
    assert [text for text in strings(identity) if any(h in text for h in home)] == []
    assert identity["command"][:3] == ["llama-server.exe", "-m", LLAMA.file]
    props = identity["props"]
    assert (props["model_path"], props["model_alias"]) == (LLAMA.file, LLAMA.file)
    assert props["note"] == f"loaded {LLAMA.file} at start"
    assert (identity["llama_cpp"], identity["gpus"]) == (BUILD, GPUS)
    assert identity["model"] == {
        "repo": LLAMA.repo,
        "revision": LLAMA.revision,
        "file": LLAMA.file,
        "sha256": LLAMA.sha256,
    }


def test_the_gpu_is_named_by_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[str]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        asked.append(command)
        named = "NVIDIA GeForce RTX 4060 Laptop GPU, 621.47\n"
        return subprocess.CompletedProcess(command, 0, named, "")

    monkeypatch.setattr(subprocess, "run", run)
    assert gpus() == GPUS
    assert asked == [
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    ]


def test_a_request_states_greedy_decoding_the_schema_and_reasoning_off(
    tmp_path: Path,
) -> None:
    _, server = ask(tmp_path, REPLY)
    assert server.bodies("/v1/chat/completions") == [
        {
            "messages": [
                {"role": "system", "content": PROMPT.system},
                {"role": "user", "content": PROMPT.user},
            ],
            "temperature": 0,
            "seed": 0,
            "response_format": {"type": "json_schema", "schema": SCHEMA},
            "chat_template_kwargs": {"enable_thinking": False},
            "logprobs": True,
            "top_logprobs": 5,
            "max_tokens": 1024,
        }
    ]
    budget = chat_request(PROMPT, replace(LLAMA, reasoning_budget=2048))
    assert budget["chat_template_kwargs"] == {"enable_thinking": True}
    assert budget["max_tokens"] == 1024 + 2048


def test_a_recorded_reply_replays(tmp_path: Path) -> None:
    reply, _ = ask(tmp_path, REPLY)
    [choice] = REPLY["choices"]
    raw = choice["message"]["content"]
    assert (reply.raw, reply.stop, reply.refusal) == (raw, "stop", None)
    usage = REPLY["usage"]
    assert (reply.input_tokens, reply.output_tokens) == (
        usage["prompt_tokens"],
        usage["completion_tokens"],
    )
    assert reply.seconds is not None and reply.seconds >= 0
    assert reply.extra == {
        "timings": REPLY["timings"],
        "verdict_logprobs": verdict_logprobs(raw, choice["logprobs"]["content"]),
        "reasoning": {"text": None, "tokens": 0},
    }


def test_verdict_logprobs_are_read_at_the_verdict_token() -> None:
    [choice] = REPLY["choices"]
    top = verdict_logprobs(choice["message"]["content"], choice["logprobs"]["content"])
    assert top is not None
    assert [entry["token"] for entry in top] == ["yes", "not", "no", "Yes", "y"]


def test_with_reasoning_the_verdict_is_read_past_the_thought() -> None:
    [choice] = REASONING["choices"]
    tokens = choice["logprobs"]["content"]
    # The server's tokens hold the thought's end before the reply.
    assert "</think>" in [entry["token"] for entry in tokens]
    top = verdict_logprobs(choice["message"]["content"], tokens)
    assert top is not None
    assert [entry["token"] for entry in top] == ["yes", "no", " yes", "y", "Yes"]


def token(piece: bytes, verdict: str = "") -> dict[str, Any]:
    """A token's log-probabilities as the server sends them: its text with any broken
    character replaced, its bytes as they are, and at a verdict its alternatives."""
    text = piece.decode("utf-8", errors="replace")
    top = [(verdict, -0.2), ("maybe", -1.8)] if verdict else [(text, -0.01)]
    return {
        "token": text,
        "bytes": list(piece),
        "logprob": top[0][1],
        "top_logprobs": [{"token": name, "logprob": value} for name, value in top],
    }


def test_the_verdict_token_is_found_by_its_bytes() -> None:
    # A curly quote split across tokens is cut from one token's text and garbled in the
    # next, which moves every later character offset; the bytes stay put.
    raw = '{"quotes": [], "explanation": "It says \u201cbulk\u201d.", "verdict": "no"}'
    data = raw.encode("utf-8")
    split = data.index("\u201c".encode()) + 1
    pieces = [data[:split], *re.findall(rb"\w+|\W", data[split:])]
    content = [token(piece, "no" if piece == b"no" else "") for piece in pieces]
    found = verdict_logprobs(raw, content)
    assert found is not None and found[0]["token"] == "no"
    # With reasoning on, the tokens it took come first, a verdict among them.
    thought = [token(b'I answer "verdict": "'), token(b"yes", "yes"), token(b'".')]
    found = verdict_logprobs(raw, [*thought, *content])
    assert found is not None and found[0]["token"] == "no"


def test_a_verdict_drafted_in_the_thought_is_read_at_the_reply() -> None:
    # A reasoning model may write its reply out word for word in its thought first; the
    # log-probabilities come from the reply, the last copy, not from the draft.
    raw = '{"quotes": [], "explanation": "It is.", "verdict": "yes"}'
    pieces = re.findall(rb"\w+|\W", raw.encode("utf-8"))
    draft = [token(b"I will write "), *map(token, pieces), token(b"</think>")]
    reply = [token(piece, "yes" if piece == b"yes" else "") for piece in pieces]
    assert verdict_logprobs(raw, [*draft, *reply]) == [
        {"token": "yes", "logprob": -0.2},
        {"token": "maybe", "logprob": -1.8},
    ]


def test_missing_logprobs_are_recorded_as_none(tmp_path: Path) -> None:
    bare = copy.deepcopy(REPLY)
    del bare["choices"][0]["logprobs"]
    reply, _ = ask(tmp_path, bare)
    assert reply.extra["verdict_logprobs"] is None
    [choice] = REPLY["choices"]
    assert verdict_logprobs(choice["message"]["content"], []) is None
    # Log-probabilities that came back with no verdict to read them at.
    assert verdict_logprobs("", choice["logprobs"]["content"]) == []


def test_reasoning_while_it_is_off_stops_the_run(tmp_path: Path) -> None:
    with pytest.raises(UnexpectedReasoning, match="enable_thinking"):
        ask(tmp_path, REASONING)


def test_reasoning_is_recorded_with_its_tokens(tmp_path: Path) -> None:
    said = REASONING["choices"][0]["message"]["reasoning_content"]
    # A stand-in tokenizer that takes each word for a token.
    words = {"/tokenize": lambda body: (200, {"tokens": body["content"].split()})}
    budget = replace(LLAMA, reasoning_budget=2048)
    reply, server = ask(tmp_path, REASONING, budget, words)
    assert reply.extra["reasoning"] == {"text": said, "tokens": len(said.split())}
    assert server.bodies("/tokenize") == [
        {"content": said, "add_special": False, "parse_special": False}
    ]


def local_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokens: Mapping[str, int]
) -> tuple[Server, list[Process]]:
    """The run command's local generator over a stand-in server, the build and the model
    file taken as verified. A closed-book prompt reads as its question's tokens."""

    def templated(body: Mapping[str, Any]) -> tuple[int, Any]:
        return 200, {"prompt": body["messages"][1]["content"]}

    def tokenized(body: Mapping[str, Any]) -> tuple[int, Any]:
        question = body["content"].removeprefix("Question: ")
        return 200, {"tokens": [0] * tokens.get(question, 10)}

    server = Server(
        {
            **ready(),
            "/apply-template": templated,
            "/tokenize": tokenized,
            "/v1/chat/completions": REPLY,
        }
    )
    spawned: list[Process] = []

    def spawn(command: list[str], log: BinaryIO) -> Process:
        spawned.append(Process())
        return spawned[-1]

    monkeypatch.setattr(generate, "verified_binary", lambda pin, root: (BINARY, BUILD))
    monkeypatch.setattr(generate, "verified_file", lambda *pinned: MODEL)
    monkeypatch.setattr(generate, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(llama, "_http", server)
    monkeypatch.setattr(llama, "_spawn", spawn)
    monkeypatch.setattr(llama, "_port_open", closed)
    monkeypatch.setattr(llama, "gpus", lambda: GPUS)
    return server, spawned


def test_a_prompt_that_does_not_fit_stops_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The config's context holds 32,768 tokens and its answer may take 1,024, which
    # leaves 31,744 for the prompt.
    server, spawned = local_run(tmp_path, monkeypatch, {"one": 31744, "two": 31745})
    gold = write_gold(tmp_path, ITEMS)
    config = write_config(tmp_path, "closed-book-local", "closed_book")
    runs = tmp_path / "runs"
    argv = ["--split", "dev", "--config", str(config), "--gold", str(gold)]
    assert generate.main([*argv, "--runs", str(runs)]) == 1
    out = capsys.readouterr().out
    assert "99-0001-Q2" in out and "99-0001-Q1" not in out
    assert server.bodies("/v1/chat/completions") == []
    assert not runs.exists()
    assert [process.stopped for process in spawned] == [True]
    # A reasoning budget takes its room besides the answer's.
    budget = replace(LLAMA, reasoning_budget=2048)
    assert too_long({"fits": 29696, "cut": 29697}, budget) == ["cut"]


def test_a_local_run_records_its_server_and_the_replies_with_logprobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, spawned = local_run(tmp_path, monkeypatch, {})
    gold = write_gold(tmp_path, ITEMS)
    config = write_config(tmp_path, "closed-book-local", "closed_book")
    runs = tmp_path / "runs"
    argv = ["--split", "dev", "--config", str(config), "--gold", str(gold)]
    assert generate.main([*argv, "--runs", str(runs)]) == 0
    [folder] = runs.iterdir()
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert run["replies_with_logprobs"] == len(ITEMS)
    assert run["identity"]["command"][:3] == [BINARY.as_posix(), "-m", LLAMA.file]
    assert len(server.bodies("/v1/chat/completions")) == len(ITEMS)
    assert [process.stopped for process in spawned] == [True]


def test_a_missing_model_file_points_to_the_fit_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def missing(*pinned: str) -> Path:
        raise WeightsMissing("the model file is not downloaded")

    monkeypatch.setattr(generate, "verified_binary", lambda pin, root: (BINARY, BUILD))
    monkeypatch.setattr(generate, "verified_file", missing)
    gold = write_gold(tmp_path, ITEMS)
    config = write_config(tmp_path, "closed-book-local", "closed_book")
    argv = ["--split", "dev", "--config", str(config), "--gold", str(gold)]
    assert generate.main([*argv, "--runs", str(tmp_path / "runs")]) == 1
    out = capsys.readouterr().out
    assert "python -m regulator_graded_rag.llama fit --config" in out
    assert "--download" in out and "embed" not in out


def test_the_context_holds_the_longest_prompt_and_the_answer_in_whole_blocks() -> None:
    # 29,696 and 1,024 fill 30 blocks of 1,024 exactly; one token more takes a 31st.
    assert fitted_context(29696, LLAMA) == 30720
    assert fitted_context(29697, LLAMA) == 31744
    assert fitted_context(29696, replace(LLAMA, reasoning_budget=2048)) == 32768


def test_the_largest_gpu_layer_count_is_found_by_halving() -> None:
    tried: list[int] = []

    def up_to(most: int) -> Callable[[int], bool]:
        def fits(layers: int) -> bool:
            tried.append(layers)
            return layers <= most

        return fits

    assert largest_layers(up_to(37)) == 37
    assert tried[0] == 99 and len(tried) <= 8
    tried.clear()
    assert largest_layers(up_to(99)) == 99
    assert tried == [99]
    assert largest_layers(up_to(0)) == 0
    with pytest.raises(ServerFailed, match="CPU"):
        largest_layers(up_to(-1))


def test_fit_prints_the_settings_to_pin_and_never_what_it_generates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Three dev prompts, the longest of 29,000 tokens, and a card that holds the model
    # with up to 37 layers: a server with more stops while it loads.
    tokens = {"one": 10, "two": 29000, "three": 20}
    prompts = [
        (f"99-0001-Q{n}", build_prompt("closed_book", question, []))
        for n, question in enumerate(tokens, start=1)
    ]

    def tokenized(body: Mapping[str, Any]) -> tuple[int, Any]:
        question = body["content"].removeprefix("Question: ")
        return 200, {"tokens": [0] * tokens[question]}

    def templated(body: Mapping[str, Any]) -> tuple[int, Any]:
        return 200, {"prompt": body["messages"][1]["content"]}

    server = Server(
        {
            **ready(),
            "/apply-template": templated,
            "/tokenize": tokenized,
            "/v1/chat/completions": REPLY,
        }
    )
    commands: list[list[str]] = []
    spawned: list[Process] = []

    def spawn(command: list[str], log: BinaryIO) -> Process:
        commands.append(command)
        layers = int(command[command.index("-ngl") + 1])
        spawned.append(Process(code=1 if layers > 37 else None))
        return spawned[-1]

    asked: list[bool] = []

    def model(*pinned: str, offline: bool) -> Path:
        asked.append(offline)
        return MODEL

    monkeypatch.setattr(llama, "verified_binary", lambda pin, root: (BINARY, BUILD))
    monkeypatch.setattr(llama, "verified_file", model)
    monkeypatch.setattr(llama, "_dev_prompts", lambda config: prompts)
    monkeypatch.setattr(llama, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(llama, "_http", server)
    monkeypatch.setattr(llama, "_spawn", spawn)
    monkeypatch.setattr(llama, "_port_open", closed)
    config = write_config(tmp_path, "fit-local", "closed_book")
    assert llama.main(["fit", "--config", str(config)]) == 0
    out = capsys.readouterr().out
    assert asked == [True]
    # 29,000 tokens and 1,024 for the answer take 30 blocks of 1,024.
    assert "99-0001-Q2" in out and "29,000" in out
    assert "context = 30720" in out and "gpu_layers = 37" in out
    timings = REPLY["timings"]
    assert f"{timings['prompt_per_second']:,.1f}" in out
    assert f"{timings['predicted_per_second']:,.1f}" in out
    answer = json.loads(REPLY["choices"][0]["message"]["content"])
    said = [
        answer["explanation"],
        *(s for quote in answer["quotes"] for s in quote.values()),
    ]
    assert [text for text in said if text in out] == []
    # The tokens are counted on the CPU; every later server holds the fitted context.
    counting, *probes = commands
    assert counting[counting.index("-ngl") + 1] == "0"
    assert {probe[probe.index("-c") + 1] for probe in probes} == {"30720"}
    assert probes[0][probes[0].index("-ngl") + 1] == "99"
    assert probes[-1][probes[-1].index("-ngl") + 1] == "37"
    # Each probe prefills the longest prompt for one token; the last server answers it.
    bodies = server.bodies("/v1/chat/completions")
    assert {body["messages"][1]["content"] for body in bodies} == {"Question: two"}
    assert [body["max_tokens"] for body in bodies][-2:] == [1, 1024]
    assert {body["max_tokens"] for body in bodies[:-1]} == {1}
    assert all(process.stopped for process in spawned if process.code is None)


def test_fit_downloads_the_model_file_only_when_asked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asked: list[bool] = []

    def missing(*pinned: str, offline: bool) -> Path:
        asked.append(offline)
        raise WeightsMissing("the model file is not downloaded")

    monkeypatch.setattr(llama, "verified_binary", lambda pin, root: (BINARY, BUILD))
    monkeypatch.setattr(llama, "verified_file", missing)
    config = write_config(tmp_path, "fit-local", "closed_book")
    assert llama.main(["fit", "--config", str(config)]) == 1
    assert llama.main(["fit", "--config", str(config), "--download"]) == 1
    assert asked == [True, False]
    assert "not downloaded" in capsys.readouterr().out
