# Author: Nicola Antonello
"""The pinned llama.cpp build that serves the local generators (ADR-0026).

Usage: python -m regulator_graded_rag.llama install [--download], from the repository
root. eval/llama-cpp.toml pins the release by tag and commit, and each of its two zips,
the server and its CUDA runtime, by size and SHA-256. A zip is downloaded only when asked
for, to a .part file, and kept only when both match: a zip that differs is deleted and
refused. Every member of both zips is checked to land inside .cache/llama/<tag>/bin/,
which git ignores, before either is extracted there, and installed.json records each
extracted file's SHA-256. A run then uses llama-server.exe only while that folder holds
exactly those files with those digests: a changed, missing or added file is refused,
since Windows loads a DLL from the program's own folder first.
Exit code 0 when the build is installed, 1 when it is refused.

A local run starts llama-server itself, on 127.0.0.1:18080 (see LlamaServer). It is
refused when anything already listens there, and once the server is ready its /props
must name the verified model file, so no other server or model answers the run. Each
prompt is asked once, decoded greedily under the answer schema, with the five likeliest
tokens at every step; the run records the command line and /props with every path
relative to the repository or by name only (see LlamaGenerator).

python -m regulator_graded_rag.llama fit --config PATH [--download], with the models
dependency group and DATABASE_URL set, prints what to pin in a llama config on this
machine. A server on the CPU counts the tokens of every dev prompt in the config's mode,
and the context is the longest prompt plus the output limit and any reasoning budget,
in whole blocks of 1,024 tokens. The GPU layer count is the largest with which the
server starts and prefills the longest prompt, found by halving from every layer down;
one answer to that prompt then gives the tokens per second. What the model generates is
never printed. --download downloads the model file when it is missing.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from typing import Any, BinaryIO, Protocol, Self

from regulator_graded_rag import records
from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.fetch import TIMEOUT_SECONDS, USER_AGENT
from regulator_graded_rag.generation import Reply
from regulator_graded_rag.generation_configs import (
    GenerationConfig,
    Llama,
    load_generation_config,
)
from regulator_graded_rag.models import verified_file
from regulator_graded_rag.prompts import SCHEMA, Prompt
from regulator_graded_rag.records import write_json

PIN = Path("eval/llama-cpp.toml")
INSTALL = Path(".cache/llama")
LOGS = INSTALL / "logs"
RELEASES = "https://github.com/ggml-org/llama.cpp/releases/download"
SERVER = "llama-server.exe"
HOST = "127.0.0.1"
PORT = 18080
# Every command runs from the repository root, which a record's paths are relative to.
REPO = Path(".")
READY_SECONDS = 15 * 60
POLL_SECONDS = 0.5
STOP_SECONDS = 30
# A GET is answered at once; a POST waits for a whole answer, since nothing streams.
CHECK_SECONDS = 10
ANSWER_SECONDS = 60 * 60
# fit: a context grows in whole blocks; 99 GPU layers means every layer, since the server
# caps the count at the model's own; a server that only counts tokens needs little.
CONTEXT_BLOCK = 1024
ALL_LAYERS = 99
COUNTING_CONTEXT = 4096
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TAG = re.compile(r"b[0-9]+")
# A plain file name: no folder, and no leading dot.
_ZIP = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.zip")
_AGAIN = "run python -m regulator_graded_rag.llama install --download"
# Where the verdict's text begins in a reply. The schema puts the verdict last, and a
# quote mark inside a JSON string is escaped, so only the key itself matches.
_VERDICT = re.compile(rb'"verdict"\s*:\s*"')


class BuildMissing(RuntimeError):
    """A build that is not downloaded or not installed, where no download was asked
    for."""


class BuildMismatch(RuntimeError):
    """A build that is not the one the pin names: a zip of another size or digest, a
    member that would land outside its folder, or an installed file that changed."""


class PortInUse(RuntimeError):
    """Something already listens on the server's port, so another server could answer
    the run."""


class WrongModel(RuntimeError):
    """A server whose /props name another model file than the verified one."""


class ServerFailed(RuntimeError):
    """A server that stopped, was not ready in time, or did not answer a request."""


class UnexpectedReasoning(RuntimeError):
    """A reply that reasoned although its request turned reasoning off."""


class Process(Protocol):
    """The started server, as subprocess.Popen gives it."""

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


# How a server is asked, started and looked for, so tests can stand in for each.
Http = Callable[[str, Mapping[str, Any] | None], tuple[int, Any]]
Spawn = Callable[[list[str], BinaryIO], Process]
PortOpen = Callable[[str, int], bool]


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Pin:
    tag: str
    commit: str
    assets: tuple[Asset, ...]


def load_pin(path: Path) -> Pin:
    """The pinned release. Refused with ConfigError unless it states a release tag, a
    full commit, and each zip as a plain file name with its size and SHA-256."""
    where = path.as_posix()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"{where}: {err}") from err
    if set(data) != {"tag", "commit", "assets"}:
        raise ConfigError(f"{where} states exactly assets, commit and tag")
    tag, commit, assets = data["tag"], data["commit"], data["assets"]
    if not isinstance(tag, str) or not _TAG.fullmatch(tag):
        raise ConfigError(f"{where}: tag is not a llama.cpp release tag such as b13171")
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise ConfigError(f"{where}: commit is not a full commit hash in lowercase hex")
    if not isinstance(assets, list) or not assets:
        raise ConfigError(f"{where} needs one or more [[assets]]")
    return Pin(
        tag=tag,
        commit=commit,
        assets=tuple(
            _asset(table, f"{where} asset {i}") for i, table in enumerate(assets, 1)
        ),
    )


def _asset(table: object, where: str) -> Asset:
    if not isinstance(table, dict) or set(table) != {"name", "size", "sha256"}:
        raise ConfigError(f"{where} states exactly name, sha256 and size")
    name, size, sha256 = table["name"], table["size"], table["sha256"]
    if not isinstance(name, str) or not _ZIP.fullmatch(name):
        raise ConfigError(f"{where}: name is not a zip's plain file name")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ConfigError(f"{where}: size is not a number of bytes")
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        raise ConfigError(f"{where}: sha256 is not a SHA-256 in lowercase hex")
    return Asset(name=name, size=size, sha256=sha256)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, asset: Asset) -> None:
    """Deletes and refuses a zip whose size or SHA-256 is not its pin's."""
    size = path.stat().st_size
    if size != asset.size:
        found = f"{size:,} bytes, not the pinned {asset.size:,}"
    elif (digest := _sha256(path)) != asset.sha256:
        found = f"SHA-256 {digest}, not the pinned {asset.sha256}"
    else:
        return
    path.unlink()
    raise BuildMismatch(f"{asset.name} has {found}, so it was deleted")


def _zip(
    pin: Pin,
    asset: Asset,
    folder: Path,
    *,
    download: bool,
    fetch: Callable[[str, Path], None],
) -> Path:
    """The pinned zip: kept from an earlier install, or downloaded when asked for."""
    path = folder / asset.name
    if path.exists():
        _check(path, asset)
        return path
    if not download:
        raise BuildMissing(f"{asset.name} is not downloaded: {_AGAIN}")
    part = path.with_name(path.name + ".part")
    try:
        fetch(f"{RELEASES}/{pin.tag}/{asset.name}", part)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    _check(part, asset)
    os.replace(part, path)
    return path


def _outside(name: str) -> bool:
    """Whether a member would land outside the folder it is extracted to, reading its
    name as Windows does, where a backslash separates folders too."""
    path = PureWindowsPath(name)
    return bool(path.drive or path.root) or ".." in path.parts


def install(
    pin: Pin, root: Path, *, download: bool, fetch: Callable[[str, Path], None]
) -> Path:
    """Installs the pinned build under root/<tag>/ and returns its llama-server.exe."""
    folder = root / pin.tag
    folder.mkdir(parents=True, exist_ok=True)
    zips = [
        _zip(pin, asset, folder, download=download, fetch=fetch) for asset in pin.assets
    ]
    for path in zips:
        with zipfile.ZipFile(path) as archive:
            outside = [name for name in archive.namelist() if _outside(name)]
        if outside:
            raise BuildMismatch(
                f"{path.name} holds members outside its folder: {', '.join(outside)}"
            )
    staging, target = folder / "bin.part", folder / "bin"
    if staging.exists():
        shutil.rmtree(staging)
    for path in zips:
        with zipfile.ZipFile(path) as archive:
            archive.extractall(staging)
    files = {
        file.relative_to(staging).as_posix(): _sha256(file)
        for file in sorted(staging.rglob("*"))
        if file.is_file()
    }
    # The old record goes first, so it never vouches for a folder half replaced.
    record = folder / "installed.json"
    record.unlink(missing_ok=True)
    if target.exists():
        shutil.rmtree(target)
    os.replace(staging, target)
    write_json(
        record,
        {
            "commit": pin.commit,
            "files": files,
            "tag": pin.tag,
            "zips": {asset.name: asset.sha256 for asset in pin.assets},
        },
    )
    return verified_binary(pin, root)[0]


def verified_binary(pin: Pin, root: Path) -> tuple[Path, dict[str, str]]:
    """The installed llama-server.exe, once the folder holds exactly the files its
    install recorded, each with its digest, and the record names the pinned build. The
    dict is what a run records: the tag, the commit, and the zips' and the server's
    SHA-256."""
    folder = root / pin.tag
    record = folder / "installed.json"
    if not record.exists():
        raise BuildMissing(f"llama.cpp {pin.tag} is not installed: {_AGAIN}")
    installed = json.loads(record.read_text(encoding="utf-8"))
    zips = {asset.name: asset.sha256 for asset in pin.assets}
    if (installed["tag"], installed["commit"], installed["zips"]) != (
        pin.tag,
        pin.commit,
        zips,
    ):
        raise BuildMismatch(
            f"llama.cpp {pin.tag} was installed from another build than"
            f" {PIN.as_posix()} pins: {_AGAIN}"
        )
    target = folder / "bin"
    expected: dict[str, str] = installed["files"]
    found = {
        file.relative_to(target).as_posix()
        for file in target.rglob("*")
        if file.is_file()
    }
    for name in sorted(set(expected) | found):
        if name not in found:
            raise BuildMismatch(f"{name} is missing from llama.cpp {pin.tag}: {_AGAIN}")
        if name not in expected:
            raise BuildMismatch(
                f"{name} is not one of llama.cpp {pin.tag}'s files: delete it, or {_AGAIN}"
            )
        if _sha256(target / name) != expected[name]:
            raise BuildMismatch(f"{name} changed since it was installed: {_AGAIN}")
    servers = [name for name in expected if name.rsplit("/", 1)[-1] == SERVER]
    if len(servers) != 1:
        raise BuildMismatch(f"llama.cpp {pin.tag} holds {len(servers)} {SERVER}, not 1")
    return target / servers[0], {
        "commit": pin.commit,
        "tag": pin.tag,
        **zips,
        SERVER: expected[servers[0]],
    }


def download_file(url: str, dest: Path) -> None:
    """Streams the file at the URL to dest, printing how much has come every tenth,
    since each zip is several hundred megabytes."""
    name = url.rsplit("/", 1)[-1]
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with (
        urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response,
        dest.open("wb") as file,
    ):
        total = int(response.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while block := response.read(1 << 20):
            file.write(block)
            done += len(block)
            tenth = done * 10 // total if total else 0
            if tenth != shown:
                shown = tenth
                print(
                    f"[{time.strftime('%H:%M:%S')}] {name}: {done / 1e6:,.1f}"
                    f" of {total / 1e6:,.1f} MB",
                    flush=True,
                )


def server_command(binary: Path, model: Path, llama: Llama) -> list[str]:
    """llama-server's command line for the config (ADR-0026): on 127.0.0.1 only, with
    the web UI off; the config's context and GPU layers, which --fit off keeps as they
    are; one slot and no prompt cache, so no answer depends on the question before it;
    greedy decoding with the config's seed; reasoning kept apart from the answer, within
    its budget; and a mixture of experts' weights on the CPU when the config says so."""
    command = [str(binary), "-m", str(model), "--host", HOST, "--port", str(PORT)]
    command += ["--no-webui", "--fit", "off"]
    command += ["-c", str(llama.context), "-ngl", str(llama.gpu_layers)]
    command += ["-np", "1", "--no-cache-prompt"]
    command += ["--temp", "0", "--seed", str(llama.seed)]
    command += ["--reasoning-format", "deepseek"]
    command += ["--reasoning-budget", str(llama.reasoning_budget)]
    if llama.cpu_moe:
        command.append("--cpu-moe")
    return command


def chat_request(prompt: Prompt, llama: Llama) -> dict[str, Any]:
    """The request for one prompt (ADR-0026): greedy decoding with the config's seed,
    the answer schema as the server's grammar, reasoning on only with a budget, which
    takes its room besides the answer's, and the five likeliest tokens at every step."""
    return {
        "messages": [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
        ],
        "temperature": 0,
        "seed": llama.seed,
        "response_format": {"type": "json_schema", "schema": SCHEMA},
        "chat_template_kwargs": {"enable_thinking": llama.reasoning_budget > 0},
        "logprobs": True,
        "top_logprobs": 5,
        "max_tokens": llama.max_tokens + llama.reasoning_budget,
    }


# A local request never goes through a proxy, so no prompt leaves the machine.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http(path: str, body: Mapping[str, Any] | None) -> tuple[int, Any]:
    """The local server's status and JSON for a GET of the path, or for a POST of the
    body; an error's body comes back as text."""
    request = urllib.request.Request(
        f"http://{HOST}:{PORT}{path}",
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    timeout = CHECK_SECONDS if body is None else ANSWER_SECONDS
    try:
        with _DIRECT.open(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")


def _spawn(command: list[str], log: BinaryIO) -> Process:
    return subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
    )


def _port_open(host: str, port: int) -> bool:
    """Whether anything accepts a connection on the port."""
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def gpus() -> list[dict[str, str]]:
    """Each GPU's name and driver, as nvidia-smi names them."""
    named = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    found = []
    for line in named.splitlines():
        if line.strip():
            name, driver = line.rsplit(",", 1)
            found.append({"name": name.strip(), "driver": driver.strip()})
    return found


def verdict_logprobs(
    raw: str, content: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]] | None:
    """The five likeliest tokens, with their log-probabilities, at the token that holds
    the first character of the reply's verdict, where yes, no and not_covered part:
    None when the server sent none, and empty when the reply holds no verdict. Tokens
    line up with the reply by their bytes: the server cuts a token's text to whole UTF-8
    characters, so a character split across two tokens would move every later offset,
    and a reasoning model's own tokens come before the reply's."""
    if not content:
        return None
    pieces = [bytes(token["bytes"]) for token in content]
    reply = raw.encode("utf-8")
    start = b"".join(pieces).rfind(reply)
    found = list(_VERDICT.finditer(reply))
    if start < 0 or not found:
        return []
    offset, end = start + found[-1].end(), 0
    for token, piece in zip(content, pieces, strict=True):
        end += len(piece)
        if end > offset:
            return [dict(entry) for entry in token["top_logprobs"]]
    return []


def too_long(counts: Mapping[str, int], llama: Llama) -> list[str]:
    """The items whose prompt would leave no room in the context for the output limit
    and any reasoning budget: the server would cut them, so a run stops first."""
    room = llama.context - llama.max_tokens - llama.reasoning_budget
    return [item for item, tokens in counts.items() if tokens > room]


class LlamaServer:
    """llama-server, started for a run and stopped after it (ADR-0026). It is refused
    when anything already listens on its port, so no other server answers the run, and
    once /health says it is ready, its /props must name the verified model file. Its
    output goes to the log; http, spawn and port_open stand in for the network, the
    process and the port check in tests."""

    def __init__(
        self,
        binary: Path,
        model: Path,
        llama: Llama,
        *,
        log: Path,
        http: Http | None = None,
        spawn: Spawn | None = None,
        port_open: PortOpen | None = None,
    ) -> None:
        self.binary = binary
        self.model = model
        self.llama = llama
        self.log = log
        self.command = server_command(binary, model, llama)
        self.props: dict[str, Any] = {}
        self._http = http or _http
        self._spawn = spawn or _spawn
        self._port_open = port_open or _port_open
        self._process: Process | None = None

    def __enter__(self) -> Self:
        if self._port_open(HOST, PORT):
            raise PortInUse(
                f"something already listens on {HOST}:{PORT}: stop it first, so that"
                " no other server answers this run"
            )
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as log:
            self._process = process = self._spawn(self.command, log)
        try:
            self._wait(process)
            self.props = self.call("/props")
            served = Path(str(self.props.get("model_path", "")))
            if served != self.model:
                raise WrongModel(
                    f"the server on {HOST}:{PORT} serves {served.name or 'no model'},"
                    f" not the verified {self.model.name}"
                )
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop()

    def call(self, path: str, body: Mapping[str, Any] | None = None) -> Any:
        """The server's JSON for a GET of the path, or for a POST of the body; refused
        unless the server answers 200."""
        try:
            status, answer = self._http(path, body)
        except OSError as err:
            raise ServerFailed(f"llama-server did not answer {path}: {err}") from err
        if status != 200:
            raise ServerFailed(f"llama-server answered {path} with {status}: {answer}")
        return answer

    def _wait(self, process: Process) -> None:
        """Until /health says the model is loaded, for up to 15 minutes; refused when
        the server stops first."""
        deadline = time.monotonic() + READY_SECONDS
        while True:
            code = process.poll()
            if code is not None:
                raise ServerFailed(
                    f"llama-server stopped with exit code {code} before it was ready:"
                    f" see {self.log.as_posix()}"
                )
            try:
                status, _ = self._http("/health", None)
            except OSError:
                status = 0  # not listening yet
            if status == 200:
                return
            if time.monotonic() > deadline:
                raise ServerFailed(
                    f"llama-server was not ready after {READY_SECONDS // 60} minutes:"
                    f" see {self.log.as_posix()}"
                )
            time.sleep(POLL_SECONDS)

    def recorded(self, value: Any) -> Any:
        """The value with the binary's and the model's paths, wherever its strings hold
        them, spelled as a run records them: relative to the repository, or by name
        only, so the home folder never reaches a record. The server repeats the -m
        argument wherever it names its model: in /props and in every reply."""
        paths = {
            spelled: records.recorded(path, REPO)
            for path in (self.binary, self.model)
            for spelled in (str(path), path.as_posix())
        }
        return _replaced(value, paths)

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _replaced(value: Any, paths: Mapping[str, str]) -> Any:
    """The value with each local path in its strings, keys aside, spelled as recorded:
    the server repeats the -m argument wherever it names its model."""
    if isinstance(value, str):
        for local, recorded in paths.items():
            value = value.replace(local, recorded)
        return value
    if isinstance(value, Mapping):
        return {key: _replaced(inner, paths) for key, inner in value.items()}
    if isinstance(value, list):
        return [_replaced(inner, paths) for inner in value]
    return value


def prompt_tokens(server: LlamaServer, prompt: Prompt, llama: Llama) -> int:
    """The tokens the model reads for the prompt: the server applies its chat template
    to the request a question sends, then reads the text as it reads a request's,
    special tokens included."""
    text = server.call("/apply-template", chat_request(prompt, llama))["prompt"]
    asked = {"content": text, "add_special": True, "parse_special": True}
    return len(server.call("/tokenize", asked)["tokens"])


class LlamaGenerator:
    """The local generator: each prompt asked once of the running server."""

    def __init__(
        self, server: LlamaServer, llama: Llama, binary_record: dict[str, str]
    ) -> None:
        self.server = server
        self.llama = llama
        self._build = binary_record

    def identity(self) -> dict[str, Any]:
        """What a run records of the generator: the build, the model file, the command
        line, the server's /props and the GPUs. A path is kept relative to the
        repository, or by name only, so the home folder never reaches a record."""
        server = self.server
        return {
            "llama_cpp": self._build,
            "model": {
                "repo": self.llama.repo,
                "revision": self.llama.revision,
                "file": self.llama.file,
                "sha256": self.llama.sha256,
            },
            "command": server.recorded(server.command),
            "props": server.recorded(server.props),
            "gpus": gpus(),
        }

    def answer(self, prompt: Prompt) -> Reply:
        """The reply to one prompt: its text, why it stopped, its tokens and seconds,
        and the server's timings, the verdict's log-probabilities and the reasoning with
        its tokens. A reply that reasoned while its request turned reasoning off stops
        the run: the chat template may ignore enable_thinking, which would change every
        answer's time and tokens."""
        asked = chat_request(prompt, self.llama)
        start = time.monotonic()
        body = self.server.call("/v1/chat/completions", asked)
        seconds = time.monotonic() - start
        [choice] = body["choices"]
        raw = choice["message"].get("content")
        thought = choice["message"].get("reasoning_content") or ""
        if thought and not self.llama.reasoning_budget:
            raise UnexpectedReasoning(
                f"{self.llama.file} reasoned although the request turned reasoning off:"
                " its chat template may ignore enable_thinking, so the run stops for"
                " the owner to decide"
            )
        tokens = 0
        if thought:
            read = {"content": thought, "add_special": False, "parse_special": False}
            tokens = len(self.server.call("/tokenize", read)["tokens"])
        logprobs = (choice.get("logprobs") or {}).get("content") or []
        usage = body["usage"]
        return Reply(
            raw=raw,
            stop=choice["finish_reason"],
            refusal=None,
            input_tokens=int(usage["prompt_tokens"]),
            output_tokens=int(usage["completion_tokens"]),
            seconds=seconds,
            extra={
                "timings": body.get("timings"),
                "verdict_logprobs": verdict_logprobs(raw or "", logprobs),
                "reasoning": {"text": thought or None, "tokens": tokens},
            },
        )


def fitted_context(longest: int, llama: Llama) -> int:
    """The context to pin: the longest prompt's tokens plus the output limit and any
    reasoning budget, in whole blocks of 1,024 tokens."""
    needed = longest + llama.max_tokens + llama.reasoning_budget
    return -(-needed // CONTEXT_BLOCK) * CONTEXT_BLOCK


def largest_layers(fits: Callable[[int], bool]) -> int:
    """The largest GPU layer count from 0 to 99 that fits, by halving: every layer is
    tried first, since it usually fits, and fewer layers fit whenever more do."""
    if fits(ALL_LAYERS):
        return ALL_LAYERS
    fitting, failing = -1, ALL_LAYERS
    while failing - fitting > 1:
        middle = (fitting + failing) // 2
        if fits(middle):
            fitting = middle
        else:
            failing = middle
    if fitting < 0:
        raise ServerFailed(
            "llama-server cannot prefill the longest prompt even with every layer on"
            " the CPU: the context needs more memory than this machine has"
        )
    return fitting


def _dev_prompts(config: GenerationConfig) -> list[tuple[str, Prompt]]:
    """Every dev item's prompt in the config's mode, with its item's ID, built as the
    run command builds them: oracle and end-to-end prompts read their passages from the
    database and the config's source run."""
    # generate imports this module, so the run command's prompts are imported here,
    # with the gold set and the retrieval runs they need.
    from regulator_graded_rag.generate import _asks
    from regulator_graded_rag.generation import sample_items
    from regulator_graded_rag.gold import gold_version, load_items
    from regulator_graded_rag.manifest import DEFAULT_MANIFEST, load_manifest
    from regulator_graded_rag.runs import GOLD, RUNS

    gold = GOLD["dev"]
    items = load_items(gold)
    if config.sample is not None:
        items = sample_items(items, config.sample.size, config.sample.seed)
    corpus_version = str(load_manifest(DEFAULT_MANIFEST).version)
    asks = _asks(config, items, "dev", corpus_version, RUNS, gold_version(gold))
    return [(item.id, prompt) for item, prompt, _ in asks]


def _say(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def _fit(path: Path, *, download: bool) -> int:
    """The fit command: the context and GPU layer count to pin in a llama config on this
    machine, and the tokens per second on its longest dev prompt."""
    try:
        config = load_generation_config(path)
        local = config.generator
        if not isinstance(local, Llama):
            raise ConfigError(f"{config.name} does not answer with a local model")
        binary, _ = verified_binary(load_pin(PIN), INSTALL)
        model = verified_file(
            local.repo, local.revision, local.file, local.sha256, offline=not download
        )
        prompts = dict(_dev_prompts(config))
        log = LOGS / f"{time.strftime('%Y-%m-%d-%H%M%S')}-fit-{config.name}.log"
        counting = replace(local, context=COUNTING_CONTEXT, gpu_layers=0)
        with LlamaServer(binary, model, counting, log=log) as server:
            counts = {
                item: prompt_tokens(server, prompt, local)
                for item, prompt in prompts.items()
            }
        item = max(counts, key=counts.__getitem__)
        longest = prompts[item]
        context = fitted_context(counts[item], local)
        room = local.max_tokens + local.reasoning_budget
        _say(
            f"the longest of {len(counts)} dev prompts is {item}, {counts[item]:,}"
            f" tokens, with {room:,} for the answer"
        )

        def fits(layers: int) -> bool:
            trial = replace(local, context=context, gpu_layers=layers)
            prefill = {**chat_request(longest, trial), "max_tokens": 1}
            try:
                with LlamaServer(binary, model, trial, log=log) as server:
                    server.call("/v1/chat/completions", prefill)
            except ServerFailed as err:
                _say(f"{layers} GPU layers: {err}")
                return False
            _say(f"{layers} GPU layers: the server prefills {item}")
            return True

        layers = largest_layers(fits)
        fitted = replace(local, context=context, gpu_layers=layers)
        with LlamaServer(binary, model, fitted, log=log) as server:
            # Only the timings are read: what the model generates is never printed.
            timings = server.call(
                "/v1/chat/completions", chat_request(longest, fitted)
            )["timings"]
    except (OSError, RuntimeError, ValueError) as err:
        print(f"refused: {err}")
        return 1
    print(f"context = {context}")
    print(f"gpu_layers = {layers}")
    print(
        f"answering {item}: {timings['prompt_per_second']:,.1f} prompt tokens/s,"
        f" {timings['predicted_per_second']:,.1f} generated tokens/s"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m regulator_graded_rag.llama",
        description="The pinned llama.cpp build that serves the local generators.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "install", help=f"install the pinned build under {INSTALL.as_posix()}"
    )
    command.add_argument(
        "--download", action="store_true", help="download a zip that is missing"
    )
    command = commands.add_parser(
        "fit", help="print the context and GPU layers to pin in a llama config"
    )
    command.add_argument("--config", type=Path, required=True, help="a llama config")
    command.add_argument(
        "--download", action="store_true", help="download the model file if missing"
    )
    args = parser.parse_args(argv)
    if args.command == "fit":
        return _fit(args.config, download=args.download)
    pin = load_pin(PIN)
    try:
        binary = install(pin, INSTALL, download=args.download, fetch=download_file)
    except (BuildMissing, BuildMismatch) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 1
    print(f"llama.cpp {pin.tag} ({pin.commit[:7]}) is installed: {binary.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
