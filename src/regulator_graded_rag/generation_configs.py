# Author: Nicola Antonello
"""Generation configs: one TOML file per configuration, in eval/configs/ (ADR-0023).

A config names its mode and its generator: a local model that llama.cpp serves, pinned by
its repository's commit and its file's SHA-256 (ADR-0026), or a Claude model with its
thinking and effort (ADR-0028). Oracle and end-to-end configs name the committed
retrieval run their passages come from and how many each prompt gets; a closed-book
config has none. A config may also answer a seeded sample of the items or plant one
passage in every prompt. A tuned config answers nothing itself: it names one source run
per number of passages, and its passages and items are theirs (ADR-0024).

As with retrieval configs, a config runs exactly as written or not at all: each table
holds only the keys its kind uses, a value out of its range is refused rather than
rounded, and a config that produced a committed run is never edited (ADR-0023).
"""

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from regulator_graded_rag import records
from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.metrics import DEPTH
from regulator_graded_rag.prompts import MODES

FAMILIES = ("qwen", "gemma")
THINKING = ("disabled", "between_tools", "adaptive")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_MONTH = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")
_K = re.compile(r"[1-9][0-9]*")
_KEYS = {
    "config": {"name", "mode", "generator", "passages", "sample", "injection", "tuned"},
    "llama": {
        "kind",
        "repo",
        "revision",
        "file",
        "sha256",
        "family",
        "context",
        "gpu_layers",
        "cpu_moe",
        "max_tokens",
        "reasoning_budget",
        "seed",
        "cutoff",
        "cutoff_source",
    },
    "claude": {"kind", "model", "thinking", "effort", "max_tokens"},
    "passages": {"source", "k"},
    "sample": {"size", "seed"},
    "injection": {"passage_id", "text"},
    "tuned": {"runs", "folds", "seed"},
}


@dataclass(frozen=True)
class Llama:
    repo: str
    revision: str
    file: str
    sha256: str
    family: str
    context: int
    gpu_layers: int
    cpu_moe: bool
    max_tokens: int
    reasoning_budget: int
    seed: int
    cutoff: str
    cutoff_source: str


@dataclass(frozen=True)
class Claude:
    model: str
    thinking: str
    effort: str
    max_tokens: int


@dataclass(frozen=True)
class Passages:
    source: str
    k: int


@dataclass(frozen=True)
class Sample:
    size: int
    seed: str


@dataclass(frozen=True)
class Injection:
    passage_id: str
    text: str


@dataclass(frozen=True)
class Tuned:
    runs: dict[int, str]
    folds: int
    seed: str


@dataclass(frozen=True)
class GenerationConfig:
    name: str
    path: str
    sha256: str
    text: str
    mode: str
    generator: Llama | Claude
    passages: Passages | None
    sample: Sample | None
    injection: Injection | None
    tuned: Tuned | None


def _table(value: object, kind: str, where: str) -> dict[str, Any]:
    """The value as a table holding only the keys its kind uses."""
    if not isinstance(value, dict):
        raise ConfigError(f"{where} is not a table")
    unknown = sorted(set(value) - _KEYS[kind])
    if unknown:
        raise ConfigError(f"{where}: unknown keys {', '.join(unknown)}")
    return value


def _text(table: dict[str, Any], key: str, where: str, *, empty: bool = False) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not (value or empty):
        kind = "a string" if empty else "a non-empty string"
        raise ConfigError(f"{where} needs {key} as {kind}")
    return value


def _whole(
    table: dict[str, Any], key: str, where: str, least: int = 1, most: int | None = None
) -> int:
    value = table.get(key)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < least
        or (most is not None and value > most)
    ):
        span = f"of {least} or more" if most is None else f"from {least} to {most}"
        raise ConfigError(f"{where} needs {key} as a whole number {span}")
    return value


def _choice(
    table: dict[str, Any], key: str, where: str, choices: tuple[str, ...]
) -> str:
    value = table.get(key)
    if value not in choices:
        raise ConfigError(f"{where}: {key} must be one of {', '.join(choices)}")
    return str(value)


def _llama(table: dict[str, Any], where: str) -> Llama:
    revision = _text(table, "revision", where)
    if not _COMMIT.fullmatch(revision):
        raise ConfigError(
            f"{where}'s revision is not a commit's 40 lowercase hex digits"
        )
    sha256 = _text(table, "sha256", where)
    if not _SHA256.fullmatch(sha256):
        raise ConfigError(f"{where}'s sha256 is not a SHA-256 in lowercase hex")
    file = _text(table, "file", where)
    if not file.endswith(".gguf"):
        raise ConfigError(f"{where}'s file is not a GGUF file")
    if not isinstance(table.get("cpu_moe"), bool):
        raise ConfigError(f"{where} needs cpu_moe as true or false")
    cutoff = _text(table, "cutoff", where, empty=True)
    if cutoff and not _MONTH.fullmatch(cutoff):
        raise ConfigError(
            f"{where}'s cutoff is not YYYY-MM, or empty when none is stated"
        )
    return Llama(
        repo=_text(table, "repo", where),
        revision=revision,
        file=file,
        sha256=sha256,
        family=_choice(table, "family", where, FAMILIES),
        context=_whole(table, "context", where),
        gpu_layers=_whole(table, "gpu_layers", where, least=0),
        cpu_moe=table["cpu_moe"],
        max_tokens=_whole(table, "max_tokens", where),
        reasoning_budget=_whole(table, "reasoning_budget", where, least=0),
        seed=_whole(table, "seed", where, least=0),
        cutoff=cutoff,
        cutoff_source=_text(table, "cutoff_source", where),
    )


def _generator(value: object, where: str) -> Llama | Claude:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} is not a table")
    kind = value.get("kind")
    if kind == "llama":
        return _llama(_table(value, "llama", where), where)
    if kind == "claude":
        table = _table(value, "claude", where)
        return Claude(
            model=_text(table, "model", where),
            thinking=_choice(table, "thinking", where, THINKING),
            effort=_choice(table, "effort", where, EFFORTS),
            max_tokens=_whole(table, "max_tokens", where),
        )
    raise ConfigError(f"{where}: unknown generator kind {kind!r}")


def _tuned(value: object, where: str) -> Tuned:
    table = _table(value, "tuned", where)
    runs = table.get("runs")
    if not isinstance(runs, dict) or len(runs) < 2:
        raise ConfigError(f"{where} needs runs, two or more source runs by k")
    by_k: dict[int, str] = {}
    for key, run in runs.items():
        if not _K.fullmatch(key) or int(key) > DEPTH:
            raise ConfigError(f"{where}: {key!r} in runs is not a k from 1 to {DEPTH}")
        if not isinstance(run, str) or not run:
            raise ConfigError(f"{where}: runs needs a run's name for k {key}")
        by_k[int(key)] = run
    if len(set(by_k.values())) != len(by_k):
        raise ConfigError(f"{where}: runs names one run for two values of k")
    return Tuned(
        dict(sorted(by_k.items())),
        _whole(table, "folds", where, least=2),
        _text(table, "seed", where),
    )


def load_generation_config(path: Path) -> GenerationConfig:
    """The config in the file, refused with ConfigError unless it can run as written."""
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    where = path.as_posix()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"{where}: {err}") from err
    data = _table(data, "config", where)
    if data.get("name") != path.stem:
        raise ConfigError(
            f"{where}: its name {data.get('name')!r} must be the file's name,"
            f" {path.stem!r}"
        )
    mode = data.get("mode")
    if mode not in MODES:
        raise ConfigError(f"{where}: mode must be one of {', '.join(MODES)}")
    if "generator" not in data:
        raise ConfigError(f"{where} needs a [generator] table")
    generator = _generator(data["generator"], f"{where} [generator]")
    passages: Passages | None = None
    sample: Sample | None = None
    injection: Injection | None = None
    tuned: Tuned | None = None
    if "passages" in data:
        table = _table(data["passages"], "passages", f"{where} [passages]")
        passages = Passages(
            _text(table, "source", f"{where} [passages]"),
            _whole(table, "k", f"{where} [passages]", most=DEPTH),
        )
    if "sample" in data:
        table = _table(data["sample"], "sample", f"{where} [sample]")
        sample = Sample(
            _whole(table, "size", f"{where} [sample]"),
            _text(table, "seed", f"{where} [sample]"),
        )
    if "injection" in data:
        table = _table(data["injection"], "injection", f"{where} [injection]")
        injection = Injection(
            _text(table, "passage_id", f"{where} [injection]"),
            _text(table, "text", f"{where} [injection]"),
        )
    if "tuned" in data:
        tuned = _tuned(data["tuned"], f"{where} [tuned]")
        if mode != "end_to_end":
            raise ConfigError(f"{where}: [tuned] needs mode end_to_end")
        if (passages, sample, injection) != (None, None, None):
            raise ConfigError(
                f"{where}: a [tuned] config takes its passages and items from its"
                " source runs, so it has no [passages], [sample] or [injection]"
            )
    elif mode == "closed_book":
        if passages is not None:
            raise ConfigError(f"{where}: mode closed_book takes no [passages]")
        if injection is not None:
            raise ConfigError(
                f"{where}: mode closed_book takes no [injection], since its prompts"
                " have no passages to plant one among"
            )
    elif passages is None:
        raise ConfigError(f"{where}: mode {mode} needs [passages]")
    return GenerationConfig(
        name=path.stem,
        path=where,
        sha256=hashlib.sha256(raw).hexdigest(),
        text=text,
        mode=mode,
        generator=generator,
        passages=passages,
        sample=sample,
        injection=injection,
        tuned=tuned,
    )


def generation_config(path: Path, root: Path, repo: Path) -> GenerationConfig:
    """The config in the file, with its path as a committed record may show it; refused
    with ConfigError when a run under root answered with a config of the same name and
    other contents, since a config that produced a run is never edited (ADR-0023)."""
    config = replace(load_generation_config(path), path=records.recorded(path, repo))
    for run_file in sorted(root.glob("*/run.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        ran = records.value_at(run, "config.sha256")
        if run.get("generator") == config.name and ran not in (None, config.sha256):
            raise ConfigError(
                f"{run_file.parent.as_posix()} ran {config.name} from a config with"
                f" SHA-256 {ran}, and {config.path} now has {config.sha256}: a changed"
                " config needs a new name"
            )
    return config
