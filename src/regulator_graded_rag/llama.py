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
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import tomllib
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.fetch import TIMEOUT_SECONDS, USER_AGENT
from regulator_graded_rag.records import write_json

PIN = Path("eval/llama-cpp.toml")
INSTALL = Path(".cache/llama")
RELEASES = "https://github.com/ggml-org/llama.cpp/releases/download"
SERVER = "llama-server.exe"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TAG = re.compile(r"b[0-9]+")
# A plain file name: no folder, and no leading dot.
_ZIP = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.zip")
_AGAIN = "run python -m regulator_graded_rag.llama install --download"


class BuildMissing(RuntimeError):
    """A build that is not downloaded or not installed, where no download was asked
    for."""


class BuildMismatch(RuntimeError):
    """A build that is not the one the pin names: a zip of another size or digest, a
    member that would land outside its folder, or an installed file that changed."""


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
    args = parser.parse_args(argv)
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
