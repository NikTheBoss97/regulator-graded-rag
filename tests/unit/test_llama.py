# Author: Nicola Antonello
"""The pinned llama.cpp build (ADR-0026): downloaded only when asked for, kept only when
each zip matches its pin, extracted only inside its folder, and used only while every
installed file matches the record its install wrote."""

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from regulator_graded_rag import llama
from regulator_graded_rag.configs import ConfigError
from regulator_graded_rag.llama import (
    PIN,
    Asset,
    BuildMismatch,
    BuildMissing,
    Pin,
    download_file,
    install,
    load_pin,
    verified_binary,
)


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
