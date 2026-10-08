"""Tests for salt_ctx.acquire. No network: fetchers are faked or served by httpx.MockTransport."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from salt_ctx import acquire
from salt_ctx.acquire import (
    ChecksumMismatchError,
    fetch_source,
    github_fetcher,
    huggingface_fetcher,
    sha256_file,
    verify_file,
)
from salt_ctx.config import SourceConfig, load_config

COMMIT = "a" * 40
PAYLOAD = {"x.parquet": b"alpha", "nested/y.json": b'{"k": 1}'}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source(files: dict[str, bytes] = PAYLOAD, repo: str = "org/repo") -> SourceConfig:
    return SourceConfig(
        repo=repo, revision=COMMIT, subdir="src", files={k: _sha(v) for k, v in files.items()}
    )


class FakeFetcher:
    """Serves bytes from a dict and records every requested name."""

    def __init__(self, data: dict[str, bytes]) -> None:
        self.data, self.calls = data, []  # type: list[str]

    def __call__(self, name: str, dest: Path) -> None:
        self.calls.append(name)
        dest.write_bytes(self.data[name])


# --- sha256_file (Exercise 2.1) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "digest"),
    [  # FIPS 180-2 / NIST test vectors for SHA-256
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ],
)
def test_sha256_known_vectors(tmp_path: Path, data: bytes, digest: str) -> None:
    f = tmp_path / "f"
    f.write_bytes(data)
    assert sha256_file(f) == digest


@settings(max_examples=50)
@given(data=st.binary(max_size=5000), chunk=st.integers(min_value=1, max_value=4096))
def test_sha256_independent_of_chunk_size(
    tmp_path_factory: pytest.TempPathFactory, data: bytes, chunk: int
) -> None:
    """Metamorphic: how the file is sliced for reading must not change its hash."""
    f = tmp_path_factory.mktemp("h") / "f"
    f.write_bytes(data)
    assert sha256_file(f, chunk_size=chunk) == _sha(data)


def test_sha256_reads_in_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole file must never be read in one call larger than chunk_size."""
    f = tmp_path / "f"
    f.write_bytes(b"z" * 1000)
    sizes: list[int] = []
    real_open = Path.open

    def spy_open(self: Path, *a: object, **k: object):  # type: ignore[no-untyped-def]
        fh = real_open(self, *a, **k)  # type: ignore[arg-type]
        real_read = fh.read

        def read(n: int = -1) -> bytes:
            sizes.append(n)
            return real_read(n)

        fh.read = read
        return fh

    monkeypatch.setattr(Path, "open", spy_open)
    assert sha256_file(f, chunk_size=100) == _sha(b"z" * 1000)
    assert sizes and all(0 < n <= 100 for n in sizes)


def test_verify_file_raises_on_mismatch(tmp_path: Path) -> None:
    f = tmp_path / "f"
    f.write_bytes(b"abc")
    verify_file(f, _sha(b"abc"))
    with pytest.raises(ChecksumMismatchError, match="expected"):
        verify_file(f, _sha(b"abd"))


# --- fetch_source ---------------------------------------------------------------------------


def test_fetch_source_downloads_and_verifies(tmp_path: Path) -> None:
    fake = FakeFetcher(PAYLOAD)
    paths = fetch_source(_source(), tmp_path, fake)
    assert [p.relative_to(tmp_path / "src").as_posix() for p in paths] == list(PAYLOAD)
    assert all(p.read_bytes() == PAYLOAD[n] for p, n in zip(paths, PAYLOAD, strict=True))
    assert fake.calls == list(PAYLOAD)


def test_fetch_source_skips_verified_files(tmp_path: Path) -> None:
    fetch_source(_source(), tmp_path, FakeFetcher(PAYLOAD))
    again = FakeFetcher(PAYLOAD)
    fetch_source(_source(), tmp_path, again)
    assert again.calls == []


def test_fetch_source_replaces_corrupted_file(tmp_path: Path) -> None:
    fetch_source(_source(), tmp_path, FakeFetcher(PAYLOAD))
    (tmp_path / "src" / "x.parquet").write_bytes(b"corrupt")
    again = FakeFetcher(PAYLOAD)
    fetch_source(_source(), tmp_path, again)
    assert again.calls == ["x.parquet"]
    assert (tmp_path / "src" / "x.parquet").read_bytes() == b"alpha"


def test_fetch_source_mismatch_leaves_nothing(tmp_path: Path) -> None:
    tampered = FakeFetcher({**PAYLOAD, "x.parquet": b"tampered"})
    with pytest.raises(ChecksumMismatchError):
        fetch_source(_source(), tmp_path, tampered)
    assert not any((tmp_path / "src").rglob("x.parquet*"))


def test_fetch_source_cleans_part_file_on_fetch_error(tmp_path: Path) -> None:
    def broken(name: str, dest: Path) -> None:
        dest.write_bytes(b"half")
        raise ConnectionError("dropped")

    with pytest.raises(ConnectionError):
        fetch_source(_source(), tmp_path, broken)
    assert not any((tmp_path / "src").rglob("*.part"))


# --- concrete fetchers ----------------------------------------------------------------------


def test_github_fetcher_requests_pinned_commit(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=b"alpha")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        fetch = github_fetcher(_source(repo="SAP-samples/salt-kg"), client)
        fetch("data/x.json", tmp_path / "out")
    assert seen == [f"https://raw.githubusercontent.com/SAP-samples/salt-kg/{COMMIT}/data/x.json"]
    assert (tmp_path / "out").read_bytes() == b"alpha"


def test_github_fetcher_raises_on_http_error(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(404))
    with httpx.Client(transport=transport) as client, pytest.raises(httpx.HTTPStatusError):
        github_fetcher(_source(), client)("x", tmp_path / "out")


def test_huggingface_fetcher_passes_pinned_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = tmp_path / "cache.bin"
    cached.write_bytes(b"alpha")
    captured: dict[str, object] = {}

    def fake_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(cached)

    monkeypatch.setattr(acquire, "hf_hub_download", fake_download)
    huggingface_fetcher(_source(repo="SAP/SALT"), token="t")("x.parquet", tmp_path / "out")
    assert captured == {
        "repo_id": "SAP/SALT",
        "filename": "x.parquet",
        "repo_type": "dataset",
        "revision": COMMIT,
        "token": "t",
    }
    assert (tmp_path / "out").read_bytes() == b"alpha"


# --- live contract (network, free; run with: pytest -m live) --------------------------------


@pytest.mark.live
def test_live_github_licence_matches_manifest(tmp_path: Path) -> None:
    src = load_config().dataset.sources.saltkg
    only_licence = src.model_copy(update={"files": {"LICENSE": src.files["LICENSE"]}})
    with httpx.Client(timeout=30) as client:
        [path] = fetch_source(only_licence, tmp_path, github_fetcher(only_licence, client))
    assert path.read_text().startswith("Creative Commons Attribution-NonCommercial-ShareAlike 4.0")


def test_acquire_all_wires_both_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import SecretStr

    from salt_ctx.config import Secrets

    seen: dict[str, object] = {}

    def fake_fetch_source(source: SourceConfig, raw_dir: Path, fetch: object) -> list[Path]:
        seen[source.subdir] = raw_dir
        return [raw_dir / source.subdir]

    def fake_hf(source: SourceConfig, token: str | None) -> object:
        seen["token"] = token
        return object()

    monkeypatch.setattr(acquire, "fetch_source", fake_fetch_source)
    monkeypatch.setattr(acquire, "huggingface_fetcher", fake_hf)
    cfg = load_config()
    with httpx.Client() as client:
        out = acquire.acquire_all(cfg, Secrets(hf_token=SecretStr("tok")), client)
    assert set(out) == {"salt", "saltkg", "sapcr"}
    assert seen == {
        "salt": cfg.paths.raw_dir,
        "salt-kg": cfg.paths.raw_dir,
        "sap-cr": cfg.paths.raw_dir,
        "token": "tok",
    }
