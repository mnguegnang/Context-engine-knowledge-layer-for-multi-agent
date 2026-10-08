"""Download the pinned SALT and SALT-KG files and verify each one against its SHA-256.

Every file is fetched from an immutable revision (a commit id), written to a ``.part`` file,
hashed, and only then moved into place. A file already present with the right hash is skipped,
so the download is safe to re-run.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download

from salt_ctx.config import AppConfig, Secrets, SourceConfig

logger = logging.getLogger(__name__)

GITHUB_RAW_BASE = "https://raw.githubusercontent.com"
CHUNK_SIZE = 1 << 20  # 1 MiB: bounded memory regardless of file size

Fetcher = Callable[[str, Path], None]
"""Writes the upstream file named by the first argument to the local path in the second."""


class ChecksumMismatchError(RuntimeError):
    """A downloaded or cached file does not match its pinned SHA-256."""


def sha256_file(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Return the hex SHA-256 of a file, reading it in chunks of ``chunk_size`` bytes."""
    digest = hashlib.sha256()
    # Exercise 2.1: feed the file into `digest`, at most `chunk_size` bytes at a time.
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str) -> None:
    """Raise ``ChecksumMismatchError`` unless ``path`` hashes to ``expected_sha256``."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ChecksumMismatchError(f"{path}: expected {expected_sha256}, got {actual}")


def fetch_source(source: SourceConfig, raw_dir: Path, fetch: Fetcher) -> list[Path]:
    """Materialise every file of ``source`` under ``raw_dir / source.subdir``.

    Returns the local paths in manifest order. Raises ``ChecksumMismatchError`` on the first
    file whose content does not match, leaving no partial file behind.
    """
    target_dir = raw_dir / source.subdir
    paths: list[Path] = []
    for name, expected in source.files.items():
        dest = target_dir / name
        if dest.is_file() and sha256_file(dest) == expected:
            logger.info("present and verified: %s", dest)
            paths.append(dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        try:
            fetch(name, part)
            verify_file(part, expected)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        os.replace(part, dest)  # atomic on POSIX: readers never see a half-written file
        logger.info("downloaded and verified: %s", dest)
        paths.append(dest)
    return paths


def huggingface_fetcher(source: SourceConfig, token: str | None) -> Fetcher:
    """Fetcher for a Hugging Face dataset repo. ``token=None`` falls back to the cached login."""

    def fetch(name: str, dest: Path) -> None:
        cached = hf_hub_download(
            repo_id=source.repo,
            filename=name,
            repo_type="dataset",
            revision=source.revision,
            token=token,
        )
        shutil.copyfile(cached, dest)

    return fetch


def github_fetcher(source: SourceConfig, client: httpx.Client) -> Fetcher:
    """Fetcher for raw files of a public GitHub repo at a pinned commit."""

    def fetch(name: str, dest: Path) -> None:
        url = f"{GITHUB_RAW_BASE}/{source.repo}/{source.revision}/{name}"
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with dest.open("wb") as fh:
                for chunk in response.iter_bytes(CHUNK_SIZE):
                    fh.write(chunk)

    return fetch


def acquire_all(cfg: AppConfig, secrets: Secrets, client: httpx.Client) -> dict[str, list[Path]]:
    """Download and verify every upstream source. Returns local paths keyed by source name."""
    sources = cfg.dataset.sources
    token = secrets.hf_token.get_secret_value() if secrets.hf_token else None
    return {
        "salt": fetch_source(
            sources.salt, cfg.paths.raw_dir, huggingface_fetcher(sources.salt, token)
        ),
        "saltkg": fetch_source(
            sources.saltkg, cfg.paths.raw_dir, github_fetcher(sources.saltkg, client)
        ),
        "sapcr": fetch_source(
            sources.sapcr, cfg.paths.raw_dir, github_fetcher(sources.sapcr, client)
        ),
    }
