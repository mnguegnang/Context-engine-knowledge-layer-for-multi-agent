"""Download SALT (Hugging Face) and SALT-KG (GitHub) at their pinned revisions and verify them.

Usage:
    .venv/bin/python scripts/download_data.py [--config config.yaml] [--budget config/budget.yaml]

SALT is gated: accept its terms on Hugging Face, then either set HF_TOKEN in .env or log in
once with `hf auth login`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import httpx

from salt_ctx.acquire import acquire_all
from salt_ctx.config import DEFAULT_BUDGET_PATH, DEFAULT_CONFIG_PATH, Secrets, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.budget)
    timeout = httpx.Timeout(cfg.dataset.download_timeout_s)
    with httpx.Client(timeout=timeout) as client:
        result = acquire_all(cfg, Secrets(), client)
    for name, paths in result.items():
        print(f"{name}: {len(paths)} files verified")


if __name__ == "__main__":
    main()
