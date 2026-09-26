"""Load the released SALT tables into DuckDB, flatten them, check them, print a summary.

Usage:
    .venv/bin/python scripts/build_database.py [--config config.yaml] [--budget config/budget.yaml]

Run scripts/download_data.py first. Exits with status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

from salt_ctx.config import DEFAULT_BUDGET_PATH, DEFAULT_CONFIG_PATH, load_config
from salt_ctx.relational import build_database, check_database, row_counts, split_date_bounds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    args = parser.parse_args()

    cfg = load_config(args.config, args.budget)
    ds = cfg.dataset
    raw_dir = cfg.paths.raw_dir / ds.sources.salt.subdir
    cfg.paths.duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(cfg.paths.duckdb_path)) as con:
        build_database(con, raw_dir, cfg.paths.queries_dir, ds)
        for table, n in row_counts(con, [*ds.tables, ds.join.table]).items():
            print(f"{table:<22}{n:>12,} rows")
        bounds = split_date_bounds(con, ds.join.table, ds.date_column)
        for split in ("train", "validation", "test", None):
            if split in bounds:
                first, last, n = bounds[split]
                print(f"{ds.join.table}/{split!s:<11}{first} .. {last}{n:>12,} rows")
        problems = check_database(con, ds)

    for p in problems:
        print(f"CHECK FAILED: {p}", file=sys.stderr)
    print("all checks passed" if not problems else f"{len(problems)} check(s) failed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
