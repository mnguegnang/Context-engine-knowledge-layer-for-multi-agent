"""Direct mapping (STAGE 2.4.1): write the OWL schema and all rows as Turtle, load a store, check.

Usage:
    .venv/bin/python scripts/build_direct_mapping.py --dry-run 20000
    .venv/bin/python scripts/build_direct_mapping.py [--replace-store]

Run scripts/build_database.py first. ``--dry-run N`` maps only the first N rows of each relation to
a sample file and checks it; nothing else is written. Exits with status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import duckdb
import pyoxigraph as ox

from salt_ctx import direct_mapping as dm
from salt_ctx.config import DEFAULT_BUDGET_PATH, DEFAULT_CONFIG_PATH, load_config

ROUND_TRIP_ROWS = 200  # rows per relation read back from the store and compared with DuckDB


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    parser.add_argument("--dry-run", type=int, metavar="N", help="map only N rows per relation")
    parser.add_argument("--replace-store", action="store_true", help="delete an existing store")
    args = parser.parse_args()

    cfg = load_config(args.config, args.budget)
    onto = cfg.ontology
    problems: list[str] = []

    with duckdb.connect(str(cfg.paths.duckdb_path), read_only=True) as con:
        for fk, n in dm.dangling_references(con, onto).items():
            if n:
                problems.append(f"{fk}: {n} values reference no row")

        if args.dry_run is not None:
            out = onto.abox_file.with_suffix(f".dry{args.dry_run}.ttl")
            start = time.perf_counter()
            n = dm.write_turtle(dm.abox_triples(con, onto, args.dry_run), out, onto.base_iri)
            secs = time.perf_counter() - start
            full = dm.expected_counts(con, onto)["emitted"]
            print(f"dry run: {n:,} triples in {secs:.1f} s -> {out}")
            print(f"full run estimate: {full:,} triples, about {full / n * secs / 60:.0f} min")
            return report(problems)

        n_tbox = dm.write_turtle(dm.tbox_triples(con, onto), onto.tbox_file, onto.base_iri)
        print(f"schema:    {n_tbox:>12,} triples -> {onto.tbox_file}")

        expected = dm.expected_counts(con, onto)
        start = time.perf_counter()
        n_abox = dm.write_turtle(dm.abox_triples(con, onto), onto.abox_file, onto.base_iri)
        print(
            f"instances: {n_abox:>12,} triples -> {onto.abox_file} "
            f"({time.perf_counter() - start:.0f} s)"
        )
        if n_abox != expected["emitted"]:
            problems.append(f"wrote {n_abox} instance triples, SQL expects {expected['emitted']}")

        if args.replace_store and onto.store_dir.exists():
            shutil.rmtree(onto.store_dir)
        start = time.perf_counter()
        in_store = dm.load_store(onto.store_dir, [onto.tbox_file, onto.abox_file])
        print(
            f"store:     {in_store:>12,} triples -> {onto.store_dir} "
            f"({time.perf_counter() - start:.0f} s)"
        )
        if in_store != n_tbox + expected["distinct"]:
            problems.append(f"store holds {in_store}, expected {n_tbox + expected['distinct']}")

        store = ox.Store.read_only(str(onto.store_dir))
        problems += dm.round_trip_mismatches(con, store, onto, ROUND_TRIP_ROWS, cfg.evaluation.seed)
        print(f"round trip: {ROUND_TRIP_ROWS} rows per relation compared")

    return report(problems)


def report(problems: list[str]) -> int:
    for p in problems:
        print(f"CHECK FAILED: {p}", file=sys.stderr)
    print("all checks passed" if not problems else f"{len(problems)} check(s) failed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
