"""Relational layer: load the released SALT tables into DuckDB, flatten them, check them.

The released files are loaded as-is, 1 DuckDB table each, with an added ``source_file`` column
(which released file a row came from). The pandas index column ``__index_level_0__`` that the
parquet files carry is not data and is dropped. The 4 source tables are then joined to 1 row per
sales order item by ``queries/flatten_items.sql``, which follows Listing 1 of Klein et al. (2025).
Tables with a creation date get a ``split`` column (train / validation / test) from the date
ranges in ``config.yaml``. ``check_database`` compares the flat table with SAP's released join.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb

from salt_ctx.config import DatasetConfig, SplitsConfig

# SQL safety: values (file paths, file names) are always bound parameters. Identifiers cannot be
# bound, so table and column names reach SQL text only after validation: table names and the date
# column by the config patterns in ``salt_ctx.config``, field names by a column allow-list.
# The bandit B608 suppressions below rely on this.
PANDAS_INDEX_COLUMN = "__index_level_0__"
DOCUMENT_KEY = "SALESDOCUMENT"


def split_case_sql(splits: SplitsConfig, date_column: str) -> str:
    """Return a SQL ``CASE`` expression mapping ``date_column`` to its split name.

    Ranges are inclusive at both ends. A date outside every range maps to ``NULL``, so
    ``check_database`` can report it instead of it being silently assigned.
    """
    arms = [
        f"WHEN CAST({date_column} AS DATE) BETWEEN DATE '{r.start}' AND DATE '{r.end}' "
        f"THEN '{name}'"
        for name, r in (
            ("train", splits.train),
            ("validation", splits.validation),
            ("test", splits.test),
        )
    ]
    return "CASE " + " ".join(arms) + " END"


def split_of(day: dt.date, splits: SplitsConfig) -> str | None:
    """Pure-Python reference for ``split_case_sql``; used by tests as the oracle."""
    for name, r in (
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
    ):
        if r.start <= day <= r.end:
            return name
    return None


def _columns(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ? "
        "ORDER BY ordinal_position",
        [table],
    ).fetchall()
    return [r[0] for r in rows]


def _add_split(con: duckdb.DuckDBPyConnection, table: str, cfg: DatasetConfig) -> None:
    """Add a ``split`` column to ``table`` if it has the configured date column."""
    if cfg.date_column in _columns(con, table):
        case = split_case_sql(cfg.splits, cfg.date_column)
        con.execute(f"ALTER TABLE {table} ADD COLUMN split VARCHAR")  # nosec B608
        con.execute(f"UPDATE {table} SET split = {case}")  # nosec B608


def build_database(
    con: duckdb.DuckDBPyConnection, raw_dir: Path, queries_dir: Path, cfg: DatasetConfig
) -> None:
    """Load every table in ``cfg.tables`` from the released parquet files, then build the join.

    Existing tables of the same name are replaced, so the build can be re-run.
    Table and column names come from validated config (plain identifiers only); file paths
    are passed as bound parameters, never pasted into SQL text. The join SQL is a file under
    version control in ``queries_dir``, not user input.
    """
    for table, spec in cfg.tables.items():
        files = [str(raw_dir / f) for f in spec.files]
        con.execute(
            f"CREATE OR REPLACE TABLE {table} AS "  # nosec B608
            f"SELECT * EXCLUDE ({PANDAS_INDEX_COLUMN}, filename), "
            "parse_filename(filename) AS source_file "
            "FROM read_parquet($files, filename = true)",
            {"files": files},
        )
        _add_split(con, table, cfg)

    join_sql = (queries_dir / cfg.join.query_file).read_text(encoding="utf-8")
    con.execute(f"CREATE OR REPLACE TABLE {cfg.join.table} AS {join_sql}")  # nosec B608
    _add_split(con, cfg.join.table, cfg)


def row_counts(con: duckdb.DuckDBPyConnection, tables: list[str]) -> dict[str, int]:
    """Return the number of rows in each named table."""
    counts: dict[str, int] = {}
    for t in tables:
        row = con.execute(f"SELECT count(*) FROM {t}").fetchone()  # nosec B608
        counts[t] = int(row[0]) if row else 0
    return counts


def split_date_bounds(
    con: duckdb.DuckDBPyConnection, table: str, date_column: str
) -> dict[str | None, tuple[dt.date, dt.date, int]]:
    """Return ``{split: (first date, last date, rows)}`` for a table that has a split column."""
    rows = con.execute(
        f"SELECT split, min(CAST({date_column} AS DATE)), "  # nosec B608
        f"max(CAST({date_column} AS DATE)), count(*) FROM {table} GROUP BY split"
    ).fetchall()
    return {r[0]: (r[1], r[2], int(r[3])) for r in rows}


def multi_valued_documents(con: duckdb.DuckDBPyConnection, table: str, field: str) -> int:
    """Count sales documents whose ``field`` takes more than 1 distinct non-null value.

    A header-level field (defined on the sales order) must return 0 on the item-level table:
    every item of an order repeats the order's value. A field that returns more than 0 varies
    across the items of at least 1 order, so it belongs to the item, not the order.

    Raises:
        ValueError: if ``field`` is not a column of ``table``.
    """
    if field not in _columns(con, table):
        raise ValueError(f"{field!r} is not a column of {table!r}")
    query = (
        f"SELECT count(*) FROM (SELECT {DOCUMENT_KEY} FROM {table} "  # nosec B608
        f"GROUP BY {DOCUMENT_KEY} HAVING count(DISTINCT {field}) > 1)"  # nosec B608
    )
    row = con.execute(query).fetchone()
    return int(row[0]) if row else 0


def check_database(con: duckdb.DuckDBPyConnection, cfg: DatasetConfig) -> list[str]:
    """Compare the loaded tables with the config. Return 1 message per problem; empty if clean.

    Checks: every row count equals ``expected_rows``; every dated row falls in a split; and,
    where ``test_file`` is set, the configured test range selects exactly the rows SAP released
    in that file.
    """
    problems: list[str] = []
    for table, n in row_counts(con, list(cfg.tables)).items():
        expected = cfg.tables[table].expected_rows
        if n != expected:
            problems.append(f"{table}: {n} rows, expected {expected}")

    for table, spec in cfg.tables.items():
        if "split" not in _columns(con, table):
            continue
        for split, (first, last, n) in split_date_bounds(con, table, cfg.date_column).items():
            if split is None:
                problems.append(f"{table}: {n} rows dated {first}..{last} fall in no split")
        if spec.test_file is not None:
            # Our date ranges must reproduce SAP's released split: a row is in the released
            # test file exactly when its date puts it in the test split.
            row = con.execute(
                f"SELECT count(*) FROM {table} "  # nosec B608
                "WHERE (source_file = ?) IS DISTINCT FROM (split = 'test')",
                [spec.test_file],
            ).fetchone()
            disagree = int(row[0]) if row else 0
            if disagree:
                problems.append(
                    f"{table}: {disagree} rows where released file and test split disagree"
                )
    problems.extend(check_join(con, cfg))
    return problems


def check_join(con: duckdb.DuckDBPyConnection, cfg: DatasetConfig) -> list[str]:
    """Check the flat table against the item table and against SAP's released join.

    1. Row count equals the item table's: the join neither drops items nor duplicates them
       (a duplicate customer key would multiply rows through the LEFT JOINs).
    2. On every column of the released join, the flat table holds the same multiset of rows,
       compared with ``EXCEPT ALL`` in both directions.
    """
    j = cfg.join
    problems: list[str] = []
    counts = row_counts(con, [j.table, j.item_table])
    if counts[j.table] != counts[j.item_table]:
        problems.append(
            f"{j.table}: {counts[j.table]} rows, but {j.item_table} has {counts[j.item_table]}"
        )

    added = {"source_file", "split"}
    ref_cols = [c for c in _columns(con, j.reference_table) if c not in added]
    missing = sorted(set(ref_cols) - set(_columns(con, j.table)))
    if missing:
        return [*problems, f"{j.table}: lacks columns of {j.reference_table}: {missing}"]
    cols = ", ".join(ref_cols)
    for left, right in ((j.table, j.reference_table), (j.reference_table, j.table)):
        row = con.execute(
            f"SELECT count(*) FROM (SELECT {cols} FROM {left} "  # nosec B608
            f"EXCEPT ALL SELECT {cols} FROM {right})"
        ).fetchone()
        extra = int(row[0]) if row else 0
        if extra:
            problems.append(f"{extra} rows in {left} are not in {right}")
    return problems


def split_cardinality(
    con: duckdb.DuckDBPyConnection,
    table: str,
    split: str,
    columns: list[str],
    lookup_table: str,
    lookup_key: str,
    via: list[str],
) -> dict[str, int]:
    """Distinct non-missing values of each column, in the rows of 1 split only (decision C9).

    A column of ``table`` (the flat table) is counted over that table's rows of ``split``. A column
    found only in ``lookup_table`` (the address table) is counted over the lookup rows whose
    ``lookup_key`` is referenced from a ``split`` row through any column in ``via``. So an address
    used only by test orders never enters a training count. ``''`` counts as missing (D2).

    Raises:
        ValueError: if a column is in neither table, or a ``via`` column is not in ``table``.
    """
    flat, look = set(_columns(con, table)), set(_columns(con, lookup_table))
    if not set(via) <= flat or lookup_key not in look:
        raise ValueError(f"lookup columns {via} / {lookup_key} not found")
    keys = " UNION ".join(f"SELECT {v} FROM {table} WHERE split = ?" for v in via)  # nosec B608
    out: dict[str, int] = {}
    for col in columns:
        if col in flat:
            rows, params = f"{table} WHERE split = ?", [split]
        elif col in look:
            rows, params = f"{lookup_table} WHERE {lookup_key} IN ({keys})", [split] * len(via)
        else:
            raise ValueError(f"column {col!r} is in neither {table} nor {lookup_table}")
        present = f"{col} IS NOT NULL AND CAST({col} AS VARCHAR) <> ''"
        sql = f"SELECT count(DISTINCT {col}) FILTER (WHERE {present}) FROM {rows}"  # nosec B608
        row = con.execute(sql, params).fetchone()
        out[col] = int(row[0]) if row else 0
    return out
