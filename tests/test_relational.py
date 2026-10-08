"""Tests for salt_ctx.relational: loading, the Listing 1 join, split assignment, checks, and
header/item field levels."""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from salt_ctx.config import DatasetConfig, DateRange, SplitsConfig, load_config
from salt_ctx.relational import (
    build_database,
    check_database,
    check_join,
    multi_valued_documents,
    row_counts,
    split_cardinality,
    split_case_sql,
    split_of,
)

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "queries"

SPLITS = SplitsConfig(
    train=DateRange(start=dt.date(2018, 1, 1), end=dt.date(2020, 1, 31)),
    validation=DateRange(start=dt.date(2020, 2, 1), end=dt.date(2020, 6, 30)),
    test=DateRange(start=dt.date(2020, 7, 1), end=dt.date(2020, 12, 31)),
)

HEADER_COLS = [
    "SALESDOCUMENT", "SALESOFFICE", "SALESGROUP", "CUSTOMERPAYMENTTERMS", "SHIPPINGCONDITION",
    "SALESDOCUMENTTYPE", "SALESORGANIZATION", "DISTRIBUTIONCHANNEL", "ORGANIZATIONDIVISION",
    "BILLINGCOMPANYCODE", "TRANSACTIONCURRENCY", "INCOTERMSCLASSIFICATION", "CREATIONDATE",
    "CREATIONTIME",
]  # fmt: skip
ITEM_COLS = [
    "SALESDOCUMENT", "SALESDOCUMENTITEM", "PLANT", "SHIPPINGPOINT", "SALESDOCUMENTITEMCATEGORY",
    "PRODUCT", "SOLDTOPARTY", "SHIPTOPARTY", "BILLTOPARTY", "PAYERPARTY", "INCOTERMSCLASSIFICATION",
]  # fmt: skip
CUSTOMER_COLS = ["CUSTOMER", "ADDRESSID"]
ADDRESS_COLS = ["ADDRESSID", "ADDRESSREPRESENTATIONCODE", "COUNTRY", "REGION"]
TYPES = {"CREATIONDATE": "TIMESTAMP", "CREATIONTIME": "TIME"}

# (document, date, sales group, header incoterms, released file)
HEADERS = [
    ("1", "2018-03-01", "G1", "EXW", "H_train.parquet"),
    ("2", "2020-01-31", "G2", "FOB", "H_train.parquet"),
    ("3", "2020-02-01", "G3", "EXW", "H_train.parquet"),
    ("4", "2020-07-01", "G1", "CIF", "H_test.parquet"),
    ("5", "2020-12-31", None, "EXW", "H_test.parquet"),
]
# (document, item, plant, item incoterms, sold-to, ship-to, released file)
# Order 1: 2 plants, 2 item incoterms. Order 3: 1 NULL plant; item 3/10 ships to C3, which is
# not in the customer table.
ITEMS = [
    ("1", "10", "P1", "EXW", "C1", "C2", "I_train.parquet"),
    ("1", "20", "P2", "FOB", "C1", "C2", "I_train.parquet"),
    ("2", "10", "P1", "FOB", "C2", "C2", "I_train.parquet"),
    ("3", "10", None, "EXW", "C1", "C3", "I_train.parquet"),
    ("3", "20", "P1", "EXW", "C1", "C1", "I_train.parquet"),
    ("4", "10", "P1", "CIF", "C2", "C1", "I_test.parquet"),
    ("5", "10", "P3", "EXW", "C1", "C2", "I_test.parquet"),
]
CUSTOMERS = [("C1", "A1"), ("C2", "A2")]
ADDRESSES = [("A1", None, "DE", "BY"), ("A2", None, "FR", None)]

# Independent oracle for SAP's released join: the 28 JoinedTables columns, written separately
# from queries/flatten_items.sql so the check compares 2 code paths.
REFERENCE_SQL = """
SELECT h.SALESDOCUMENT, h.SALESOFFICE, h.SALESGROUP, h.CUSTOMERPAYMENTTERMS, h.SHIPPINGCONDITION,
  h.SALESDOCUMENTTYPE, h.SALESORGANIZATION, h.DISTRIBUTIONCHANNEL, h.ORGANIZATIONDIVISION,
  h.BILLINGCOMPANYCODE, h.TRANSACTIONCURRENCY, h.CREATIONDATE, h.CREATIONTIME,
  h.INCOTERMSCLASSIFICATION AS HEADERINCOTERMSCLASSIFICATION, i.SALESDOCUMENTITEM, i.PLANT,
  i.SHIPPINGPOINT, i.SALESDOCUMENTITEMCATEGORY, i.PRODUCT, i.SOLDTOPARTY, i.SHIPTOPARTY,
  i.BILLTOPARTY, i.PAYERPARTY, i.INCOTERMSCLASSIFICATION AS ITEMINCOTERMSCLASSIFICATION,
  (SELECT min(ADDRESSID) FROM c WHERE CUSTOMER = i.SOLDTOPARTY) AS ADDRESSID_SOLDTOPARTY,
  (SELECT min(ADDRESSID) FROM c WHERE CUSTOMER = i.BILLTOPARTY) AS ADDRESSID_BILLTOPARTY,
  (SELECT min(ADDRESSID) FROM c WHERE CUSTOMER = i.PAYERPARTY) AS ADDRESSID_PAYERPARTY,
  (SELECT min(ADDRESSID) FROM c WHERE CUSTOMER = i.SHIPTOPARTY) AS ADDRESSID_SHIPTOPARTY,
  h.file AS file
FROM i JOIN h USING (SALESDOCUMENT)
"""


@dataclass
class Fixture:
    headers: list[tuple[str | None, ...]] = field(default_factory=lambda: list(HEADERS))
    items: list[tuple[str | None, ...]] = field(default_factory=lambda: list(ITEMS))
    customers: list[tuple[str | None, ...]] = field(default_factory=lambda: list(CUSTOMERS))


def _copy(con: duckdb.DuckDBPyConnection, table: str, where: str, path: Path) -> None:
    con.execute(
        f"COPY (SELECT * EXCLUDE (file) FROM {table} WHERE {where}) TO $p", {"p": str(path)}
    )


def _write(raw: Path, fx: Fixture) -> None:
    """Write the 4 source tables and the reference join as parquet, like the released files."""
    con = duckdb.connect()

    def table(name: str, cols: list[str], rows: list[tuple[str | None, ...]]) -> None:
        decl = ", ".join(f"{c} {TYPES.get(c, 'VARCHAR')}" for c in [*cols, "file"])
        con.execute(f"CREATE TABLE {name} ({decl}, __index_level_0__ BIGINT)")
        for n, r in enumerate(rows):
            con.execute(f"INSERT INTO {name} VALUES ({', '.join('?' * (len(r) + 1))})", [*r, n])

    def header_row(
        d: str | None, day: str | None, g: str | None, inc: str | None, f: str | None
    ) -> tuple[str | None, ...]:
        return (d, "O1", g, "T1", "S1", "TA", "1000", "10", "00", "C1", "EUR", inc, day,
                "10:00:00", f)  # fmt: skip

    def item_row(
        d: str | None,
        it: str | None,
        plant: str | None,
        inc: str | None,
        sold: str | None,
        ship: str | None,
        f: str | None,
    ) -> tuple[str | None, ...]:
        return (d, it, plant, "SP1", "TAN", "M1", sold, ship, sold, sold, inc, f)

    table("h", HEADER_COLS, [header_row(*r) for r in fx.headers])
    table("i", ITEM_COLS, [item_row(*r) for r in fx.items])
    table("c", CUSTOMER_COLS, [(*r, "C.parquet") for r in fx.customers])
    table("a", ADDRESS_COLS, [(*r, "A.parquet") for r in ADDRESSES])
    con.execute(f"CREATE TABLE j AS {REFERENCE_SQL}")
    con.execute("ALTER TABLE j ADD COLUMN __index_level_0__ BIGINT DEFAULT 0")
    for src, stem in (("h", "H"), ("i", "I")):
        for part in ("train", "test"):
            _copy(con, src, f"file = '{stem}_{part}.parquet'", raw / f"{stem}_{part}.parquet")
    _copy(con, "c", "true", raw / "C.parquet")
    _copy(con, "a", "true", raw / "A.parquet")
    for part in ("train", "test"):
        _copy(con, "j", f"file = 'H_{part}.parquet'", raw / f"J_{part}.parquet")
    con.close()


def _dataset(n_items: int | None = None) -> DatasetConfig:
    files = ["H_train.parquet", "H_test.parquet", "I_train.parquet", "I_test.parquet",
             "C.parquet", "A.parquet", "J_train.parquet", "J_test.parquet"]  # fmt: skip
    n = len(ITEMS) if n_items is None else n_items
    return DatasetConfig.model_validate(
        {
            "sources": {
                "salt": {"repo": "o/r", "revision": "a" * 40, "subdir": "s",
                         "files": {f: "b" * 64 for f in files}},
                "saltkg": {"repo": "o/k", "revision": "c" * 40, "subdir": "k",
                           "files": {"f": "d" * 64}},
                "sapcr": {"repo": "o/s", "revision": "e" * 40, "subdir": "c",
                          "files": {"f": "f" * 64}},
            },  # fmt: skip
            "download_timeout_s": 1,
            "tables": {
                "sales_document": {"files": files[0:2], "expected_rows": len(HEADERS),
                                   "test_file": "H_test.parquet"},
                "sales_document_item": {"files": files[2:4], "expected_rows": n},
                "customer": {"files": ["C.parquet"], "expected_rows": len(CUSTOMERS)},
                "address": {"files": ["A.parquet"], "expected_rows": len(ADDRESSES)},
                "joined_items": {"files": files[6:8], "expected_rows": n,
                                 "test_file": "J_test.parquet"},
            },  # fmt: skip
            "date_column": "CREATIONDATE",
            "join": {
                "query_file": "flatten_items.sql",
                "table": "flat_items",
                "item_table": "sales_document_item",
                "reference_table": "joined_items",
            },
            "splits": SPLITS.model_dump(),
        }
    )


def _build(
    raw: Path, fx: Fixture | None = None, n_items: int | None = None
) -> tuple[duckdb.DuckDBPyConnection, DatasetConfig]:
    _write(raw, fx or Fixture())
    ds = _dataset(n_items)
    con = duckdb.connect()
    build_database(con, raw, QUERIES, ds)
    return con, ds


@pytest.fixture
def con() -> Iterator[duckdb.DuckDBPyConnection]:
    c = duckdb.connect()
    yield c
    c.close()


@pytest.fixture
def loaded(tmp_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    c, _ = _build(tmp_path)
    yield c
    c.close()


def _flat(con: duckdb.DuckDBPyConnection, doc: str, item: str, cols: str) -> tuple[object, ...]:
    row = con.execute(
        f"SELECT {cols} FROM flat_items WHERE SALESDOCUMENT = ? AND SALESDOCUMENTITEM = ?",
        [doc, item],
    ).fetchone()
    assert row is not None
    return tuple(row)


# --- loading -----------------------------------------------------------------------------------


def test_build_drops_pandas_index_and_records_source(loaded: duckdb.DuckDBPyConnection) -> None:
    cols = [r[0] for r in loaded.execute("DESCRIBE sales_document").fetchall()]
    assert "__index_level_0__" not in cols
    assert cols[-2:] == ["source_file", "split"]
    files = loaded.execute(
        "SELECT source_file, count(*) FROM sales_document GROUP BY 1 ORDER BY 1"
    ).fetchall()
    assert files == [("H_test.parquet", 2), ("H_train.parquet", 3)]


def test_undated_table_gets_no_split_column(loaded: duckdb.DuckDBPyConnection) -> None:
    cols = [r[0] for r in loaded.execute("DESCRIBE customer").fetchall()]
    assert cols == ["CUSTOMER", "ADDRESSID", "source_file"]


def test_build_is_rerunnable(loaded: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    build_database(loaded, tmp_path, QUERIES, _dataset())
    assert row_counts(loaded, ["flat_items"]) == {"flat_items": len(ITEMS)}


# --- the join (Listing 1) ----------------------------------------------------------------------


def test_join_has_released_columns_then_listing1_geography(
    loaded: duckdb.DuckDBPyConnection,
) -> None:
    flat = [r[0] for r in loaded.execute("DESCRIBE flat_items").fetchall()]
    released = [r[0] for r in loaded.execute("DESCRIBE joined_items").fetchall()][:-2]
    assert flat[:28] == released
    assert flat[28:] == [
        "SOLDTOPARTYCOUNTRY", "SOLDTOPARTYREGION", "SHIPTOCOUNTRY", "SHIPTOPARTYREGION",
        "BILLTOPARTYCOUNTRY", "BILLTOPARTYREGION", "PAYERCOUNTRY", "PAYERREGION", "split",
    ]  # fmt: skip


def test_join_keeps_1_row_per_item(loaded: duckdb.DuckDBPyConnection) -> None:
    assert row_counts(loaded, ["flat_items"]) == {"flat_items": len(ITEMS)}


def test_join_follows_each_partner_role_to_its_own_address(
    loaded: duckdb.DuckDBPyConnection,
) -> None:
    # Item 1/10: sold-to C1 -> A1 (DE, BY); ship-to C2 -> A2 (FR, no region).
    got = _flat(loaded, "1", "10", "ADDRESSID_SOLDTOPARTY, SOLDTOPARTYCOUNTRY, SOLDTOPARTYREGION, "
                "ADDRESSID_SHIPTOPARTY, SHIPTOCOUNTRY, SHIPTOPARTYREGION")  # fmt: skip
    assert got == ("A1", "DE", "BY", "A2", "FR", None)


def test_join_keeps_item_whose_customer_is_unknown(loaded: duckdb.DuckDBPyConnection) -> None:
    """LEFT JOIN: item 3/10 ships to C3, absent from the customer table; the row stays."""
    got = _flat(loaded, "3", "10", "ADDRESSID_SHIPTOPARTY, SHIPTOCOUNTRY, SOLDTOPARTYCOUNTRY")
    assert got == (None, None, "DE")


def test_join_separates_header_and_item_incoterms(loaded: duckdb.DuckDBPyConnection) -> None:
    got = _flat(loaded, "1", "20", "HEADERINCOTERMSCLASSIFICATION, ITEMINCOTERMSCLASSIFICATION")
    assert got == ("EXW", "FOB")


def test_join_carries_header_date_and_split(loaded: duckdb.DuckDBPyConnection) -> None:
    assert _flat(loaded, "4", "10", "CAST(CREATIONDATE AS DATE), split") == (
        dt.date(2020, 7, 1),
        "test",
    )


# --- split assignment --------------------------------------------------------------------------


def _sql_split(con: duckdb.DuckDBPyConnection, day: dt.date) -> str | None:
    row = con.execute(
        f"SELECT {split_case_sql(SPLITS, 'd')} FROM (SELECT ?::TIMESTAMP AS d)", [day]
    ).fetchone()
    assert row is not None
    return row[0]  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (dt.date(2017, 12, 31), None),
        (dt.date(2018, 1, 1), "train"),
        (dt.date(2020, 1, 31), "train"),
        (dt.date(2020, 2, 1), "validation"),
        (dt.date(2020, 6, 30), "validation"),
        (dt.date(2020, 7, 1), "test"),
        (dt.date(2020, 12, 31), "test"),
        (dt.date(2021, 1, 1), None),
    ],
)
def test_split_boundaries_inclusive(
    con: duckdb.DuckDBPyConnection, day: dt.date, expected: str | None
) -> None:
    assert _sql_split(con, day) == expected
    assert split_of(day, SPLITS) == expected


@settings(max_examples=200, deadline=None)
@given(st.dates(min_value=dt.date(2017, 1, 1), max_value=dt.date(2021, 12, 31)))
def test_sql_split_matches_python_reference(day: dt.date) -> None:
    """Property: the SQL CASE and the pure-Python reference agree on every date."""
    with duckdb.connect() as c:
        assert _sql_split(c, day) == split_of(day, SPLITS)


def test_time_of_day_does_not_change_split(con: duckdb.DuckDBPyConnection) -> None:
    """Metamorphic: 23:59 on the last train day is still train, not validation."""
    row = con.execute(
        f"SELECT {split_case_sql(SPLITS, 'd')} FROM (SELECT TIMESTAMP '2020-01-31 23:59:59' AS d)"
    ).fetchone()
    assert row == ("train",)


# --- checks ------------------------------------------------------------------------------------


def test_clean_data_passes(loaded: duckdb.DuckDBPyConnection) -> None:
    assert check_database(loaded, _dataset()) == []


def test_wrong_row_count_reported(tmp_path: Path) -> None:
    c, ds = _build(tmp_path, n_items=len(ITEMS) + 1)
    n = len(ITEMS)
    assert check_database(c, ds) == [
        f"sales_document_item: {n} rows, expected {n + 1}",
        f"joined_items: {n} rows, expected {n + 1}",
    ]


def test_row_outside_every_split_reported(tmp_path: Path) -> None:
    fx = Fixture(headers=[*HEADERS, ("9", "2021-03-01", "G1", "EXW", "H_test.parquet")])
    c, ds = _build(tmp_path, fx)
    assert "sales_document: 1 rows dated 2021-03-01..2021-03-01 fall in no split" in (
        check_database(c, ds)
    )


@pytest.mark.parametrize(
    "stray",
    [
        ("8", "2019-05-05", "G1", "EXW", "H_test.parquet"),  # test file, train date
        ("8", "2020-08-08", "G1", "EXW", "H_train.parquet"),  # train file, test date
    ],
)
def test_released_split_disagreement_reported(tmp_path: Path, stray: tuple[str, ...]) -> None:
    c, ds = _build(tmp_path, Fixture(headers=[*HEADERS, stray]))
    # The extra header also raises the header count; the disagreement must be reported too.
    assert check_database(c, ds) == [
        f"sales_document: {len(HEADERS) + 1} rows, expected {len(HEADERS)}",
        "sales_document: 1 rows where released file and test split disagree",
    ]


def test_item_without_header_is_dropped_and_reported(tmp_path: Path) -> None:
    """INNER JOIN on the header (Listing 1, line 33): an item of an unknown order is dropped,
    and the row-count check says so. This is the case of the 404 items in SAP's first upload."""
    fx = Fixture(items=[*ITEMS, ("9", "10", "P1", "EXW", "C1", "C1", "I_train.parquet")])
    c, ds = _build(tmp_path, fx, n_items=len(ITEMS) + 1)
    problems = check_join(c, ds)
    assert problems == [
        f"flat_items: {len(ITEMS)} rows, but sales_document_item has {len(ITEMS) + 1}"
    ]


def test_duplicate_customer_key_fan_out_reported(tmp_path: Path) -> None:
    """A customer listed twice multiplies every item that references it through the LEFT JOIN."""
    c, ds = _build(tmp_path, Fixture(customers=[*CUSTOMERS, ("C2", "A1")]))
    problems = check_join(c, ds)
    assert problems[0].startswith("flat_items: ")
    assert "but sales_document_item has 7" in problems[0]


def test_reference_mismatch_reported_both_ways(loaded: duckdb.DuckDBPyConnection) -> None:
    loaded.execute("UPDATE joined_items SET PLANT = 'PX' WHERE SALESDOCUMENT = '2'")
    assert check_join(loaded, _dataset()) == [
        "1 rows in flat_items are not in joined_items",
        "1 rows in joined_items are not in flat_items",
    ]


def test_duplicated_reference_row_reported(loaded: duckdb.DuckDBPyConnection) -> None:
    """EXCEPT ALL compares multisets: a row twice in 1 table and once in the other counts."""
    loaded.execute("INSERT INTO joined_items SELECT * FROM joined_items WHERE SALESDOCUMENT = '2'")
    assert check_join(loaded, _dataset()) == ["1 rows in joined_items are not in flat_items"]


def test_check_database_includes_join_check(loaded: duckdb.DuckDBPyConnection) -> None:
    loaded.execute("UPDATE joined_items SET PLANT = 'PX' WHERE SALESDOCUMENT = '2'")
    assert "1 rows in flat_items are not in joined_items" in check_database(loaded, _dataset())


def test_reference_column_missing_from_join_reported(loaded: duckdb.DuckDBPyConnection) -> None:
    loaded.execute("ALTER TABLE joined_items ADD COLUMN EXTRA VARCHAR")
    assert check_join(loaded, _dataset()) == [
        "flat_items: lacks columns of joined_items: ['EXTRA']"
    ]


def test_row_order_does_not_change_results(tmp_path: Path) -> None:
    """Metamorphic: shuffling the rows inside the files changes no count, split or check."""
    rng = random.Random(0)
    shuffled = Fixture(
        headers=rng.sample(HEADERS, len(HEADERS)), items=rng.sample(ITEMS, len(ITEMS))
    )
    results = []
    for i, fx in enumerate((Fixture(), shuffled)):
        raw = tmp_path / str(i)
        raw.mkdir()
        c, ds = _build(raw, fx)
        results.append((
            c.execute("SELECT split, count(*) FROM flat_items GROUP BY 1 ORDER BY 1").fetchall(),
            check_database(c, ds),
            multi_valued_documents(c, "flat_items", "PLANT"),
        ))  # fmt: skip
        c.close()
    assert results[0] == results[1]


# --- header vs item fields (Exercise 3.1) ------------------------------------------------------


def test_header_field_is_single_valued(loaded: duckdb.DuckDBPyConnection) -> None:
    assert multi_valued_documents(loaded, "flat_items", "SALESGROUP") == 0
    assert multi_valued_documents(loaded, "flat_items", "HEADERINCOTERMSCLASSIFICATION") == 0


def test_item_field_is_multi_valued(loaded: duckdb.DuckDBPyConnection) -> None:
    # Order 1 has plants P1 and P2. Order 3 has NULL and P1: 1 non-null value, so not counted.
    assert multi_valued_documents(loaded, "flat_items", "PLANT") == 1
    assert multi_valued_documents(loaded, "flat_items", "ITEMINCOTERMSCLASSIFICATION") == 1


def test_every_extra_value_is_counted_once_per_document(tmp_path: Path) -> None:
    items = [*ITEMS, ("1", "30", "P3", "EXW", "C1", "C1", "I_train.parquet"),
             ("2", "20", "P9", "FOB", "C2", "C2", "I_train.parquet")]  # fmt: skip
    c, _ = _build(tmp_path, Fixture(items=items), n_items=len(items))
    assert multi_valued_documents(c, "flat_items", "PLANT") == 2


@pytest.mark.parametrize("name", ["NOPE", "PLANT) FROM flat_items; DROP TABLE flat_items; --"])
def test_unknown_field_rejected(loaded: duckdb.DuckDBPyConnection, name: str) -> None:
    with pytest.raises(ValueError, match="not a column"):
        multi_valued_documents(loaded, "flat_items", name)


# --- the real, downloaded data -----------------------------------------------------------------


@pytest.fixture(scope="module")
def real() -> Iterator[tuple[duckdb.DuckDBPyConnection, DatasetConfig]]:
    cfg = load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")
    raw = ROOT / cfg.paths.raw_dir / cfg.dataset.sources.salt.subdir
    if not all((raw / f).exists() for f in cfg.dataset.sources.salt.files):
        pytest.skip("SALT not downloaded; run scripts/download_data.py")
    with duckdb.connect() as c:
        build_database(c, raw, ROOT / cfg.paths.queries_dir, cfg.dataset)
        yield c, cfg.dataset


@pytest.mark.data
def test_real_data_passes_every_check(
    real: tuple[duckdb.DuckDBPyConnection, DatasetConfig],
) -> None:
    """Blueprint STAGE 2.3: row counts, split boundaries, and the join equal to SAP's release."""
    con, ds = real
    assert check_database(con, ds) == []


@pytest.mark.data
@pytest.mark.parametrize(
    "name",
    ["SALESGROUP", "CUSTOMERPAYMENTTERMS", "SHIPPINGCONDITION", "HEADERINCOTERMSCLASSIFICATION"],
)
def test_real_header_targets_are_order_level(
    real: tuple[duckdb.DuckDBPyConnection, DatasetConfig], name: str
) -> None:
    assert multi_valued_documents(real[0], "flat_items", name) == 0


@pytest.mark.data
def test_real_item_incoterms_vary_within_orders(
    real: tuple[duckdb.DuckDBPyConnection, DatasetConfig],
) -> None:
    assert multi_valued_documents(real[0], "flat_items", "ITEMINCOTERMSCLASSIFICATION") == 441


# --- split_cardinality (decision C9) --------------------------------------------------------------


@pytest.fixture
def card_db() -> Iterator[duckdb.DuckDBPyConnection]:
    """Train rows use codes A, B and address 1; test rows add code C, '' and address 2."""
    con = duckdb.connect()
    con.execute("CREATE TABLE flat (split VARCHAR, CODE VARCHAR, ADDR_S VARCHAR, ADDR_B VARCHAR)")
    con.execute(
        "INSERT INTO flat VALUES ('train', 'A', '1', '1'), ('train', 'B', '1', NULL), "
        "('train', '', '1', '1'), ('validation', 'V', '1', '1'), ('test', 'C', '2', '2')"
    )
    con.execute("CREATE TABLE addr (ADDRESSID VARCHAR, COUNTRY VARCHAR)")
    con.execute("INSERT INTO addr VALUES ('1', 'DE'), ('2', 'FR'), ('3', 'US')")
    yield con
    con.close()


def test_cardinality_reads_only_its_split(card_db: duckdb.DuckDBPyConnection) -> None:
    """Leakage guard: test-only values (code C, country FR) and '' are never counted."""
    got = split_cardinality(
        card_db, "flat", "train", ["CODE", "COUNTRY"], "addr", "ADDRESSID", ["ADDR_S", "ADDR_B"]
    )
    assert got == {"CODE": 2, "COUNTRY": 1}
    test = split_cardinality(
        card_db, "flat", "test", ["CODE", "COUNTRY"], "addr", "ADDRESSID", ["ADDR_S", "ADDR_B"]
    )
    assert test == {"CODE": 1, "COUNTRY": 1}


def test_cardinality_follows_every_via_column(card_db: duckdb.DuckDBPyConnection) -> None:
    card_db.execute("INSERT INTO flat VALUES ('train', 'A', NULL, '3')")
    got = split_cardinality(
        card_db, "flat", "train", ["COUNTRY"], "addr", "ADDRESSID", ["ADDR_S", "ADDR_B"]
    )
    assert got == {"COUNTRY": 2}  # DE via ADDR_S, US via ADDR_B only


@pytest.mark.parametrize(
    ("columns", "via", "key"),
    [
        (["NOPE"], ["ADDR_S"], "ADDRESSID"),
        (["CODE"], ["NOPE"], "ADDRESSID"),
        (["CODE"], ["ADDR_S"], "NOPE"),
    ],
)
def test_cardinality_rejects_unknown_columns(
    card_db: duckdb.DuckDBPyConnection, columns: list[str], via: list[str], key: str
) -> None:
    with pytest.raises(ValueError):
        split_cardinality(card_db, "flat", "train", columns, "addr", key, via)


@pytest.mark.data
def test_real_classification_is_18_code_lists_13_identifiers() -> None:
    """C9 pinned result over the 31 per-column names, training split only."""
    import json

    from salt_ctx.config import read_yaml_mapping
    from salt_ctx.enrichment import field_kind

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config.yaml", root / "config" / "budget.yaml")
    rules = read_yaml_mapping(root / "config" / "business_context.yaml")
    db = root / cfg.paths.duckdb_path
    bc = root / cfg.obkg.enriched_dir / cfg.obkg.business_context_file
    if not (db.exists() and bc.exists()):
        pytest.skip("database or business context missing")
    src = rules["cardinality_source"]
    with duckdb.connect(str(db), read_only=True) as con:
        card = split_cardinality(
            con,
            src["table"],
            "train",
            rules["columns"],
            src["lookup_table"],
            src["lookup_key"],
            src["via"],
        )
    columns = json.loads(bc.read_text(encoding="utf-8"))["columns"]
    kinds = {
        c: field_kind(
            columns[c], c, set(rules["no_reference"]), card, rules["max_code_list_cardinality"]
        )
        for c in rules["columns"]
    }
    assert sum(k == "codeList" for k in kinds.values()) == 18
    assert sum(k == "identifier" for k in kinds.values()) == 13
    assert kinds["SALESDOCUMENT"] == kinds["PRODUCT"] == "identifier"
    assert kinds["SALESGROUP"] == "codeList"
