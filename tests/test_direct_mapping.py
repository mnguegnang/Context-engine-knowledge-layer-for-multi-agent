"""Tests for salt_ctx.direct_mapping.

Test vectors marked "spec" are copied from the specifications:
W3C Direct Mapping (https://www.w3.org/TR/rdb-direct-mapping/), Sections 2.1 and 2.3;
R2RML (https://www.w3.org/TR/r2rml/), Section 7.3, table of IRI-safe versions.
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

import duckdb
import pyoxigraph as ox
import pytest
import rdflib
from hypothesis import given
from hypothesis import strategies as st

from salt_ctx import direct_mapping as dm
from salt_ctx.config import OntologyConfig, RelationConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
W3C_BASE = "http://foo.example/DB/"  # the @base of the W3C examples
BASE = "http://example.org/salt/"


# --- IRIs: spec vectors -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "safe"),
    [
        ("42", "42"),
        ("Hello World!", "Hello%20World%21"),
        ("2011-08-23T22:17:00Z", "2011-08-23T22%3A17%3A00Z"),
        ("~A_17.1-2", "~A_17.1-2"),
        ("葉篤正", "葉篤正"),
    ],
)
def test_iri_safe_matches_r2rml_table(text: str, safe: str) -> None:
    """spec: R2RML Section 7.3, the 5 rows of the IRI-safe example table."""
    assert dm.iri_safe(text) == safe


@given(st.text())
def test_iri_safe_round_trips(text: str) -> None:
    """Property: decoding the percent-escapes gives back the original text, and nothing unsafe
    is left in the output."""
    safe = dm.iri_safe(text)
    assert unquote(safe, errors="strict") == text
    assert all(dm._is_iunreserved(ch) or ch == "%" or ch in "0123456789ABCDEF" for ch in safe)


def test_iris_match_w3c_examples() -> None:
    """spec: Section 2.1 (<People/ID=7>, <People#fname>, <People#ref-addr>) and Section 2.3
    (<Department/name=accounting;city=Cambridge>, <People#ref-deptName;deptCity>)."""
    assert dm.table_iri(W3C_BASE, "People").value == W3C_BASE + "People"
    assert dm.row_iri(W3C_BASE, "People", ["ID"], ["7"]) == W3C_BASE + "People/ID=7"
    assert dm.literal_property_iri(W3C_BASE, "People", "fname").value == W3C_BASE + "People#fname"
    assert (
        dm.reference_property_iri(W3C_BASE, "People", ["addr"]).value
        == W3C_BASE + "People#ref-addr"
    )
    assert (
        dm.row_iri(W3C_BASE, "Department", ["name", "city"], ["accounting", "Cambridge"])
        == W3C_BASE + "Department/name=accounting;city=Cambridge"
    )
    assert (
        dm.reference_property_iri(W3C_BASE, "People", ["deptName", "deptCity"]).value
        == W3C_BASE + "People#ref-deptName;deptCity"
    )


def test_key_values_are_percent_encoded() -> None:
    assert dm.row_iri(BASE, "T", ["K"], ["a b/c"]) == BASE + "T/K=a%20b%2Fc"


# --- lexical forms --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "xsd_type", "text"),
    [
        (dt.datetime(2020, 1, 31), "date", "2020-01-31"),
        (dt.date(2020, 1, 31), "date", "2020-01-31"),
        (dt.time(11, 2, 49, tzinfo=dt.UTC), "time", "11:02:49Z"),
        (dt.time(11, 2, 49, tzinfo=dt.timezone(dt.timedelta(hours=1))), "time", "11:02:49+01:00"),
        (
            dt.time(11, 2, 49, tzinfo=dt.timezone(-dt.timedelta(minutes=90))),
            "time",
            "11:02:49-01:30",
        ),
        (dt.time(11, 2, 49, 500000, tzinfo=dt.UTC), "time", "11:02:49.5Z"),
        (dt.time(11, 2, 49), "time", "11:02:49"),
        ("0010", "string", "0010"),
    ],
)
def test_lexical_forms(value: object, xsd_type: str, text: str) -> None:
    assert dm.lexical_form(value, xsd_type) == text


@pytest.mark.parametrize(
    ("value", "xsd_type"),
    [(dt.datetime(2020, 1, 31, 9, 30), "date"), ("2020-01-31", "date"), ("11:02", "time")],
)
def test_lexical_form_rejects_wrong_values(value: object, xsd_type: str) -> None:
    with pytest.raises(ValueError):
        dm.lexical_form(value, xsd_type)


def test_every_time_form_is_valid_xsd() -> None:
    """rdflib parses xsd:time lexical forms; an invalid one would not become a Python time."""
    for t in (dt.time(0, 0, tzinfo=dt.UTC), dt.time(23, 59, 59, 1, tzinfo=dt.UTC)):
        lit = rdflib.Literal(dm.lexical_form(t, "time"), datatype=rdflib.XSD.time)
        assert isinstance(lit.toPython(), dt.time)


# --- the schema layer (Exercise 4.1 lives in schema_triples) -------------------------------------

ITEM = RelationConfig.model_validate(
    {
        "table": "items",
        "primary_key": ["DOC", "ITEM"],
        "foreign_keys": [
            {"columns": ["DOC"], "references": "Header"},
            {"columns": ["SHIPTO"], "references": "Customer"},
        ],
    }
)


def _schema() -> set[tuple[str, str, str]]:
    triples = dm.schema_triples(
        BASE, "Item", ITEM, ["DOC", "ITEM", "SHIPTO", "DAY"], {"DAY": "date"}
    )
    return {(t.subject.value, t.predicate.value, t.object.value) for t in triples}


def test_schema_has_class_and_datatype_properties() -> None:
    got = _schema()
    assert (BASE + "Item", dm.RDF_TYPE.value, dm.OWL + "Class") in got
    assert (BASE + "Item#DAY", dm.RDF_TYPE.value, dm.OWL + "DatatypeProperty") in got
    assert (BASE + "Item#DAY", dm.RDFS + "domain", BASE + "Item") in got
    assert (BASE + "Item#DAY", dm.RDFS + "range", dm.XSD + "date") in got
    assert (BASE + "Item#DOC", dm.RDFS + "range", dm.XSD + "string") in got


def test_foreign_key_becomes_object_property_with_domain_and_range() -> None:
    """Sequeda et al. (2012), Section 4.2: from the referencing class (domain) to the referenced
    class (range)."""
    got = _schema()
    ship = BASE + "Item#ref-SHIPTO"
    assert (ship, dm.RDF_TYPE.value, dm.OWL + "ObjectProperty") in got
    assert (ship, dm.RDFS + "domain", BASE + "Item") in got
    assert (ship, dm.RDFS + "range", BASE + "Customer") in got
    assert (BASE + "Item#ref-DOC", dm.RDFS + "range", BASE + "Header") in got


def test_schema_triple_count() -> None:
    """1 class + 3 per column + 3 per foreign key."""
    assert len(_schema()) == 1 + 3 * 4 + 3 * 2


# --- the instance layer on small tables ---------------------------------------------------------


def _ontology(
    relations: dict[str, dict[str, object]],
    datatypes: dict[str, str],
    empty_is_missing: bool = True,
) -> OntologyConfig:
    return OntologyConfig.model_validate(
        {
            "base_iri": BASE,
            "tbox_file": "t.ttl",
            "abox_file": "a.ttl",
            "store_dir": "s",
            "batch_rows": 2,  # small, so batching is exercised
            "empty_string_is_missing": empty_is_missing,
            "relations": relations,
            "column_datatypes": datatypes,
        }
    )


W3C_RELATIONS = {
    "People": {
        "table": "people",
        "primary_key": ["ID"],
        "foreign_keys": [{"columns": ["ADDR"], "references": "Addresses"}],
    },
    "Addresses": {"table": "addresses", "primary_key": ["ID"]},
}


@pytest.fixture
def w3c() -> Iterator[tuple[duckdb.DuckDBPyConnection, OntologyConfig]]:
    """spec: the Section 2.1 database. IDs are text here, because SALT keys are text."""
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE people (ID VARCHAR, FNAME VARCHAR, ADDR VARCHAR, source_file VARCHAR)"
    )
    con.execute("INSERT INTO people VALUES ('7', 'Bob', '18', 'f'), ('8', 'Sue', NULL, 'f')")
    con.execute("CREATE TABLE addresses (ID VARCHAR, CITY VARCHAR, STATE VARCHAR)")
    con.execute("INSERT INTO addresses VALUES ('18', 'Cambridge', 'MA')")
    yield con, _ontology(W3C_RELATIONS, {})
    con.close()


def _triples(con: duckdb.DuckDBPyConnection, cfg: OntologyConfig) -> set[tuple[str, str, str]]:
    return {(t.subject.value, t.predicate.value, t.object.value) for t in dm.abox_triples(con, cfg)}


def test_w3c_example_graph(w3c: tuple[duckdb.DuckDBPyConnection, OntologyConfig]) -> None:
    """spec: Section 2.1 lists exactly these triples (with text IDs). Sue has no address: no
    ADDR literal and no reference triple. The bookkeeping column source_file is not mapped."""
    p, a, t = BASE + "People", BASE + "Addresses", dm.RDF_TYPE.value
    expected = {
        (p + "/ID=7", t, p),
        (p + "/ID=7", p + "#ID", "7"),
        (p + "/ID=7", p + "#FNAME", "Bob"),
        (p + "/ID=7", p + "#ADDR", "18"),
        (p + "/ID=7", p + "#ref-ADDR", a + "/ID=18"),
        (p + "/ID=8", t, p),
        (p + "/ID=8", p + "#ID", "8"),
        (p + "/ID=8", p + "#FNAME", "Sue"),
        (a + "/ID=18", t, a),
        (a + "/ID=18", a + "#ID", "18"),
        (a + "/ID=18", a + "#CITY", "Cambridge"),
        (a + "/ID=18", a + "#STATE", "MA"),
    }
    assert _triples(*w3c) == expected


def test_counts_in_sql_match_generator(
    w3c: tuple[duckdb.DuckDBPyConnection, OntologyConfig],
) -> None:
    con, cfg = w3c
    n = sum(1 for _ in dm.abox_triples(con, cfg))
    assert (
        dm.expected_counts(con, cfg)
        == {"emitted": n, "distinct": n}
        == {"emitted": 12, "distinct": 12}
    )


def test_duplicate_key_merges_rows_on_one_subject(
    w3c: tuple[duckdb.DuckDBPyConnection, OntologyConfig],
) -> None:
    """Sequeda et al. (2012), Example 2: a violated primary key still gives a consistent graph; the
    2 rows share 1 node. Identical triples collapse, so distinct < emitted."""
    con, cfg = w3c
    con.execute("INSERT INTO addresses VALUES ('18', 'Boston', 'MA')")
    got = _triples(con, cfg)
    cities = {o for s, p, o in got if p == BASE + "Addresses#CITY"}
    assert cities == {"Cambridge", "Boston"}
    counts = dm.expected_counts(con, cfg)
    assert counts["emitted"] == 12 + 4
    assert counts["distinct"] == len(got) == 12 + 1


def test_dangling_reference_is_counted(
    w3c: tuple[duckdb.DuckDBPyConnection, OntologyConfig],
) -> None:
    con, cfg = w3c
    assert dm.dangling_references(con, cfg) == {"People#ref-ADDR": 0}
    con.execute("INSERT INTO people VALUES ('9', 'Ann', '99', 'f')")
    assert dm.dangling_references(con, cfg) == {"People#ref-ADDR": 1}


@pytest.mark.parametrize("empty_is_missing", [True, False])
def test_empty_string_handling(empty_is_missing: bool) -> None:
    """Deviation D2: SALT writes missing values as ''. When treated as missing, '' gives no literal
    and no reference triple, like NULL; otherwise it is an ordinary "" literal. The SQL counts
    must agree with the generator either way."""
    con = duckdb.connect()
    con.execute("CREATE TABLE people (ID VARCHAR, FNAME VARCHAR, ADDR VARCHAR)")
    con.execute("INSERT INTO people VALUES ('7', '', '18'), ('8', 'Sue', '')")
    con.execute("CREATE TABLE addresses (ID VARCHAR)")
    con.execute("INSERT INTO addresses VALUES ('18')")
    cfg = _ontology(W3C_RELATIONS, {}, empty_is_missing)
    got = _triples(con, cfg)
    p = BASE + "People"
    empty_literals = {(s_, p_) for s_, p_, o in got if o == ""}
    refs = {s_ for s_, p_, o in got if p_ == p + "#ref-ADDR"}
    if empty_is_missing:
        assert empty_literals == set()
        assert refs == {p + "/ID=7"}
        assert dm.dangling_references(con, cfg) == {"People#ref-ADDR": 0}
    else:
        assert empty_literals == {(p + "/ID=7", p + "#FNAME"), (p + "/ID=8", p + "#ADDR")}
        assert refs == {p + "/ID=7", p + "/ID=8"}  # '' is then a key value that matches no address
        assert dm.dangling_references(con, cfg) == {"People#ref-ADDR": 1}
    n = sum(1 for _ in dm.abox_triples(con, cfg))
    assert dm.expected_counts(con, cfg) == {"emitted": n, "distinct": n}


def test_composite_foreign_key_with_1_missing_column_gives_no_reference() -> None:
    """spec: Section 3, row graph: "a reference triple for each <column name list> in a table's
    foreign keys where none of the column values is NULL". Modelled on Section 2.3."""
    con = duckdb.connect()
    con.execute("CREATE TABLE dept (NAME VARCHAR, CITY VARCHAR)")
    con.execute("INSERT INTO dept VALUES ('accounting', 'Cambridge')")
    con.execute("CREATE TABLE people (ID VARCHAR, DNAME VARCHAR, DCITY VARCHAR)")
    con.execute(
        "INSERT INTO people VALUES ('7', 'accounting', 'Cambridge'), ('8', 'accounting', NULL)"
    )
    cfg = _ontology(
        {
            "Department": {"table": "dept", "primary_key": ["NAME", "CITY"]},
            "People": {
                "table": "people",
                "primary_key": ["ID"],
                "foreign_keys": [{"columns": ["DNAME", "DCITY"], "references": "Department"}],
            },
        },
        {},
    )
    refs = {(s_, o) for s_, p_, o in _triples(con, cfg) if p_ == BASE + "People#ref-DNAME;DCITY"}
    assert refs == {(BASE + "People/ID=7", BASE + "Department/NAME=accounting;CITY=Cambridge")}
    n = sum(1 for _ in dm.abox_triples(con, cfg))
    assert dm.expected_counts(con, cfg)["emitted"] == n


def test_row_order_does_not_change_the_graph() -> None:
    """Metamorphic: inserting the rows in another order gives the same set of triples."""
    rows = [(str(i), f"n{i}", str(i % 3) if i % 4 else None) for i in range(20)]
    graphs = []
    for order in (rows, random.Random(1).sample(rows, len(rows))):
        con = duckdb.connect()
        con.execute("CREATE TABLE people (ID VARCHAR, FNAME VARCHAR, ADDR VARCHAR)")
        con.executemany("INSERT INTO people VALUES (?, ?, ?)", order)
        con.execute("CREATE TABLE addresses (ID VARCHAR)")
        con.executemany("INSERT INTO addresses VALUES (?)", [("0",), ("1",), ("2",)])
        graphs.append(_triples(con, _ontology(W3C_RELATIONS, {})))
        con.close()
    assert graphs[0] == graphs[1]


def test_typed_literals_and_limit() -> None:
    con = duckdb.connect()
    con.execute("CREATE TABLE h (DOC VARCHAR, D TIMESTAMP, T TIMETZ)")
    con.execute(
        "INSERT INTO h VALUES ('1', '2020-01-31', '11:02:49+00'), ('2', '2020-02-01', NULL)"
    )
    cfg = _ontology({"H": {"table": "h", "primary_key": ["DOC"]}}, {"D": "date", "T": "time"})
    lits = {
        (t.predicate.value, t.object.value, t.object.datatype.value)
        for t in dm.abox_triples(con, cfg)
        if isinstance(t.object, ox.Literal)
    }
    assert (BASE + "H#D", "2020-01-31", dm.XSD + "date") in lits
    assert (BASE + "H#T", "11:02:49Z", dm.XSD + "time") in lits
    assert (BASE + "H#DOC", "1", dm.XSD + "string") in lits
    assert sum(1 for _ in dm.abox_triples(con, cfg, limit=1)) == 4  # type + DOC + D + T


# --- files, store, round trip -------------------------------------------------------------------


def test_turtle_file_parses_back_to_the_same_graph(
    w3c: tuple[duckdb.DuckDBPyConnection, OntologyConfig], tmp_path: Path
) -> None:
    con, cfg = w3c
    path = tmp_path / "a.ttl"
    assert dm.write_turtle(dm.abox_triples(con, cfg), path, BASE) == 12
    g = rdflib.Graph().parse(path)
    assert {(str(s), str(p), str(o)) for s, p, o in g} == _triples(con, cfg)


def test_store_load_and_round_trip(
    w3c: tuple[duckdb.DuckDBPyConnection, OntologyConfig], tmp_path: Path
) -> None:
    con, cfg = w3c
    path = tmp_path / "a.ttl"
    dm.write_turtle(dm.abox_triples(con, cfg), path, BASE)
    assert dm.load_store(tmp_path / "store", [path]) == 12
    store = ox.Store.read_only(str(tmp_path / "store"))
    assert dm.round_trip_mismatches(con, store, cfg, per_relation=5, seed=1) == []


def test_round_trip_detects_a_missing_value(
    w3c: tuple[duckdb.DuckDBPyConnection, OntologyConfig], tmp_path: Path
) -> None:
    con, cfg = w3c
    path = tmp_path / "a.ttl"
    triples = [t for t in dm.abox_triples(con, cfg) if t.object.value != "Bob"]
    dm.write_turtle(triples, path, BASE)
    dm.load_store(tmp_path / "store", [path])
    store = ox.Store.read_only(str(tmp_path / "store"))
    assert dm.round_trip_mismatches(con, store, cfg, per_relation=5, seed=1) == [
        "People ['7']: graph and table differ"
    ]


def test_load_store_refuses_to_overwrite(tmp_path: Path) -> None:
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        dm.load_store(tmp_path / "store", [])


# --- the real data ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real() -> Iterator[tuple[duckdb.DuckDBPyConnection, OntologyConfig]]:
    cfg = load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")
    db = ROOT / cfg.paths.duckdb_path
    if not db.exists():
        pytest.skip("data/salt.duckdb missing; run scripts/build_database.py")
    with duckdb.connect(str(db), read_only=True) as con:
        yield con, cfg.ontology


@pytest.mark.data
def test_real_schema_shape(real: tuple[duckdb.DuckDBPyConnection, OntologyConfig]) -> None:
    con, cfg = real
    types = [t.object.value for t in dm.tbox_triples(con, cfg) if t.predicate == dm.RDF_TYPE]
    assert types.count(dm.OWL + "Class") == 4
    assert types.count(dm.OWL + "ObjectProperty") == 6
    assert types.count(dm.OWL + "DatatypeProperty") == 14 + 11 + 2 + 4


@pytest.mark.data
def test_real_counts_and_references(real: tuple[duckdb.DuckDBPyConnection, OntologyConfig]) -> None:
    """52,948,707 triples written (3,499,972 empty values skipped, deviation D2); 4 collapse
    because 2 customer numbers occur twice."""
    con, cfg = real
    assert dm.expected_counts(con, cfg) == {"emitted": 52_948_707, "distinct": 52_948_703}
    assert set(dm.dangling_references(con, cfg).values()) == {0}
