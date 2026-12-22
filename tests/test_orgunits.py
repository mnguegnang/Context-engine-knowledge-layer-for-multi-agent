"""Tests for salt_ctx.orgunits: organisational units as nodes (STAGE 2.4.3, adjudication C13b)."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pyoxigraph as ox
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from salt_ctx.config import OrgColumnsConfig, OrgUnitsConfig, load_config
from salt_ctx.orgunits import (
    OrgAssignments,
    OrgContext,
    org_iri,
    orgunit_quads,
    read_assignments,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://example.org/salt/"
GRAPH = "urn:salt:derived-from-data"
CTX = OrgContext(BASE, "org/", GRAPH, "toy.duckdb split 'train'")
SALT = ox.NamedNode
_RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
COLUMNS = OrgColumnsConfig(
    sales_group="SALESGROUP",
    sales_office="SALESOFFICE",
    sales_organization="SALESORGANIZATION",
    distribution_channel="DISTRIBUTIONCHANNEL",
    division="ORGANIZATIONDIVISION",
)
CFG = OrgUnitsConfig(
    output=Path("unused.trig"),
    table="flat_items",
    split="train",
    iri_segment="org/",
    columns=COLUMNS,
)

# split, group, office, organisation, channel, division
TOY_ROWS = [
    ("train", "G1", "0010", "0010", "10", "10"),
    ("train", "G1", "0600", "0600", "10", "10"),  # G1 in 2 offices: both edges kept (C13c)
    ("train", "G2", "0010", "0300", "10", "10"),  # office 0010 in a 2nd sales area
    ("train", "", "0700", "0010", "10", "10"),  # no group: office and area only
    ("train", "G3", "", "0010", "10", "10"),  # no office: no edge at all
    ("validation", "G8", "0800", "0010", "10", "10"),
    ("test", "G9", "0900", "0010", "10", "10"),  # never read
]


def _toy_db(rows: list[tuple[str, ...]]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE flat_items (split VARCHAR, SALESGROUP VARCHAR, SALESOFFICE VARCHAR, "
        "SALESORGANIZATION VARCHAR, DISTRIBUTIONCHANNEL VARCHAR, ORGANIZATIONDIVISION VARCHAR)"
    )
    con.executemany("INSERT INTO flat_items VALUES (?, ?, ?, ?, ?, ?)", rows)
    return con


@pytest.fixture()
def toy() -> Iterator[OrgAssignments]:
    con = _toy_db(TOY_ROWS)
    yield read_assignments(con, CFG)
    con.close()


def _store(quads: list[ox.Quad]) -> ox.Store:
    store = ox.Store()
    store.extend(quads)
    return store


def _objects(store: ox.Store, subject: ox.NamedNode, local: str) -> set[str]:
    return {q.object.value for q in store.quads_for_pattern(subject, SALT(BASE + local), None)}


# --- reading the assignments ---------------------------------------------------------------------


def test_reads_training_split_only(toy: OrgAssignments) -> None:
    groups = {g for g, _ in toy.group_office}
    offices = {o for o, *_ in toy.office_area}
    assert groups == {"G1", "G2"}
    assert offices == {"0010", "0600", "0700"}  # 0800 (validation) and 0900 (test) are absent


def test_empty_code_gives_no_edge(toy: OrgAssignments) -> None:
    assert all("" not in pair for pair in toy.group_office)
    assert all("" not in t for t in toy.office_area)


def test_group_in_two_offices_keeps_both(toy: OrgAssignments) -> None:
    assert {o for g, o in toy.group_office if g == "G1"} == {"0010", "0600"}


def test_missing_column_is_refused() -> None:
    con = duckdb.connect()
    con.execute("CREATE TABLE flat_items (split VARCHAR, SALESGROUP VARCHAR)")
    with pytest.raises(ValueError, match="lacks columns"):
        read_assignments(con, CFG)


def test_config_refuses_any_split_but_train() -> None:
    for split in ("validation", "test"):
        with pytest.raises(ValidationError):
            OrgUnitsConfig.model_validate({**CFG.model_dump(), "split": split})


# --- IRIs ----------------------------------------------------------------------------------------


def test_class_segment_keeps_equal_codes_apart() -> None:
    office, org = org_iri(CTX, "SalesOffice", "0010"), org_iri(CTX, "SalesOrganization", "0010")
    assert office.value == BASE + "org/SalesOffice/0010"
    assert office != org


def test_sales_area_iri_has_three_segments() -> None:
    assert org_iri(CTX, "SalesArea", "0010", "10", "20").value == BASE + "org/SalesArea/0010/10/20"


def test_codes_are_percent_encoded() -> None:
    assert org_iri(CTX, "SalesGroup", "A B/1").value == BASE + "org/SalesGroup/A%20B%2F1"


_code = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=0x2FF), min_size=1, max_size=6
)


@given(st.lists(_code, min_size=1, max_size=3), st.lists(_code, min_size=1, max_size=3))
def test_distinct_code_lists_give_distinct_iris(a: list[str], b: list[str]) -> None:
    # "/" is percent-encoded inside a code, so segments cannot run into each other
    if a != b:
        assert org_iri(CTX, "SalesArea", *a) != org_iri(CTX, "SalesArea", *b)


# --- quads ---------------------------------------------------------------------------------------


def test_edges_and_nodes(toy: OrgAssignments) -> None:
    store = _store(orgunit_quads(CTX, toy))
    g1 = org_iri(CTX, "SalesGroup", "G1")
    area = org_iri(CTX, "SalesArea", "0010", "10", "10")
    assert _objects(store, g1, "assignedToSalesOffice") == {
        BASE + "org/SalesOffice/0010",
        BASE + "org/SalesOffice/0600",
    }
    assert _objects(store, org_iri(CTX, "SalesOffice", "0010"), "assignedToSalesArea") == {
        BASE + "org/SalesArea/0010/10/10",
        BASE + "org/SalesArea/0300/10/10",
    }
    assert _objects(store, area, "ofSalesOrganization") == {BASE + "org/SalesOrganization/0010"}
    assert _objects(store, area, "code") == {"0010/10/10"}


def test_every_fact_is_in_the_derived_graph_and_every_node_has_provenance(
    toy: OrgAssignments,
) -> None:
    quads = orgunit_quads(CTX, toy)
    assert {q.graph_name.value for q in quads} == {GRAPH}
    store = _store(quads)
    typed = {q.subject for q in store.quads_for_pattern(None, ox.NamedNode(_RDF_TYPE), None)}
    for node in typed:
        assert _objects(store, node, "provenance") == {"derived-from-data"}
        assert _objects(store, node, "sourceDocument") == {"toy.duckdb split 'train'"}
        assert len(_objects(store, node, "code")) == 1


def test_no_repeated_quads(toy: OrgAssignments) -> None:
    quads = orgunit_quads(CTX, toy)
    assert len(quads) == len(set(quads))


def test_row_order_does_not_change_the_graph() -> None:
    # metamorphic: the same rows in another order give the same quads in the same order
    shuffled = TOY_ROWS[:]
    random.Random(7).shuffle(shuffled)
    first = orgunit_quads(CTX, read_assignments(_toy_db(TOY_ROWS), CFG))
    second = orgunit_quads(CTX, read_assignments(_toy_db(shuffled), CFG))
    assert first == second


def test_duplicate_rows_do_not_change_the_graph() -> None:
    # metamorphic: repeating every row (more documents, same assignments) changes nothing
    once = orgunit_quads(CTX, read_assignments(_toy_db(TOY_ROWS), CFG))
    twice = orgunit_quads(CTX, read_assignments(_toy_db(TOY_ROWS * 2), CFG))
    assert once == twice


# --- the real training split (adjudication C13b, pinned counts) -----------------------------------


@pytest.fixture(scope="module")
def real() -> Iterator[ox.Store]:
    cfg = load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")
    db = ROOT / cfg.paths.duckdb_path
    if not db.exists():
        pytest.skip("data/salt.duckdb missing; run scripts/build_database.py")
    ctx = OrgContext(cfg.ontology.base_iri, cfg.orgunits.iri_segment, GRAPH, "real")
    with duckdb.connect(str(db), read_only=True) as con:
        yield _store(orgunit_quads(ctx, read_assignments(con, cfg.orgunits)))


def _count(store: ox.Store, pattern: str) -> int:
    q = f"PREFIX salt: <{BASE}> SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH ?g {{ {pattern} }} }}"
    return int(next(iter(store.query(q)))[0].value)


@pytest.mark.data
def test_orgunit_counts_pinned(real: ox.Store) -> None:
    nodes = {"SalesOrganization": 30, "SalesArea": 38, "SalesOffice": 29, "SalesGroup": 501}
    edges = {"assignedToSalesOffice": 505, "assignedToSalesArea": 104, "ofSalesOrganization": 38}
    assert {c: _count(real, f"?x a salt:{c}") for c in nodes} == nodes
    assert {e: _count(real, f"?x salt:{e} ?y") for e in edges} == edges


@pytest.mark.data
def test_shared_groups_keep_both_offices(real: ox.Store) -> None:
    for group in ("R09", "R53", "R57", "R73"):
        node = org_iri(CTX, "SalesGroup", group)
        offices = _objects(real, node, "assignedToSalesOffice")
        assert offices == {BASE + "org/SalesOffice/0010", BASE + "org/SalesOffice/0600"}
