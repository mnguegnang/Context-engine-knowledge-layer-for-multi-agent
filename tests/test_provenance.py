"""Tests for salt_ctx.enrichment and the enriched ontology (blueprint STAGE 2.4.2b-g, C9, C10).

The first block is the blueprint's mandatory provenance test (2.4.2g), run on the built file
``ontology/salt_enriched.trig``, updated for C10 (names are ``sap-primary`` with document and page)
and C9 (field kind is ``derived-from-data``). The blueprint wrote it for rdflib; this project uses
pyoxigraph, so ``graph.objects(s, p)`` becomes :func:`objects`, reading all named graphs.
The second block tests each builder on small hand-made inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyoxigraph as ox
import pytest

from salt_ctx.config import load_config, read_yaml_mapping
from salt_ctx.direct_mapping import literal_property_iri, table_iri
from salt_ctx.enrichment import (
    CONVENTION,
    DERIVED,
    SAP_PRIMARY,
    Context,
    NamedSource,
    Provenance,
    TableColumns,
    class_quads,
    component_hierarchy_quads,
    enrichment_quads,
    field_kind,
    field_kind_quads,
    prompt_context,
    property_quads,
    reference_view_quads,
)
from salt_ctx.obkg import integrity_check, read_obkg

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://example.org/salt/"
SALT = BASE
SUBCLASS = ox.NamedNode("http://www.w3.org/2000/01/rdf-schema#subClassOf")

NAME_PREDS = {"applicationComponentName", "applicationAreaName"}
SAP_PRIMARY_PREDS = {"applicationComponent", "applicationArea", "softwareComponent", "releaseState"}
BANNED_IN_PROMPTS = ("SD-SLS", "LO-MD-BP", "BC-SRV-ADR", "applicationComponent", "applicationArea")


def objects(store: ox.Store, s: Any, p: str) -> set[str]:
    """Values of ``s p ?o`` in any named graph, as plain strings."""
    return {q.object.value for q in store.quads_for_pattern(s, ox.NamedNode(SALT + p), None, None)}


def subjects(store: ox.Store, p: str) -> set[Any]:
    return {q.subject for q in store.quads_for_pattern(None, ox.NamedNode(SALT + p), None, None)}


# --- the built file (2.4.2g) --------------------------------------------------------------------


@pytest.fixture(scope="module")
def built() -> tuple[ox.Store, Context]:
    cfg = load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")
    path = ROOT / cfg.obkg.enriched_ontology
    if not path.exists():
        pytest.skip("run scripts/build_enrichment.py first")
    store = ox.Store()
    store.load(path=str(path), format=ox.RdfFormat.TRIG)
    ctx = Context(
        base=cfg.ontology.base_iri,
        graphs={str(k): v for k, v in cfg.obkg.provenance_graphs.items()},
        saltkg=Provenance(SAP_PRIMARY),
        sap=Provenance(SAP_PRIMARY),
        data=Provenance(DERIVED),
        ddic_url="",
    )
    return store, ctx


@pytest.fixture(scope="module")
def graph(built: tuple[ox.Store, Context]) -> ox.Store:
    return built[0]


@pytest.fixture(scope="module")
def rendered_prompts(built: tuple[ox.Store, Context]) -> list[str]:
    """The prompt text of every enriched property, as the Decider would receive it."""
    store, ctx = built
    out = []
    for prop in subjects(store, "sapFieldIRI"):
        relation, column = prop.value[len(BASE) :].split("#")
        out.append(prompt_context(store, ctx, relation, column))
    return out


def test_every_provenance_bearing_triple_is_labelled(graph: ox.Store) -> None:
    """No sourced literal may enter the graph without its tier (all sap-primary since C10)."""
    n = 0
    for pred in SAP_PRIMARY_PREDS | NAME_PREDS:
        for subj in subjects(graph, pred):
            n += 1
            prov = objects(graph, subj, "provenance")
            assert prov, f"{subj} has {pred} but no salt:provenance"
            assert SAP_PRIMARY in prov, f"{subj}/{pred}: expected sap-primary, got {prov}"
    assert n > 0, "no provenance-bearing triple found: the test would pass vacuously"


def test_names_carry_document_and_page(graph: ox.Store) -> None:
    """C10: a name attributed to a document carries its title and page."""
    names = [s for p in NAME_PREDS for s in subjects(graph, p)]
    assert len(names) == 6
    for subj in names:
        assert objects(graph, subj, "sourceDocument"), f"{subj} lacks salt:sourceDocument"
        assert objects(graph, subj, "sourcePage"), f"{subj} lacks salt:sourcePage"


def test_value_help_is_marked_convention_based(graph: ox.Store) -> None:
    nodes = subjects(graph, "referenceView")
    assert nodes
    for vh in nodes:
        assert CONVENTION in objects(graph, vh, "confidence")


def test_field_kind_is_derived_from_data(graph: ox.Store) -> None:
    """C9: the field kind is measured, so its subject carries the derived-from-data tier."""
    subj = subjects(graph, "fieldKind")
    assert len(subj) == 31
    for s in subj:
        assert DERIVED in objects(graph, s, "provenance")


def test_application_area_never_reaches_a_prompt(rendered_prompts: list[str]) -> None:
    """Zero-variance features must not be paid for on 12,000 calls."""
    assert len(rendered_prompts) == 31
    for p in rendered_prompts:
        for banned in BANNED_IN_PROMPTS:
            assert banned not in p, f"application metadata leaked into a prompt: {banned}"


def test_objnodetypedesc_absent(graph: ox.Store) -> None:
    assert not subjects(graph, "objNodeTypeDesc"), "objNodeTypeDesc has no source"


@pytest.mark.data
def test_enrichment_is_purely_additive() -> None:
    """6,955 values, 0 mismatches (2.4.2a); also in test_obkg.py, required here by 2.4.2g."""
    cfg = load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")
    ob = cfg.obkg
    paths = [ROOT / ob.original_file, ROOT / ob.enriched_dir / ob.enriched_json]
    if not all(p.exists() for p in paths):
        pytest.skip("SALT-KG files missing")
    result = integrity_check(read_obkg(paths[0]), read_obkg(paths[1]))
    assert (result.compared, result.mismatches) == (6955, ())


def test_every_fact_sits_in_the_graph_of_its_tier(built: tuple[ox.Store, Context]) -> None:
    """The graph name must agree with salt:provenance / salt:confidence (2.4.2b)."""
    store, ctx = built
    for tier, iri in ctx.graphs.items():
        g = ox.NamedNode(iri)
        for q in store.quads_for_pattern(None, ox.NamedNode(SALT + "provenance"), None, g):
            assert q.object.value == tier
    for pred, tier in (("referenceView", CONVENTION), ("fieldKind", DERIVED)):
        for q in store.quads_for_pattern(None, ox.NamedNode(SALT + pred), None, None):
            assert q.graph_name == ox.NamedNode(ctx.graphs[tier]), pred


def test_built_file_matches_the_decisions(graph: ox.Store) -> None:
    """31 properties (C2); object node type on 3 classes (C3); SD-SLS under SD (2.4.2c);
    BC named "Basis Components" (C10); 18 code lists and 13 identifiers (C9)."""
    assert len(subjects(graph, "sapFieldIRI")) == 31
    assert {s.value for s in subjects(graph, "objectNodeType")} == {
        BASE + "I_SalesDocument",
        BASE + "I_SalesDocumentItem",
        BASE + "I_Customer",
    }
    sd_sls = ox.Quad(
        ox.NamedNode(BASE + "SDSLS"),
        SUBCLASS,
        ox.NamedNode(BASE + "SD"),
        ox.NamedNode("urn:salt:sap-primary"),
    )
    assert sd_sls in graph
    assert objects(graph, ox.NamedNode(BASE + "BC"), "applicationAreaName") == {"Basis Components"}
    kind = ox.NamedNode(SALT + "fieldKind")
    kinds = [q.object.value for q in graph.quads_for_pattern(None, kind, None, None)]
    assert (kinds.count("codeList"), kinds.count("identifier"), len(kinds)) == (18, 13, 31)
    for col, expected in (
        ("I_SalesDocument#SALESDOCUMENT", "identifier"),
        ("I_SalesDocumentItem#PRODUCT", "identifier"),
        ("I_SalesDocumentItem#SOLDTOPARTY", "identifier"),
        ("I_SalesDocument#SALESGROUP", "codeList"),
    ):
        assert objects(graph, ox.NamedNode(BASE + col), "fieldKind") == {expected}, col
    # identifiers keep their reference views (C9 part 1): I_Product still resolves a product
    product = ox.NamedNode(BASE + "I_SalesDocumentItem#PRODUCT")
    assert objects(graph, product, "hasReferenceView") == {"true"}


def test_cardinality_split_is_train() -> None:
    """Leakage guard (C9): the predicate that scopes evaluation never reads the test split."""
    rules = read_yaml_mapping(ROOT / "config" / "business_context.yaml")
    assert rules["cardinality_split"] == "train"


# --- the builders, on hand-made inputs ----------------------------------------------------------

CTX = Context(
    base=BASE,
    graphs={SAP_PRIMARY: "urn:t:sap", CONVENTION: "urn:t:conv", DERIVED: "urn:t:data"},
    saltkg=Provenance(SAP_PRIMARY, repo="r/kg", commit="c1"),
    sap=Provenance(SAP_PRIMARY, repo="r/sap", commit="c2"),
    data=Provenance(DERIVED, document="db split 'train'"),
    ddic_url="https://ddic.example",
)
DOC = Provenance(SAP_PRIMARY, document="SD Release Notes", page=1, url="https://doc.example")
NAMES = {
    "SD": NamedSource("Sales and Distribution", DOC),
    "SD-SLS": NamedSource("Sales", DOC),
    "BC-SRV-ADR": NamedSource("Address", DOC),
}
DDIC = {"abap.char": {"ddic": "CHAR", "label": "String"}}
DEF = "# VKGRP  ### Definition  A group of sales people.  ### Use  By using sales groups you can."
FIELD = {
    "uri": "http://schema.sap.com/f/SALESGROUP",
    "fieldName": "SALESGROUP",
    "fieldDescription": "Sales Group",
    "dataElementDescription": DEF,
    "fieldType": "abap.char",
}
VIEW_CTX: dict[str, Any] = {
    "applicationComponent": "SD-SLS",
    "applicationComponentName": "Sales",
    "applicationArea": "SD",
    "applicationAreaName": "Sales and Distribution",
    "softwareComponent": "S4CORE",
    "releaseState": "released",
}
NO_NODES: dict[str, Any] = {"uri": "http://v", "objNodeTypes": []}
REF = {"role": "master", "view": "I_A", "applicationComponent": "X-Y", "state": "released"}


def _store(quads: list[ox.Quad]) -> ox.Store:
    s = ox.Store()
    s.extend(quads)
    return s


def test_property_quads_split_definition_and_type() -> None:
    s = _store(property_quads(CTX, "I_SalesDocument", "SALESGROUP", FIELD, DDIC))
    p = literal_property_iri(BASE, "I_SalesDocument", "SALESGROUP")
    assert objects(s, p, "definition") == {"A group of sales people."}
    assert objects(s, p, "usage") == {"By using sales groups you can."}
    assert objects(s, p, "dataElement") == {"VKGRP"}
    assert objects(s, p, "ddicTypeLabel") == {"String"}
    assert objects(s, p, "sapFieldIRI") == {FIELD["uri"]}
    assert objects(s, p, "provenance") == {SAP_PRIMARY}
    assert objects(s, p, "sourceCommit") == {"c1"}
    assert {q.graph_name.value for q in s} == {"urn:t:sap"}


def test_property_quads_omit_what_is_empty() -> None:
    """2.4.2f: an empty description or an unknown type gives no triple, not a placeholder."""
    field = {**FIELD, "dataElementDescription": "", "fieldType": "abap.xyz"}
    s = _store(property_quads(CTX, "T", "C", field, DDIC))
    p = literal_property_iri(BASE, "T", "C")
    for pred in ("definition", "usage", "dataElement", "ddicTypeLabel", "ddicTypeSource"):
        assert not objects(s, p, pred), pred
    assert objects(s, p, "abapType") == {"abap.xyz"}


@pytest.mark.parametrize(("nodes", "expected"), [(1, 1), (2, 0), (0, 0)])
def test_object_node_type_only_when_exactly_one(nodes: int, expected: int) -> None:
    """C3: the address views list 1,954 object node types; that is not a classification."""
    types = [{"name": f"N{i}", "label": "x"} for i in range(nodes)]
    s = _store(class_quads(CTX, "T", {"uri": "http://v", "objNodeTypes": types}, VIEW_CTX))
    assert len(objects(s, table_iri(BASE, "T"), "objectNodeType")) == expected


def test_class_is_subclass_of_its_component() -> None:
    s = _store(class_quads(CTX, "T", NO_NODES, VIEW_CTX))
    cls = table_iri(BASE, "T")
    parents = [q.object.value for q in s.quads_for_pattern(cls, SUBCLASS, None, None)]
    assert parents == [BASE + "SDSLS"]


def test_component_hierarchy() -> None:
    """Component under area, each once; names only where a source gives one (C10)."""
    bc = {**VIEW_CTX, "applicationComponent": "BC-SRV-ADR", "applicationArea": "BC"}
    quads = component_hierarchy_quads(CTX, [VIEW_CTX, VIEW_CTX, bc], NAMES)
    assert len(quads) == len(set(quads)), "a component seen twice must be emitted once"
    s = _store(quads)
    pairs = {
        (q.subject.value, q.object.value) for q in s.quads_for_pattern(None, SUBCLASS, None, None)
    }
    assert pairs == {(BASE + "SDSLS", BASE + "SD"), (BASE + "BCSRVADR", BASE + "BC")}
    sd, bc_area = ox.NamedNode(BASE + "SD"), ox.NamedNode(BASE + "BC")
    assert objects(s, sd, "applicationAreaName") == {"Sales and Distribution"}
    assert objects(s, sd, "sourceDocument") == {"SD Release Notes"}
    assert objects(s, sd, "sourcePage") == {"1"}
    assert objects(s, sd, "sourceUrl") == {"https://doc.example"}
    assert objects(s, sd, "sourceCommit") == {"c2"}  # the code itself comes from SAP's release list
    assert not objects(
        s, bc_area, "applicationAreaName"
    )  # no source here: no triple, no placeholder
    assert not objects(s, bc_area, "sourceDocument")
    assert objects(s, bc_area, "applicationArea") == {"BC"}
    # a named component under an unnamed area keeps its own name
    assert objects(s, ox.NamedNode(BASE + "BCSRVADR"), "applicationComponentName") == {"Address"}
    # names sit in the graph of their source's tier (sap-primary since C10)
    name_preds = [ox.NamedNode(SALT + p) for p in NAME_PREDS]
    graphs = {
        q.graph_name.value for p in name_preds for q in s.quads_for_pattern(None, p, None, None)
    }
    assert graphs == {"urn:t:sap"}


CARD = {"SALESGROUP": 543, "PRODUCT": 164358, "LIMIT": 2000}


@pytest.mark.parametrize(
    ("entry", "column", "kind"),
    [
        ({"referenceViews": [REF]}, "SALESGROUP", "codeList"),
        ({"referenceViews": [REF]}, "LIMIT", "codeList"),  # at the limit: still a code list
        ({"referenceViews": [REF]}, "PRODUCT", "identifier"),  # C9: reference view, too many values
        ({"referenceViews": [REF]}, "UNMEASURED", "unclassified"),
        ({"referenceViews": [REF]}, "CREATIONDATE", "identifier"),  # no_reference wins
        ({"referenceViews": []}, "SALESGROUP", "unclassified"),
        (None, "SALESGROUP", "unclassified"),
        (None, "CREATIONDATE", "identifier"),
    ],
)
def test_field_kind(entry: Any, column: str, kind: str) -> None:
    assert field_kind(entry, column, {"CREATIONDATE"}, CARD, 2000) == kind


def test_reference_view_nodes() -> None:
    refs = [REF, {**REF, "role": "text", "view": "I_ATEXT"}]
    s = _store(reference_view_quads(CTX, "T", "C", {"referenceViews": refs}))
    p = literal_property_iri(BASE, "T", "C")
    vh = ox.NamedNode(SALT + "valueHelp")
    nodes = {q.object for q in s.quads_for_pattern(p, vh, None, None)}
    assert len(nodes) == 2
    assert {next(iter(objects(s, n, "role"))) for n in nodes} == {"master", "text"}
    assert all(objects(s, n, "confidence") == {CONVENTION} for n in nodes)
    assert objects(s, p, "hasReferenceView") == {"true"}
    view = ox.NamedNode("http://schema.sap.com/cdsView/I_A")
    assert objects(s, view, "provenance") == {SAP_PRIMARY}


def test_no_reference_views_is_stated_false() -> None:
    s = _store(reference_view_quads(CTX, "T", "C", None))
    assert objects(s, literal_property_iri(BASE, "T", "C"), "hasReferenceView") == {"false"}


def test_field_kind_quads() -> None:
    s = _store(field_kind_quads(CTX, "T", "C", "codeList", 543))
    p = literal_property_iri(BASE, "T", "C")
    assert objects(s, p, "fieldKind") == {"codeList"}
    assert objects(s, p, "trainCardinality") == {"543"}
    assert objects(s, p, "provenance") == {DERIVED}
    assert {q.graph_name.value for q in s} == {"urn:t:data"}
    none = _store(field_kind_quads(CTX, "T", "C", "identifier", None))
    assert not objects(none, p, "trainCardinality")


def test_enrichment_uses_the_renamed_column_entry() -> None:
    """The item table's INCOTERMSCLASSIFICATION is ITEMINCOTERMSCLASSIFICATION in the join."""
    obkg = {"V": {**NO_NODES, "fields": [{**FIELD, "fieldName": "INC"}]}}
    business = {"views": {"V": VIEW_CTX}, "columns": {"ITEMINC": {"referenceViews": [REF]}}}
    rules = {
        "no_reference": [],
        "property_columns": {"T.INC": "ITEMINC"},
        "max_code_list_cardinality": 2000,
    }
    tables = [TableColumns("T", "V", ("INC",))]
    quads = enrichment_quads(CTX, obkg, business, rules, tables, DDIC, NAMES, {"ITEMINC": 14})
    s = _store(list(quads))
    p = literal_property_iri(BASE, "T", "INC")
    assert objects(s, p, "fieldKind") == {"codeList"}
    assert objects(s, p, "trainCardinality") == {"14"}


def test_prompt_context_shows_label_definition_use_only() -> None:
    quads = property_quads(CTX, "T", "SALESGROUP", FIELD, DDIC)
    quads += class_quads(CTX, "T", NO_NODES, VIEW_CTX)
    quads += component_hierarchy_quads(CTX, [VIEW_CTX], NAMES)
    text = prompt_context(_store(quads), CTX, "T", "SALESGROUP")
    assert text == (
        "Field: Sales Group\n"
        "Definition: A group of sales people.\n"
        "Use: By using sales groups you can."
    )


def test_prompt_context_falls_back_to_the_column_name() -> None:
    assert prompt_context(ox.Store(), CTX, "T", "C") == "Field: C"
