"""Tests for salt_ctx.axioms: the OWL axiom file (STAGE 2.4.3, "2.4.3 ADJUDICATION" parts 1-2)."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import owlrl
import pyoxigraph as ox
import pytest
import rdflib
from pydantic import ValidationError
from rdflib.compare import isomorphic
from rdflib.namespace import OWL, RDF, RDFS

from salt_ctx.axioms import AxiomContext, axiom_triples, property_iri, restriction_triples
from salt_ctx.config import AxiomRules, PropertyRef, load_config, read_yaml_mapping

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://example.org/salt/"
SALT = rdflib.Namespace(BASE)
REF_DOC = BASE + "I_SalesDocumentItem#ref-SALESDOCUMENT"
CTX = AxiomContext(BASE)
EXPECTED = ROOT / "tests" / "fixtures" / "salt_axioms_expected.ttl"
SOURCED = {
    "hasItem",
    "SalesOrganization",
    "SalesArea",
    "SalesOffice",
    "SalesGroup",
    "assignedToSalesOffice",
    "assignedToSalesArea",
    "ofSalesOrganization",
}


@pytest.fixture(scope="module")
def raw_rules() -> dict[str, Any]:
    return read_yaml_mapping(ROOT / "config" / "axioms.yaml")


@pytest.fixture(scope="module")
def rules(raw_rules: dict[str, Any]) -> AxiomRules:
    return AxiomRules.model_validate(raw_rules)


def _graph(triples: list[ox.Triple]) -> rdflib.Graph:
    """The triples as an rdflib graph, through Turtle (rdflib can compare and reason)."""
    text = ox.serialize(triples, format=ox.RdfFormat.TURTLE).decode()
    return rdflib.Graph().parse(data=text, format="turtle")


@pytest.fixture(scope="module")
def axioms(rules: AxiomRules) -> rdflib.Graph:
    return _graph(axiom_triples(CTX, rules))


# --- the pinned content (Q-B) --------------------------------------------------------------------


def test_axiom_file_is_exactly_the_specified_triple_set(axioms: rdflib.Graph) -> None:
    expected = rdflib.Graph().parse(EXPECTED, format="turtle")
    assert len(axioms) == len(expected) == 78
    assert isomorphic(axioms, expected)


def test_written_file_matches_the_builder(axioms: rdflib.Graph) -> None:
    path = ROOT / "ontology" / "salt_axioms.ttl"
    if not path.exists():
        pytest.skip("ontology/salt_axioms.ttl missing; run scripts/build_axioms.py")
    assert isomorphic(rdflib.Graph().parse(path, format="turtle"), axioms)


def test_restriction_is_a_blank_node_with_4_triples(rules: AxiomRules) -> None:
    triples = restriction_triples(CTX, rules)
    node = triples[0].object
    assert isinstance(node, ox.BlankNode)
    assert triples[0].subject == ox.NamedNode(BASE + "SalesArea")
    assert sum(1 for t in triples if t.subject == node) == 4
    g = _graph(triples)
    (r,) = g.subjects(RDF.type, OWL.Restriction)
    assert g.value(r, OWL.onProperty) == SALT.ofSalesOrganization
    assert g.value(r, OWL.onClass) == SALT.SalesOrganization
    card = g.value(r, OWL.qualifiedCardinality)
    assert isinstance(card, rdflib.Literal)
    assert card.toPython() == 1
    assert card.datatype == rdflib.XSD.nonNegativeInteger


def test_build_is_byte_for_byte_reproducible(rules: AxiomRules) -> None:
    # the restriction's blank node has a fixed label, so 2 builds give the same file and SHA-256
    def text() -> bytes:
        return ox.serialize(axiom_triples(CTX, rules), format=ox.RdfFormat.TURTLE)

    assert text() == text()
    assert b"_:SalesArea_ofSalesOrganization" in text()


def test_property_without_column_or_reference_is_refused() -> None:
    # PropertyRef's validator blocks this; model_construct skips validation to reach the guard
    ref = PropertyRef.model_construct(relation="R", column=None, reference=None)
    with pytest.raises(ValueError, match="R: property has neither column nor reference"):
        property_iri(CTX, ref)


def test_no_repeated_triples(rules: AxiomRules) -> None:
    triples = axiom_triples(CTX, rules)
    assert len(triples) == len(set(triples))


# --- C12: inverse, no alias ----------------------------------------------------------------------


def test_no_alias_for_direct_mapping_properties(axioms: rdflib.Graph) -> None:
    assert not list(axioms.triples((None, OWL.equivalentProperty, None)))
    assert SALT.belongsToDocument not in set(axioms.all_nodes())
    assert axioms.value(SALT.hasItem, OWL.inverseOf) == rdflib.URIRef(REF_DOC)


def test_no_query_template_uses_has_item_or_within_org_unit() -> None:
    # pyoxigraph does no OWL reasoning: such a query would return 0 rows without an error
    for path in (ROOT / "queries").rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert "hasItem" not in text and "withinOrgUnit" not in text, path


def _inverse_agrees(axioms: rdflib.Graph, links: list[tuple[str, str]]) -> None:
    """owlrl's hasItem closure equals pyoxigraph's ^ref-SALESDOCUMENT answer on the same links."""
    data = rdflib.Graph()
    for item, doc in links:
        data.add((rdflib.URIRef(item), rdflib.URIRef(REF_DOC), rdflib.URIRef(doc)))
    closure = data + axioms
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(closure)
    derived = {(str(d), str(i)) for d, i in closure.subject_objects(SALT.hasItem)}

    store = ox.Store()
    for item, doc in links:
        store.add(ox.Quad(ox.NamedNode(item), ox.NamedNode(REF_DOC), ox.NamedNode(doc)))
    q = f"SELECT ?d ?i WHERE {{ ?d ^<{REF_DOC}> ?i }}"
    rows = store.query(q)
    answered = {(r["d"].value, r["i"].value) for r in rows}  # type: ignore[union-attr]
    assert derived == answered == {(d, i) for i, d in links}


def test_has_item_inverse_matches_sparql_inverse_path_toy(axioms: rdflib.Graph) -> None:
    links = [(BASE + f"item/{n}", BASE + f"doc/{n // 3}") for n in range(9)]
    _inverse_agrees(axioms, links)


@pytest.fixture(scope="module")
def item_store() -> Iterator[ox.Store]:
    path = ROOT / "data" / "oxigraph"
    if not path.exists():
        pytest.skip("data/oxigraph missing; run scripts/build_direct_mapping.py")
    yield ox.Store.read_only(str(path))


@pytest.mark.data
def test_has_item_inverse_matches_sparql_inverse_path(
    axioms: rdflib.Graph, item_store: ox.Store
) -> None:
    q = f"SELECT ?i ?d WHERE {{ ?i <{REF_DOC}> ?d }} LIMIT 1000"
    links = [(r["i"].value, r["d"].value) for r in item_store.query(q)]  # type: ignore[union-attr]
    assert len(links) == 1000
    _inverse_agrees(axioms, links)


# --- C13b: simple properties, containment --------------------------------------------------------


def _non_simple_restricted(g: rdflib.Graph) -> set[rdflib.term.Node]:
    """Properties under a functional or cardinality axiom that are not simple (OWL 2, 11.1-11.2).

    A property is not simple if it, or any property below it (rdfs:subPropertyOf, any depth), is
    transitive or defined by a property chain.
    """
    restricted = set(g.subjects(RDF.type, OWL.FunctionalProperty))
    for card in (
        OWL.qualifiedCardinality,
        OWL.maxQualifiedCardinality,
        OWL.minQualifiedCardinality,
    ):
        for r in g.subjects(card, None):
            restricted |= set(g.objects(r, OWL.onProperty))
    composite = set(g.subjects(RDF.type, OWL.TransitiveProperty))
    composite |= set(g.subjects(OWL.propertyChainAxiom, None))
    bad = set()
    for p in restricted:
        below = set(g.transitive_subjects(RDFS.subPropertyOf, p))  # includes p itself
        if below & composite:
            bad.add(p)
    return bad


def test_restricted_properties_are_simple(axioms: rdflib.Graph) -> None:
    assert _non_simple_restricted(axioms) == set()
    assert (SALT.withinOrgUnit, RDF.type, OWL.TransitiveProperty) in axioms


def test_simplicity_check_catches_a_transitive_sub_property(axioms: rdflib.Graph) -> None:
    # the check must itself fail on the PI's trap: a transitive property under a restricted one
    g = rdflib.Graph() + axioms
    g.add((SALT.inner, RDFS.subPropertyOf, SALT.ofSalesOrganization))
    g.add((SALT.inner, RDF.type, OWL.TransitiveProperty))
    assert _non_simple_restricted(g) == {SALT.ofSalesOrganization}


def test_functional_targets_are_direct_mapping_properties(axioms: rdflib.Graph) -> None:
    direct = rdflib.Graph().parse(ROOT / "ontology" / "salt_direct.ttl", format="turtle")
    declared = set(direct.subjects(RDF.type, OWL.DatatypeProperty))
    declared |= set(direct.subjects(RDF.type, OWL.ObjectProperty))
    functional = set(axioms.subjects(RDF.type, OWL.FunctionalProperty)) - {SALT.code}
    assert len(functional) == 9
    assert functional <= declared


def test_sourced_axiom_subjects_carry_tier_and_source(axioms: rdflib.Graph) -> None:
    with_tier = set(axioms.subjects(SALT.provenance, None))
    assert with_tier == {SALT[name] for name in SOURCED}
    for s in with_tier:
        assert list(axioms.objects(s, SALT.provenance)) == [rdflib.Literal("sap-primary")]
        assert len(list(axioms.objects(s, SALT.sourceDocument))) == 1
        assert len(list(axioms.objects(s, SALT.sourceUrl))) == 1
    assert axioms.value(SALT.hasItem, SALT.sourcePage) == rdflib.Literal(2)


@pytest.mark.data
def test_orgunit_graph_uses_only_declared_terms(axioms: rdflib.Graph) -> None:
    path = ROOT / "ontology" / "salt_orgunits.trig"
    if not path.exists():
        pytest.skip("ontology/salt_orgunits.trig missing; run scripts/build_orgunits.py")
    org = rdflib.Dataset()
    org.parse(path, format="trig")
    classes = {o for _, _, o, _ in org.quads((None, RDF.type, None, None))}
    links = {
        p for _, p, o, _ in org.quads((None, None, None, None)) if isinstance(o, rdflib.URIRef)
    }
    links -= {RDF.type}
    assert classes <= set(axioms.subjects(RDF.type, OWL.Class))
    assert links == {SALT.assignedToSalesOffice, SALT.assignedToSalesArea, SALT.ofSalesOrganization}
    for p in links:
        assert (p, RDFS.subPropertyOf, SALT.withinOrgUnit) in axioms


@pytest.mark.data
def test_explicit_path_equals_reasoned_containment(axioms: rdflib.Graph) -> None:
    # pyoxigraph ignores subPropertyOf and transitivity, so templates spell out the path (C13b)
    path = ROOT / "ontology" / "salt_orgunits.trig"
    if not path.exists():
        pytest.skip("ontology/salt_orgunits.trig missing; run scripts/build_orgunits.py")
    store = ox.Store()
    store.load(path=str(path), format=ox.RdfFormat.TRIG)
    edges = "(salt:assignedToSalesOffice|salt:assignedToSalesArea|salt:ofSalesOrganization)+"
    q = f"PREFIX salt: <{BASE}> SELECT ?x ?y WHERE {{ GRAPH ?g {{ ?x {edges} ?y }} }}"
    explicit = {(r["x"].value, r["y"].value) for r in store.query(q)}  # type: ignore[union-attr]
    implicit = (
        f"PREFIX salt: <{BASE}> SELECT ?x ?y WHERE {{ GRAPH ?g {{ ?x salt:withinOrgUnit+ ?y }} }}"
    )
    assert list(store.query(implicit)) == []  # type: ignore[arg-type]

    g = rdflib.Graph() + axioms
    for s, p, o, _ in rdflib.Dataset().parse(path, format="trig").quads((None, None, None, None)):
        g.add((s, p, o))
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(g)
    reasoned = {(str(x), str(y)) for x, y in g.subject_objects(SALT.withinOrgUnit) if x != y}
    assert explicit == reasoned
    assert len(explicit) > 505  # more than the direct group -> office links


# --- the rules file ------------------------------------------------------------------------------


def test_rules_refuse_an_unknown_source(raw_rules: dict[str, Any]) -> None:
    broken = {**raw_rules, "has_item": {**raw_rules["has_item"], "source": "nowhere"}}
    with pytest.raises(ValidationError, match="unknown sources"):
        AxiomRules.model_validate(broken)


def test_rules_refuse_a_restriction_on_a_non_edge(raw_rules: dict[str, Any]) -> None:
    broken = {**raw_rules, "restriction": {**raw_rules["restriction"], "property": "code"}}
    with pytest.raises(ValidationError, match="not an org edge"):
        AxiomRules.model_validate(broken)


def test_property_ref_needs_exactly_one_kind() -> None:
    for bad in ({"relation": "R"}, {"relation": "R", "column": "A", "reference": ["A"]}):
        with pytest.raises(ValidationError, match="exactly 1"):
            PropertyRef.model_validate(bad)


def test_rules_refuse_any_tier_but_sap_primary(raw_rules: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AxiomRules.model_validate({**raw_rules, "tier": "derived-from-data"})


def test_order_of_rules_does_not_change_the_graph(raw_rules: dict[str, Any]) -> None:
    # metamorphic: the functional list and the 2 dictionaries in another order give the same graph
    shuffled = dict(raw_rules)
    functional = list(raw_rules["functional"])
    random.Random(3).shuffle(functional)
    shuffled["functional"] = functional
    for key in ("org_classes", "org_edges"):
        items = list(raw_rules[key].items())
        random.Random(5).shuffle(items)
        shuffled[key] = dict(items)
    a = _graph(axiom_triples(CTX, AxiomRules.model_validate(raw_rules)))
    b = _graph(axiom_triples(CTX, AxiomRules.model_validate(shuffled)))
    assert isomorphic(a, b)


def test_config_points_at_the_rules_and_output() -> None:
    cfg = load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")
    assert cfg.axioms.rules_file == Path("config/axioms.yaml")
    assert cfg.axioms.output == Path("ontology/salt_axioms.ttl")
