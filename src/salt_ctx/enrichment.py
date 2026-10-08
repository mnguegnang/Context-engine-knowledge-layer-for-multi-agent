"""Semantic enrichment of the direct-mapping ontology (blueprint STAGE 2.4.2b to 2.4.2g).

Attaches SAP's business metadata to the classes and properties built in STAGE 2.4.1, and records
where every fact comes from. The rules, from the blueprint and its adjudications C1 to C10:

* **Properties** (the 31 per-table datatype properties, W3C Direct Mapping IRIs, C2): label,
  full definition, its Definition and Use sections, ABAP data element, ABAP type and SAP's label for
  it, and ``salt:sapFieldIRI``. The record is the one whose ``fieldName`` equals the column, in the
  table's own view (C1).
* **Classes**: SAP's view IRI; application component, area, software component and release state
  from SAP's release list; a subclass link to the component (2.4.2c); the object node type only for
  views with exactly 1 (C3).
* **Component hierarchy** (2.4.2c): 1 class per application component, subclass of its area. Names
  from SAP's release notes, with document and page (C10); no name triple where none is verified.
* **Reference views** (2.4.2d, C8): from the per-column business context, never from a field record;
  tier ``convention-based``.
* **Field kind** (C9): ``codeList`` only if the column has reference views and at most
  ``max_code_list_cardinality`` distinct values in the training split; tier ``derived-from-data``.
* **Provenance** (2.4.2b): every fact is written into the named graph of its tier, and its subject
  carries ``salt:provenance`` plus its source (repository and commit, or document, page and URL).
* **Omitted** (2.4.2f): anything without a source, such as ``objNodeTypeDesc``.

Nothing here is ever rendered into a prompt except by :func:`prompt_context`, which shows a field's
label, Definition and Use only (2.4.2c: no application metadata in prompts).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import pyoxigraph as ox

from salt_ctx.direct_mapping import (
    RDF_TYPE,
    RDFS,
    XSD,
    literal_property_iri,
    table_iri,
)
from salt_ctx.obkg import find_field, parse_definition

OWL_CLASS = ox.NamedNode("http://www.w3.org/2002/07/owl#Class")
RDFS_LABEL = ox.NamedNode(RDFS + "label")
RDFS_COMMENT = ox.NamedNode(RDFS + "comment")
RDFS_SUBCLASS_OF = ox.NamedNode(RDFS + "subClassOf")
XSD_INTEGER = ox.NamedNode(XSD + "integer")
XSD_BOOLEAN = ox.NamedNode(XSD + "boolean")

SAP_PRIMARY = "sap-primary"
CONVENTION = "convention-based"
DERIVED = "derived-from-data"


@dataclass(frozen=True)
class Provenance:
    """Where the facts of 1 source come from: tier, and repository and commit or document."""

    tier: str
    repo: str | None = None
    commit: str | None = None
    document: str | None = None
    page: int | None = None
    url: str | None = None


@dataclass(frozen=True)
class NamedSource:
    """A component or area name and the document it was read from (C10)."""

    name: str
    source: Provenance


@dataclass(frozen=True)
class Context:
    """Everything the builders need besides the metadata itself."""

    base: str
    graphs: Mapping[str, str]  # tier -> named graph IRI
    saltkg: Provenance
    sap: Provenance
    data: Provenance  # the training split, for derived-from-data facts
    ddic_url: str


def salt(ctx: Context, local: str) -> ox.NamedNode:
    """A vocabulary term in the project namespace, e.g. ``salt:provenance``."""
    return ox.NamedNode(ctx.base + local)


def component_iri(ctx: Context, code: str) -> ox.NamedNode:
    """Class IRI for an application component or area: ``SD-SLS`` -> ``salt:SDSLS`` (2.4.2c)."""
    return salt(ctx, code.replace("-", ""))


def _quad(ctx: Context, tier: str, s: Any, p: ox.NamedNode, o: Any) -> ox.Quad:
    if isinstance(o, ox.NamedNode | ox.BlankNode | ox.Literal):
        obj = o
    elif isinstance(o, bool):  # before int: bool is a subclass of int
        obj = ox.Literal(str(o).lower(), datatype=XSD_BOOLEAN)
    elif isinstance(o, int):
        obj = ox.Literal(str(o), datatype=XSD_INTEGER)
    else:
        obj = ox.Literal(str(o))
    return ox.Quad(s, p, obj, ox.NamedNode(ctx.graphs[tier]))


def provenance_quads(ctx: Context, subject: Any, prov: Provenance) -> list[ox.Quad]:
    """``salt:provenance`` and its source details for 1 subject, in the tier's graph."""
    quads = [_quad(ctx, prov.tier, subject, salt(ctx, "provenance"), prov.tier)]
    for pred, value in (
        ("sourceRepo", prov.repo),
        ("sourceCommit", prov.commit),
        ("sourceDocument", prov.document),
        ("sourcePage", prov.page),
    ):
        if value is not None:
            quads.append(_quad(ctx, prov.tier, subject, salt(ctx, pred), value))
    if prov.url:
        quads.append(_quad(ctx, prov.tier, subject, salt(ctx, "sourceUrl"), ox.NamedNode(prov.url)))
    return quads


# --- properties (C1, C2, C5) -------------------------------------------------------------------


def property_quads(
    ctx: Context,
    relation: str,
    column: str,
    field: Mapping[str, Any],
    ddic_types: Mapping[str, Mapping[str, str]],
) -> list[ox.Quad]:
    """SAP's description of 1 column, on its per-table property."""
    prop = literal_property_iri(ctx.base, relation, column)
    t = SAP_PRIMARY
    quads = [_quad(ctx, t, prop, salt(ctx, "sapFieldIRI"), ox.NamedNode(field["uri"]))]
    if field.get("fieldDescription"):
        quads.append(_quad(ctx, t, prop, RDFS_LABEL, field["fieldDescription"]))
    text = field.get("dataElementDescription") or ""
    if text:
        quads.append(_quad(ctx, t, prop, RDFS_COMMENT, text))
        parsed = parse_definition(text)
        if parsed.data_element:
            quads.append(_quad(ctx, t, prop, salt(ctx, "dataElement"), parsed.data_element))
        for section, pred in (("Definition", "definition"), ("Use", "usage")):
            if parsed.sections.get(section):
                quads.append(_quad(ctx, t, prop, salt(ctx, pred), parsed.sections[section]))
    abap = field.get("fieldType") or ""
    if abap:
        quads.append(_quad(ctx, t, prop, salt(ctx, "abapType"), abap))
        if abap in ddic_types:
            label = ddic_types[abap]["label"]
            quads.append(_quad(ctx, t, prop, salt(ctx, "ddicTypeLabel"), label))
            quads.append(
                _quad(ctx, t, prop, salt(ctx, "ddicTypeSource"), ox.NamedNode(ctx.ddic_url))
            )
    return quads + provenance_quads(ctx, prop, ctx.saltkg)


# --- classes (2.4.2c, C3) ----------------------------------------------------------------------


def class_quads(
    ctx: Context, relation: str, view: Mapping[str, Any], view_context: Mapping[str, Any]
) -> list[ox.Quad]:
    """SAP metadata of 1 table class: view IRI, components, object node type."""
    cls = table_iri(ctx.base, relation)
    component = view_context["applicationComponent"]
    t = SAP_PRIMARY
    quads = [
        _quad(ctx, t, cls, salt(ctx, "sapViewIRI"), ox.NamedNode(view["uri"])),
        _quad(ctx, t, cls, RDFS_SUBCLASS_OF, component_iri(ctx, component)),
        _quad(ctx, t, cls, salt(ctx, "applicationComponent"), component),
        _quad(ctx, t, cls, salt(ctx, "applicationArea"), view_context["applicationArea"]),
        _quad(ctx, t, cls, salt(ctx, "softwareComponent"), view_context["softwareComponent"]),
        _quad(ctx, t, cls, salt(ctx, "releaseState"), view_context["releaseState"]),
    ]
    quads += provenance_quads(ctx, cls, ctx.sap)
    nodes = view.get("objNodeTypes") or []
    if len(nodes) == 1:  # C3: the 1,954-entry lists of the address views are not classifications
        node = salt(ctx, nodes[0]["name"])
        quads.append(_quad(ctx, t, cls, salt(ctx, "objectNodeType"), node))
        if nodes[0].get("label"):
            quads.append(_quad(ctx, t, node, RDFS_LABEL, nodes[0]["label"]))
        quads += provenance_quads(ctx, node, ctx.saltkg)
    return quads


# --- component hierarchy (2.4.2c, C10) ---------------------------------------------------------


def component_hierarchy_quads(
    ctx: Context,
    view_contexts: Iterable[Mapping[str, Any]],
    names: Mapping[str, NamedSource],
) -> list[ox.Quad]:
    """1 class per application component, subclass of 1 class per application area.

    Codes come from SAP's release list (``ctx.sap``). A name is added only if ``names`` has one
    for that code, with its own document and page; otherwise no name triple at all (C10).
    Each quad is returned once, however many views share a component and however many sources
    state the same provenance (codes and names are both ``sap-primary``).
    """
    quads: list[ox.Quad] = []
    for vc in view_contexts:
        comp, area = vc["applicationComponent"], vc["applicationArea"]
        c, a = component_iri(ctx, comp), component_iri(ctx, area)
        quads += [
            _quad(ctx, SAP_PRIMARY, c, RDF_TYPE, OWL_CLASS),
            _quad(ctx, SAP_PRIMARY, c, RDFS_SUBCLASS_OF, a),
            _quad(ctx, SAP_PRIMARY, c, salt(ctx, "applicationComponent"), comp),
            _quad(ctx, SAP_PRIMARY, a, RDF_TYPE, OWL_CLASS),
            _quad(ctx, SAP_PRIMARY, a, salt(ctx, "applicationArea"), area),
        ]
        quads += provenance_quads(ctx, c, ctx.sap) + provenance_quads(ctx, a, ctx.sap)
        for node, code, pred in (
            (c, comp, "applicationComponentName"),
            (a, area, "applicationAreaName"),
        ):
            if code in names:
                named = names[code]
                tier = named.source.tier
                quads += [
                    _quad(ctx, tier, node, salt(ctx, pred), named.name),
                    _quad(ctx, tier, node, RDFS_LABEL, named.name),
                ]
                quads += provenance_quads(ctx, node, named.source)
    return list(dict.fromkeys(quads))


# --- reference views and field kind (2.4.2d, C8, C9) -------------------------------------------


def field_kind(
    entry: Mapping[str, Any] | None,
    column: str,
    no_reference: set[str],
    train_cardinality: Mapping[str, int],
    max_code_list_cardinality: int,
) -> str:
    """``codeList`` only if the column has reference views AND a short, closed value set (C9).

    A reference view says where the values are defined, not how many there are. SAP's release file
    carries no delivery class, so the second question is answered from the training split.
    """
    if column in no_reference:
        return "identifier"
    if not (entry and entry.get("referenceViews")):
        return "unclassified"
    n = train_cardinality.get(column)
    if n is None:
        return "unclassified"
    return "codeList" if n <= max_code_list_cardinality else "identifier"


def reference_view_quads(
    ctx: Context, relation: str, column: str, entry: Mapping[str, Any] | None
) -> list[ox.Quad]:
    """1 value-help node per reference view, ``convention-based``; kept on identifiers too."""
    prop = literal_property_iri(ctx.base, relation, column)
    t = CONVENTION
    refs = (entry or {}).get("referenceViews", [])
    quads = [_quad(ctx, t, prop, salt(ctx, "hasReferenceView"), bool(refs))]
    for i, ref in enumerate(refs):
        vh = ox.BlankNode(f"vh_{relation}_{column}_{i}")
        view = ox.NamedNode(f"http://schema.sap.com/cdsView/{ref['view']}")
        quads += [
            _quad(ctx, t, prop, salt(ctx, "valueHelp"), vh),
            _quad(ctx, t, vh, salt(ctx, "referenceView"), view),
            _quad(ctx, t, vh, salt(ctx, "role"), ref["role"]),
            _quad(ctx, t, vh, salt(ctx, "confidence"), CONVENTION),
            _quad(
                ctx,
                SAP_PRIMARY,
                view,
                salt(ctx, "applicationComponent"),
                ref["applicationComponent"],
            ),
            _quad(ctx, SAP_PRIMARY, view, salt(ctx, "releaseState"), ref["state"]),
        ]
        quads += provenance_quads(ctx, view, ctx.sap)
    return quads


def field_kind_quads(
    ctx: Context, relation: str, column: str, kind: str, cardinality: int | None
) -> list[ox.Quad]:
    """Field kind and the measured cardinality behind it, ``derived-from-data`` (C9)."""
    prop = literal_property_iri(ctx.base, relation, column)
    quads = [_quad(ctx, DERIVED, prop, salt(ctx, "fieldKind"), kind)]
    if cardinality is not None:
        quads.append(_quad(ctx, DERIVED, prop, salt(ctx, "trainCardinality"), cardinality))
    return quads + provenance_quads(ctx, prop, ctx.data)


# --- assembly ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class TableColumns:
    """1 ontology relation, its SAP view name, and its columns in table order."""

    relation: str
    view: str
    columns: tuple[str, ...]


def enrichment_quads(
    ctx: Context,
    obkg: dict[str, Any],
    business_context: Mapping[str, Any],
    rules: Mapping[str, Any],
    tables: Iterable[TableColumns],
    ddic_types: Mapping[str, Mapping[str, str]],
    names: Mapping[str, NamedSource],
    train_cardinality: Mapping[str, int],
) -> Iterator[ox.Quad]:
    """Every enrichment quad, for all tables. Duplicates are harmless: a store keeps 1 copy.

    ``train_cardinality`` is keyed by per-column name (``rules["columns"]``), as is the business
    context; ``rules["property_columns"]`` maps a renamed per-table column to that name.
    """
    tables = list(tables)
    views = business_context["views"]
    columns = business_context["columns"]
    no_reference = set(rules["no_reference"])
    limit = int(rules["max_code_list_cardinality"])
    renamed: Mapping[str, str] = rules.get("property_columns", {})
    yield from component_hierarchy_quads(ctx, (views[t.view] for t in tables), names)
    for t in tables:
        yield from class_quads(ctx, t.relation, obkg[t.view], views[t.view])
        for col in t.columns:
            field = find_field(obkg, t.view, col)
            yield from property_quads(ctx, t.relation, col, field, ddic_types)
            key = renamed.get(f"{t.relation}.{col}", col)
            entry = columns.get(key)
            kind = field_kind(entry, key, no_reference, train_cardinality, limit)
            yield from reference_view_quads(ctx, t.relation, col, entry)
            yield from field_kind_quads(ctx, t.relation, col, kind, train_cardinality.get(key))


def prompt_context(store: ox.Store, ctx: Context, relation: str, column: str) -> str:
    """The text a prompt may show about 1 field: label, Definition and Use. Nothing else.

    Application components and areas are constant per view and carry no information about a row;
    blueprint 2.4.2c forbids them in prompts, and this function is the only prompt path.
    """
    prop = literal_property_iri(ctx.base, relation, column)
    graph = ox.NamedNode(ctx.graphs[SAP_PRIMARY])

    def first(pred: ox.NamedNode) -> str | None:
        for q in store.quads_for_pattern(prop, pred, None, graph):
            if isinstance(q.object, ox.Literal):
                return str(q.object.value)
        return None

    parts = [f"Field: {first(RDFS_LABEL) or column}"]
    for label, pred in (("Definition", "definition"), ("Use", "usage")):
        text = first(salt(ctx, pred))
        if text:
            parts.append(f"{label}: {text}")
    return "\n".join(parts)
