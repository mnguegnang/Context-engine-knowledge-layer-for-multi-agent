"""OWL axioms of the SALT ontology (blueprint STAGE 2.4.3, "2.4.3 ADJUDICATION" parts 1 and 2).

The content is fixed by the binding clarification Q-B (78 triples); ``config/axioms.yaml`` holds
it as data with sources. In 6 blocks:

* **Ontology header:** ``salt:axioms a owl:Ontology ; owl:imports salt:direct``.
* **C12, inverse:** ``salt:hasItem owl:inverseOf`` the direct-mapping item -> header property. No
  alias is minted, and ``hasItem`` is never materialised: pyoxigraph does no OWL reasoning, so
  queries use the inverse path ``^...#ref-SALESDOCUMENT``.
* **Q5, functional:** the 8 SALT target properties and the item -> header link have at most 1 value.
* **C13b, organisational units:** 4 classes under ``salt:OrganizationalUnit``; ``salt:code``.
* **C13b, containment:** ``salt:withinOrgUnit`` is transitive and carries no other axiom; 3 simple
  sub-properties carry the edges of ``salt_orgunits.trig``.
* **C13b, restriction:** every sales area has exactly 1 sales organisation. OWL 2 DL allows it
  because ``salt:ofSalesOrganization`` is simple (Structural Specification, Section 11.2).

**Provenance (Q-B):** each subject that makes a sourced claim carries ``salt:provenance``, the tier,
and its document and URL (and page, if any). Project vocabulary (the root class, ``salt:code``,
``salt:withinOrgUnit``) carries none: no source says anything about it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyoxigraph as ox

from salt_ctx.config import AxiomRules, AxiomSource, PropertyRef
from salt_ctx.direct_mapping import (
    OWL,
    OWL_CLASS,
    OWL_DATATYPE_PROPERTY,
    OWL_OBJECT_PROPERTY,
    RDF_TYPE,
    RDFS,
    RDFS_DOMAIN,
    RDFS_RANGE,
    XSD,
    literal_property_iri,
    reference_property_iri,
)

RDFS_LABEL = ox.NamedNode(RDFS + "label")
RDFS_SUBCLASS_OF = ox.NamedNode(RDFS + "subClassOf")
RDFS_SUBPROPERTY_OF = ox.NamedNode(RDFS + "subPropertyOf")
OWL_ONTOLOGY = ox.NamedNode(OWL + "Ontology")
OWL_IMPORTS = ox.NamedNode(OWL + "imports")
OWL_INVERSE_OF = ox.NamedNode(OWL + "inverseOf")
OWL_FUNCTIONAL = ox.NamedNode(OWL + "FunctionalProperty")
OWL_TRANSITIVE = ox.NamedNode(OWL + "TransitiveProperty")
OWL_RESTRICTION = ox.NamedNode(OWL + "Restriction")
OWL_ON_PROPERTY = ox.NamedNode(OWL + "onProperty")
OWL_ON_CLASS = ox.NamedNode(OWL + "onClass")
OWL_QUALIFIED_CARDINALITY = ox.NamedNode(OWL + "qualifiedCardinality")
XSD_STRING = ox.NamedNode(XSD + "string")
XSD_NON_NEGATIVE_INTEGER = ox.NamedNode(XSD + "nonNegativeInteger")
XSD_INTEGER = ox.NamedNode(XSD + "integer")


@dataclass(frozen=True)
class AxiomContext:
    """The base IRI of the ``salt:`` namespace."""

    base: str

    def salt(self, local: str) -> ox.NamedNode:
        """A term in the project namespace, e.g. ``salt:hasItem``."""
        return ox.NamedNode(self.base + local)


def property_iri(ctx: AxiomContext, ref: PropertyRef) -> ox.NamedNode:
    """The direct-mapping IRI of a column property or a foreign-key property (Chapter 4)."""
    if ref.reference is not None:
        return reference_property_iri(ctx.base, ref.relation, ref.reference)
    if ref.column is None:  # unreachable: PropertyRef's validator requires 1 of the 2
        raise ValueError(f"{ref.relation}: property has neither column nor reference")
    return literal_property_iri(ctx.base, ref.relation, ref.column)


def provenance_triples(
    ctx: AxiomContext, subject: ox.NamedNode, tier: str, src: AxiomSource
) -> list[ox.Triple]:
    """Tier, document, page (if any) and URL of 1 sourced subject (blueprint 2.4.2b, Q-B)."""
    triples = [
        ox.Triple(subject, ctx.salt("provenance"), ox.Literal(tier)),
        ox.Triple(subject, ctx.salt("sourceDocument"), ox.Literal(src.document)),
    ]
    if src.page is not None:
        page = ox.Literal(str(src.page), datatype=XSD_INTEGER)
        triples.append(ox.Triple(subject, ctx.salt("sourcePage"), page))
    triples.append(ox.Triple(subject, ctx.salt("sourceUrl"), ox.NamedNode(src.url)))
    return triples


def header_triples(ctx: AxiomContext, rules: AxiomRules) -> list[ox.Triple]:
    """``salt:axioms a owl:Ontology ; owl:imports salt:direct``."""
    onto = ctx.salt(rules.ontology)
    return [
        ox.Triple(onto, RDF_TYPE, OWL_ONTOLOGY),
        ox.Triple(onto, OWL_IMPORTS, ctx.salt(rules.imports)),
    ]


def inverse_triples(ctx: AxiomContext, rules: AxiomRules) -> list[ox.Triple]:
    """C12: ``salt:hasItem`` as the inverse of the item -> header property, with its source."""
    hi = rules.has_item
    p = ctx.salt(hi.name)
    return [
        ox.Triple(p, RDF_TYPE, OWL_OBJECT_PROPERTY),
        ox.Triple(p, RDFS_LABEL, ox.Literal(hi.label)),
        ox.Triple(p, RDFS_DOMAIN, ctx.salt(hi.domain)),
        ox.Triple(p, RDFS_RANGE, ctx.salt(hi.range)),
        ox.Triple(p, OWL_INVERSE_OF, property_iri(ctx, hi.inverse_of)),
        *provenance_triples(ctx, p, rules.tier, rules.sources[hi.source]),
    ]


def functional_triples(ctx: AxiomContext, rules: AxiomRules) -> list[ox.Triple]:
    """Q5: each listed direct-mapping property is an ``owl:FunctionalProperty``."""
    return [ox.Triple(property_iri(ctx, ref), RDF_TYPE, OWL_FUNCTIONAL) for ref in rules.functional]


def org_class_triples(ctx: AxiomContext, rules: AxiomRules) -> list[ox.Triple]:
    """C13b: the root class, 4 sourced subclasses, and ``salt:code``."""
    root = ctx.salt(rules.org_root)
    triples = [ox.Triple(root, RDF_TYPE, OWL_CLASS)]
    for name, rule in rules.org_classes.items():
        cls = ctx.salt(name)
        triples += [
            ox.Triple(cls, RDF_TYPE, OWL_CLASS),
            ox.Triple(cls, RDFS_SUBCLASS_OF, root),
            ox.Triple(cls, RDFS_LABEL, ox.Literal(rule.label)),
            *provenance_triples(ctx, cls, rules.tier, rules.sources[rule.source]),
        ]
    code = ctx.salt(rules.code_property)
    triples += [
        ox.Triple(code, RDF_TYPE, OWL_DATATYPE_PROPERTY),
        ox.Triple(code, RDF_TYPE, OWL_FUNCTIONAL),
        ox.Triple(code, RDFS_RANGE, XSD_STRING),
    ]
    return triples


def containment_triples(ctx: AxiomContext, rules: AxiomRules) -> list[ox.Triple]:
    """C13b: transitive ``salt:withinOrgUnit`` and its 3 simple, sourced sub-properties."""
    root, within = ctx.salt(rules.org_root), ctx.salt(rules.containment)
    triples = [
        ox.Triple(within, RDF_TYPE, OWL_OBJECT_PROPERTY),
        ox.Triple(within, RDF_TYPE, OWL_TRANSITIVE),
        ox.Triple(within, RDFS_DOMAIN, root),
        ox.Triple(within, RDFS_RANGE, root),
    ]
    for name, rule in rules.org_edges.items():
        p = ctx.salt(name)
        triples += [
            ox.Triple(p, RDF_TYPE, OWL_OBJECT_PROPERTY),
            ox.Triple(p, RDFS_SUBPROPERTY_OF, within),
            ox.Triple(p, RDFS_DOMAIN, ctx.salt(rule.domain)),
            ox.Triple(p, RDFS_RANGE, ctx.salt(rule.range)),
            *provenance_triples(ctx, p, rules.tier, rules.sources[rule.source]),
        ]
    return triples


def restriction_triples(ctx: AxiomContext, rules: AxiomRules) -> list[ox.Triple]:
    """C13b: ``SalesArea rdfs:subClassOf [ exactly 1 ofSalesOrganization SalesOrganization ]``.

    The restriction is a blank node (Turtle ``[ ... ]``): 1 triple links the class to it, 4 describe
    it. The node has a fixed label, so every build writes the same file (same SHA-256).
    """
    r = rules.restriction
    node = ox.BlankNode(f"{r.on_class_of}_{r.property}")
    triples = [ox.Triple(ctx.salt(r.on_class_of), RDFS_SUBCLASS_OF, node)]
    # Exercise 6.1: add to `triples` the 4 triples that describe `node` (guide Lesson O7, box A-7).
    # The count is a typed literal: datatype XSD_NON_NEGATIVE_INTEGER, value r.cardinality.
    return triples


def axiom_triples(ctx: AxiomContext, rules: AxiomRules) -> list[ox.Triple]:
    """All axioms, block by block, without repeats."""
    triples = [
        *header_triples(ctx, rules),
        *inverse_triples(ctx, rules),
        *functional_triples(ctx, rules),
        *org_class_triples(ctx, rules),
        *containment_triples(ctx, rules),
        *restriction_triples(ctx, rules),
    ]
    return list(dict.fromkeys(triples))
