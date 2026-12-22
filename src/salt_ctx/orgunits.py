"""Organisational units as nodes (blueprint STAGE 2.4.3, adjudication C13b).

SALT stores sales organisation, distribution channel, division, sales office and sales group as
codes on the sales document. The OWL axioms of STAGE 2.4.3 need them as nodes, linked by the
containment properties ``salt:assignedToSalesOffice`` (group to office),
``salt:assignedToSalesArea`` (office to sales area) and ``salt:ofSalesOrganization`` (sales area
to organisation).

* **IRIs:** ``<base>org/<Class>/<code>``; a sales area has 3 code segments, organisation, channel
  and division. The class segment is required: codes such as ``0010`` occur both as office and as
  organisation codes.
* **Edges** are the distinct non-missing combinations seen in the **training split only** (C11).
  ``''`` counts as missing (D2). A group seen with 2 offices keeps both edges (C13c): nothing here
  enforces "1 office per group".
* **Provenance:** every fact goes into the ``derived-from-data`` graph, and every node carries
  ``salt:provenance "derived-from-data"`` and the data source it was read from (2.4.2b).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import duckdb
import pyoxigraph as ox

from salt_ctx.config import OrgUnitsConfig
from salt_ctx.direct_mapping import RDF_TYPE, iri_safe

DERIVED: Literal["derived-from-data"] = "derived-from-data"
SALES_ORGANIZATION = "SalesOrganization"
SALES_AREA = "SalesArea"
SALES_OFFICE = "SalesOffice"
SALES_GROUP = "SalesGroup"


@dataclass(frozen=True)
class OrgContext:
    """Base IRI, IRI segment, target graph, and the data source written as provenance."""

    base: str
    segment: str
    graph: str
    source_document: str


@dataclass(frozen=True)
class OrgAssignments:
    """Distinct (group, office) pairs and (office, organisation, channel, division) tuples."""

    group_office: frozenset[tuple[str, str]]
    office_area: frozenset[tuple[str, str, str, str]]


def read_assignments(con: duckdb.DuckDBPyConnection, cfg: OrgUnitsConfig) -> OrgAssignments:
    """Read the distinct assignments from 1 split of the flat table.

    Column and table names come from the config and are checked against the table's real columns
    before they are put into SQL text (an allow-list); the split goes in as a parameter.

    Raises:
        ValueError: if the table lacks a configured column or a ``split`` column.
    """
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ?", [cfg.table]
    ).fetchall()
    present = {r[0] for r in rows}
    c = cfg.columns
    wanted = {
        c.sales_group,
        c.sales_office,
        c.sales_organization,
        c.distribution_channel,
        c.division,
        "split",
    }
    if not wanted <= present:
        raise ValueError(f"{cfg.table} lacks columns {sorted(wanted - present)}")

    def distinct(columns: list[str]) -> set[tuple[str, ...]]:
        cols = ", ".join(columns)
        filled = " AND ".join(
            f"{col} IS NOT NULL AND CAST({col} AS VARCHAR) <> ''" for col in columns
        )
        sql = f"SELECT DISTINCT {cols} FROM {cfg.table} WHERE split = ? AND {filled}"  # nosec B608
        return {tuple(str(v) for v in row) for row in con.execute(sql, [cfg.split]).fetchall()}

    pairs = distinct([c.sales_group, c.sales_office])
    areas = distinct([c.sales_office, c.sales_organization, c.distribution_channel, c.division])
    return OrgAssignments(
        group_office=frozenset((g, o) for g, o in pairs),
        office_area=frozenset((o, s, ch, d) for o, s, ch, d in areas),
    )


def org_iri(ctx: OrgContext, cls: str, *codes: str) -> ox.NamedNode:
    """``<base>org/SalesOffice/0010``; each code is percent-encoded like a direct-mapping key."""
    return ox.NamedNode(ctx.base + ctx.segment + cls + "/" + "/".join(iri_safe(c) for c in codes))


def _salt(ctx: OrgContext, local: str) -> ox.NamedNode:
    return ox.NamedNode(ctx.base + local)


def _node_quads(ctx: OrgContext, node: ox.NamedNode, cls: str, code: str) -> list[ox.Quad]:
    """Type, code and provenance of 1 organisational unit."""
    g = ox.NamedNode(ctx.graph)
    return [
        ox.Quad(node, RDF_TYPE, _salt(ctx, cls), g),
        ox.Quad(node, _salt(ctx, "code"), ox.Literal(code), g),
        ox.Quad(node, _salt(ctx, "provenance"), ox.Literal(DERIVED), g),
        ox.Quad(node, _salt(ctx, "sourceDocument"), ox.Literal(ctx.source_document), g),
    ]


def orgunit_quads(ctx: OrgContext, a: OrgAssignments) -> list[ox.Quad]:
    """All nodes and edges, without repeats, in a stable order.

    A sales area's ``salt:code`` is its 3 codes joined by ``/`` (organisation, channel, division).
    """
    g = ox.NamedNode(ctx.graph)
    quads: list[ox.Quad] = []
    for group, office in sorted(a.group_office):
        gi, oi = org_iri(ctx, SALES_GROUP, group), org_iri(ctx, SALES_OFFICE, office)
        quads += _node_quads(ctx, gi, SALES_GROUP, group)
        quads += _node_quads(ctx, oi, SALES_OFFICE, office)
        quads.append(ox.Quad(gi, _salt(ctx, "assignedToSalesOffice"), oi, g))
    for office, org, channel, division in sorted(a.office_area):
        oi = org_iri(ctx, SALES_OFFICE, office)
        ai = org_iri(ctx, SALES_AREA, org, channel, division)
        si = org_iri(ctx, SALES_ORGANIZATION, org)
        quads += _node_quads(ctx, oi, SALES_OFFICE, office)
        quads += _node_quads(ctx, ai, SALES_AREA, f"{org}/{channel}/{division}")
        quads += _node_quads(ctx, si, SALES_ORGANIZATION, org)
        quads.append(ox.Quad(oi, _salt(ctx, "assignedToSalesArea"), ai, g))
        quads.append(ox.Quad(ai, _salt(ctx, "ofSalesOrganization"), si, g))
    return list(dict.fromkeys(quads))  # drop repeats, keep first-seen order
