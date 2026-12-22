"""Write the organisational-unit graph as TriG (blueprint STAGE 2.4.3, adjudication C13b).

Usage:
    .venv/bin/python scripts/build_orgunits.py

Reads the distinct group/office and office/sales-area combinations of the training split from
config.yaml paths.duckdb_path (opened read-only). Output: config.yaml orgunits.output, all facts in
the derived-from-data graph. Prints the node and edge counts and the SHA-256 of the file.
The rules are described in src/salt_ctx/orgunits.py. Exits with status 1 on any failure.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import duckdb
import pyoxigraph as ox

from salt_ctx.config import DEFAULT_BUDGET_PATH, DEFAULT_CONFIG_PATH, load_config
from salt_ctx.orgunits import DERIVED, OrgContext, orgunit_quads, read_assignments

CLASSES = ("SalesOrganization", "SalesArea", "SalesOffice", "SalesGroup")
EDGES = ("assignedToSalesOffice", "assignedToSalesArea", "ofSalesOrganization")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    args = parser.parse_args()
    cfg = load_config(args.config, args.budget)
    ou = cfg.orgunits
    ctx = OrgContext(
        base=cfg.ontology.base_iri,
        segment=ou.iri_segment,
        graph=cfg.obkg.provenance_graphs[DERIVED],
        source_document=f"{cfg.paths.duckdb_path} table {ou.table} split {ou.split!r}",
    )

    try:
        with duckdb.connect(str(cfg.paths.duckdb_path), read_only=True) as con:
            assignments = read_assignments(con, ou)
    except (ValueError, duckdb.Error) as err:
        print(f"CHECK FAILED: {err}", file=sys.stderr)
        return 1

    store = ox.Store()  # in memory: a few thousand quads
    store.extend(orgunit_quads(ctx, assignments))
    ou.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = ou.output.with_suffix(".trig.part")
    store.dump(str(tmp), format=ox.RdfFormat.TRIG, prefixes={"salt": ctx.base})
    tmp.replace(ou.output)

    rdf_type = ox.NamedNode("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
    for cls in CLASSES:
        nodes = store.quads_for_pattern(None, rdf_type, ox.NamedNode(ctx.base + cls))
        print(f"{cls}: {len(list(nodes))} nodes")
    for edge in EDGES:
        edges = store.quads_for_pattern(None, ox.NamedNode(ctx.base + edge), None)
        print(f"{edge}: {len(list(edges))} edges")
    digest = hashlib.sha256(ou.output.read_bytes()).hexdigest()
    print(f"{ou.output}: {len(store)} quads, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
