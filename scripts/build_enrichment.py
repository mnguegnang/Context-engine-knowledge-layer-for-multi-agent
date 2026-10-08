"""Write the enriched ontology as TriG, 1 named graph per provenance tier (blueprint STAGE 2.4.2).

Usage:
    .venv/bin/python scripts/build_enrichment.py

Inputs, each verified against its SHA-256 in config.yaml before use: the enriched SALT-KG and the
per-column business context (both built by scripts/build_business_context.py). Table columns are
read from the released parquet schema. Output: config.yaml obkg.enriched_ontology.
The rules are described in src/salt_ctx/enrichment.py. Exits with status 1 on any failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import pyoxigraph as ox

from salt_ctx.acquire import ChecksumMismatchError, verify_file
from salt_ctx.config import (
    DEFAULT_BUDGET_PATH,
    DEFAULT_CONFIG_PATH,
    AppConfig,
    load_config,
    read_yaml_mapping,
)
from salt_ctx.enrichment import (
    DERIVED,
    SAP_PRIMARY,
    Context,
    NamedSource,
    Provenance,
    TableColumns,
    enrichment_quads,
)
from salt_ctx.obkg import read_obkg
from salt_ctx.relational import split_cardinality


def table_columns(cfg: AppConfig) -> list[TableColumns]:
    """Each ontology relation with its SAP view and its columns, in parquet order."""
    raw = cfg.paths.raw_dir / cfg.dataset.sources.salt.subdir
    out = []
    with duckdb.connect() as con:
        for name, rel in cfg.ontology.relations.items():
            first = raw / cfg.dataset.tables[rel.table].files[0]
            rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(first)]).fetchall()
            cols = tuple(r[0] for r in rows if r[0] != "__index_level_0__")
            out.append(TableColumns(name, name.upper(), cols))
    return out


def build_context(cfg: AppConfig, split: str, ddic_url: str) -> Context:
    src = cfg.dataset.sources
    return Context(
        base=cfg.ontology.base_iri,
        graphs={str(tier): iri for tier, iri in cfg.obkg.provenance_graphs.items()},
        saltkg=Provenance(SAP_PRIMARY, repo=src.saltkg.repo, commit=src.saltkg.revision),
        sap=Provenance(SAP_PRIMARY, repo=src.sapcr.repo, commit=src.sapcr.revision),
        data=Provenance(DERIVED, document=f"{cfg.paths.duckdb_path} split {split!r}"),
        ddic_url=ddic_url,
    )


def component_names(rules: dict[str, Any]) -> dict[str, NamedSource]:
    """Names with their SAP release-notes document and page (decision C10)."""
    block = rules["component_names"]
    return {
        code: NamedSource(
            s["name"],
            Provenance(block["tier"], document=s["doc"], page=int(s["page"]), url=s["url"]),
        )
        for code, s in block["sources"].items()
    }


def train_cardinality(cfg: AppConfig, rules: dict[str, Any]) -> dict[str, int]:
    """Distinct values per column in the cardinality split only; never the test split (C9)."""
    split = rules["cardinality_split"]
    if split == "test":
        raise ValueError("cardinality_split must not be the test split (leakage guard)")
    src = rules["cardinality_source"]
    with duckdb.connect(str(cfg.paths.duckdb_path), read_only=True) as con:
        return split_cardinality(
            con,
            src["table"],
            split,
            list(rules["columns"]),
            src["lookup_table"],
            src["lookup_key"],
            list(src["via"]),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    args = parser.parse_args()
    cfg = load_config(args.config, args.budget)
    ob = cfg.obkg

    try:
        for name, sha in ob.enriched_files.items():
            verify_file(ob.enriched_dir / name, sha)
    except (ChecksumMismatchError, FileNotFoundError) as err:
        print(f"CHECK FAILED: input: {err}. Run build_business_context.py.", file=sys.stderr)
        return 1

    rules = read_yaml_mapping(ob.rules_file)
    ddic = read_yaml_mapping(ob.ddic_types_file)
    ctx = build_context(cfg, rules["cardinality_split"], ddic["source_url"])
    cardinality = train_cardinality(cfg, rules)
    obkg = read_obkg(ob.enriched_dir / ob.enriched_json)
    business = json.loads((ob.enriched_dir / ob.business_context_file).read_text(encoding="utf-8"))

    store = ox.Store()  # in memory: a few thousand quads
    try:
        store.extend(
            enrichment_quads(
                ctx,
                obkg,
                business,
                rules,
                table_columns(cfg),
                ddic["types"],
                component_names(rules),
                cardinality,
            )
        )
    except KeyError as err:
        print(f"CHECK FAILED: missing metadata: {err}", file=sys.stderr)
        return 1

    ob.enriched_ontology.parent.mkdir(parents=True, exist_ok=True)
    tmp = ob.enriched_ontology.with_suffix(".trig.part")
    store.dump(
        str(tmp),
        format=ox.RdfFormat.TRIG,
        prefixes={
            "salt": ctx.base,
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "owl": "http://www.w3.org/2002/07/owl#",
        },
    )
    tmp.replace(ob.enriched_ontology)

    for tier in ctx.graphs:
        g = ox.NamedNode(ctx.graphs[tier])
        print(
            f"{ctx.graphs[tier]}: {len(list(store.quads_for_pattern(None, None, None, g)))} quads"
        )
    digest = hashlib.sha256(ob.enriched_ontology.read_bytes()).hexdigest()
    print(f"{ob.enriched_ontology}: {len(store)} quads, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
