"""Build the enriched SALT-KG files from pinned sources (blueprint STAGE 2.4.2, decisions C6/C8).

Usage:
    .venv/bin/python scripts/download_data.py          # fetches every input at its pinned commit
    .venv/bin/python scripts/build_business_context.py

Inputs, each verified against its SHA-256 in config.yaml before use:
  SALT-KG (SAP-samples/salt-kg), SAP's released-object lists (SAP/abap-atc-cr-cv-s4hc).
Outputs, in config.yaml obkg.enriched_dir:
  salt-kg-enriched.json, salt_kg_business_context.json, salt_columns_value_help.csv.
The algorithm is described in src/salt_ctx/business_context.py. Exits with status 1 on any failure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import duckdb

from salt_ctx.acquire import ChecksumMismatchError, verify_file
from salt_ctx.business_context import (
    column_context,
    csv_rows,
    enrich,
    load_release_info,
    view_context,
)
from salt_ctx.config import (
    DEFAULT_BUDGET_PATH,
    DEFAULT_CONFIG_PATH,
    AppConfig,
    load_config,
    read_yaml_mapping,
)
from salt_ctx.obkg import integrity_check, read_obkg

RULES = Path("config/business_context.yaml")
PCE = "src/objectReleaseInfo_PCELatest.json"
CLOUD = "src/objectReleaseInfoLatest.json"


def table_columns(cfg: AppConfig) -> dict[str, set[str]]:
    """OBKG view name -> columns of its SALT table, read from the released parquet schema."""
    raw = cfg.paths.raw_dir / cfg.dataset.sources.salt.subdir
    out: dict[str, set[str]] = {}
    with duckdb.connect() as con:
        for name, rel in cfg.ontology.relations.items():
            first = raw / cfg.dataset.tables[rel.table].files[0]
            rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(first)]).fetchall()
            out[name.upper()] = {r[0] for r in rows} - {"__index_level_0__"}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    args = parser.parse_args()
    cfg = load_config(args.config, args.budget)
    src = cfg.dataset.sources

    try:
        for source in (src.saltkg, src.sapcr):
            for name, sha in source.files.items():
                verify_file(cfg.paths.raw_dir / source.subdir / name, sha)
    except (ChecksumMismatchError, FileNotFoundError) as err:
        print(f"CHECK FAILED: input: {err}. Run scripts/download_data.py.", file=sys.stderr)
        return 1

    rules = read_yaml_mapping(RULES)
    kg = read_obkg(cfg.obkg.original_file)
    sap_dir = cfg.paths.raw_dir / src.sapcr.subdir
    on_premise = load_release_info(sap_dir / PCE)
    public_cloud = load_release_info(sap_dir / CLOUD)

    names = {code: src["name"] for code, src in rules["component_names"]["sources"].items()}
    views = view_context(kg, on_premise, public_cloud, names)
    columns = column_context(rules, on_premise)
    enriched = enrich(kg, views, columns, table_columns(cfg))

    check = integrity_check(kg, enriched)
    if check.mismatches or check.compared != cfg.obkg.integrity_expected_values:
        print(f"CHECK FAILED: enrichment not additive: {check}", file=sys.stderr)
        return 1

    meta = {
        "builder": "scripts/build_business_context.py (MIT)",
        "source_saltkg": {"repo": src.saltkg.repo, "commit": src.saltkg.revision},
        "source_sap": {"repo": src.sapcr.repo, "commit": src.sapcr.revision, "files": [PCE, CLOUD]},
        "component_names": rules["component_names"]["tier"],
        "reference_views": "convention-based (I_<Entity>, TEXT, STDVH, VH)",
    }
    out_dir = cfg.obkg.enriched_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "salt-kg-enriched.json").write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    context = {"_meta": meta, "views": views, "columns": columns}
    (out_dir / "salt_kg_business_context.json").write_text(
        json.dumps(context, indent=2), encoding="utf-8"
    )
    with (out_dir / "salt_columns_value_help.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(csv_rows(columns))

    attached = sum("valueHelp" in f for v in enriched.values() for f in v["fields"])
    print(f"integrity: {check.compared:,} values, 0 mismatches; valueHelp on {attached} records")
    for name in (
        "salt-kg-enriched.json",
        "salt_kg_business_context.json",
        "salt_columns_value_help.csv",
    ):
        digest = hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
        print(f"{name}: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
