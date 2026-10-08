"""Gate A (blueprint STAGE 2.4.2): dump the SALT-KG descriptions of the scored fields for reading.

Usage:
    .venv/bin/python scripts/gate_a_dump_descriptions.py

Steps, and the script stops at the first failure (exit status 1):
  1. The vendored enriched files match their pinned SHA-256 (config.yaml, obkg.enriched_files).
  2. Integrity gate (blueprint 2.4.2a): the enriched OBKG equals the original on every original
     value; the number of values compared equals obkg.integrity_expected_values.
  3. Write the report (obkg.gate_a_report). No model is called; nothing is judged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

from salt_ctx.acquire import ChecksumMismatchError, verify_file
from salt_ctx.config import (
    DEFAULT_BUDGET_PATH,
    DEFAULT_CONFIG_PATH,
    AppConfig,
    load_config,
    read_yaml_mapping,
)
from salt_ctx.obkg import (
    Obkg,
    ReferenceField,
    Target,
    find_field,
    integrity_check,
    read_obkg,
    render_gate_a,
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
        print(f"CHECK FAILED: vendored file: {err}", file=sys.stderr)
        return 1

    original = read_obkg(ob.original_file)
    enriched = read_obkg(ob.enriched_dir / ob.enriched_json)
    result = integrity_check(original, enriched)
    print(
        f"integrity gate: {result.compared:,} values compared, {len(result.mismatches)} mismatches"
    )
    if result.mismatches or result.compared != ob.integrity_expected_values:
        for m in result.mismatches[:20]:
            print(f"CHECK FAILED: {m}", file=sys.stderr)
        if result.compared != ob.integrity_expected_values:
            print(
                f"CHECK FAILED: expected {ob.integrity_expected_values} values, "
                f"compared {result.compared}",
                file=sys.stderr,
            )
        return 1

    aliases = read_yaml_mapping(ob.aliases_file)["columns"]
    targets = [
        Target(col, aliases[col]["view"], aliases[col]["field"])
        for col in cfg.evaluation.target_fields
    ]
    types = read_yaml_mapping(ob.ddic_types_file)["types"]
    note = (
        f"{ob.enriched_dir / ob.enriched_json} (SALT-KG, SAP-samples/salt-kg at "
        f"{cfg.dataset.sources.saltkg.revision[:8]}, plus SAP application components); "
        f"type labels from {read_yaml_mapping(ob.ddic_types_file)['source_url']}"
    )
    report = render_gate_a(enriched, targets, types, result, note, _reference(cfg, enriched))
    ob.gate_a_report.parent.mkdir(parents=True, exist_ok=True)
    ob.gate_a_report.write_text(report, encoding="utf-8")
    print(f"report: {ob.gate_a_report} ({len(targets)} scored fields)")
    return 0


def _reference(cfg: AppConfig, enriched: Obkg) -> list[ReferenceField]:
    """The columns of each SALT table, read from the released parquet schema, with SAP's label."""
    raw = cfg.paths.raw_dir / cfg.dataset.sources.salt.subdir
    out: list[ReferenceField] = []
    with duckdb.connect() as con:
        for name, rel in cfg.ontology.relations.items():
            first = raw / cfg.dataset.tables[rel.table].files[0]
            rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(first)]).fetchall()
            for (col, *_) in rows:
                if col == "__index_level_0__":  # pandas row number, not a SALT column
                    continue
                label = find_field(enriched, name.upper(), col).get("fieldDescription") or "(none)"
                out.append(ReferenceField(name, col, label))
    return out


if __name__ == "__main__":
    sys.exit(main())
