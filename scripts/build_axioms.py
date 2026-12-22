"""Write the OWL axiom file as Turtle (blueprint STAGE 2.4.3, adjudication Q-B).

Usage:
    .venv/bin/python scripts/build_axioms.py

Reads the rules from config.yaml axioms.rules_file (config/axioms.yaml) and writes
config.yaml axioms.output. Prints the number of triples (78 is pinned by the PI) and the SHA-256
of the file. The rules are described in src/salt_ctx/axioms.py. Exits with status 1 on any failure.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pyoxigraph as ox
from pydantic import ValidationError

from salt_ctx.axioms import AxiomContext, axiom_triples
from salt_ctx.config import (
    DEFAULT_BUDGET_PATH,
    DEFAULT_CONFIG_PATH,
    AxiomRules,
    load_config,
    read_yaml_mapping,
)
from salt_ctx.direct_mapping import OWL, RDFS, XSD


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET_PATH)
    args = parser.parse_args()
    cfg = load_config(args.config, args.budget)
    try:
        rules = AxiomRules.model_validate(read_yaml_mapping(cfg.axioms.rules_file))
    except (ValidationError, ValueError) as err:
        print(f"CHECK FAILED: {cfg.axioms.rules_file}: {err}", file=sys.stderr)
        return 1

    ctx = AxiomContext(cfg.ontology.base_iri)
    triples = axiom_triples(ctx, rules)
    out = cfg.axioms.output
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".ttl.part")
    prefixes = {"owl": OWL, "rdfs": RDFS, "xsd": XSD, "salt": ctx.base}
    ox.serialize(triples, str(tmp), format=ox.RdfFormat.TURTLE, prefixes=prefixes)
    tmp.replace(out)

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out}: {len(triples)} triples, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
