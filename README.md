# salt-ctx: an ontology-grounded context engine over SAP SALT

Supplies business meaning from an OWL/RDF ontology to an agent that completes missing sales-order fields.
Portfolio project, non-commercial. Status: STAGE 2.4.2, Gate A (waiting for the user's verdict).

## Setup
```bash
uv venv .venv --python 3.11
uv pip sync requirements.lock --python .venv/bin/python
uv pip install -e . --no-deps --python .venv/bin/python
cp .env.example .env        # fill in keys when a stage needs them
# SALT is gated: accept its terms at https://huggingface.co/datasets/SAP/SALT, then `hf auth login` or set HF_TOKEN
.venv/bin/python scripts/download_data.py   # pinned revisions, SHA-256 verified
.venv/bin/python scripts/build_database.py  # SALT tables + Listing 1 join -> data/salt.duckdb, all checks
.venv/bin/python scripts/build_direct_mapping.py  # tables -> RDF/OWL; about 9 min, 10 GB disk
.venv/bin/python scripts/build_business_context.py  # SALT-KG + SAP components -> enriched files
.venv/bin/python scripts/gate_a_dump_descriptions.py  # integrity gate + reports/gate_a_field_descriptions.md
.venv/bin/pytest -m "not live"
```

## Licensing (split)
| Path | Licence |
|---|---|
| `src/`, `tests/`, `scripts/`, `queries/`, `config/` | MIT (`LICENSE`) |
| `ontology/`, `data/`, results tables containing SALT values | CC BY-NC-SA 4.0 (`ontology/LICENSE`, `data/LICENSE`) |

The ontology and data are derivatives of SALT and SALT-KG. Share-alike propagates to them; it does not apply to the code.

## Data attribution
- Tassilo Klein, Clemens Biehl, Margarida Costa, Andre Sres, Jonas Kolk, Johannes Hoffart (2025).
  *SALT: Sales Autocompletion Linked Business Tables Dataset.* NeurIPS Table Representation Learning Workshop.
  arXiv:2501.03413. https://github.com/SAP-samples/salt. CC BY-NC-SA 4.0.
- Isaiah Onando Mulang', Felix Sasaki, Tassilo Klein, Jonas Kolk, Nikolay Grechanov, Johannes Hoffart (2026).
  *SALT-KG: A Benchmark for Semantics-Aware Learning on Enterprise Tables.* arXiv:2601.07638.
  https://github.com/SAP-samples/salt-kg. CC BY-NC-SA 4.0, commercial text and data mining reserved.

## Scored fields
SalesGroup, CustomerPaymentTerms, ShippingCondition, Incoterms classification (header and item).
SalesOffice is excluded because a random classifier already reaches 0.99 MRR on it. Plant is excluded because every non-trivial method saturates at 0.99.

## Data as used
The 4 SALT tables are loaded as released at the pinned revision and joined to 1 row per sales order item by
`queries/flatten_items.sql`, following Listing 1 of Klein et al. (2025). The result is checked row for row against SAP's
released `JoinedTables`. Item-level rows: 2,319,540 (train 1,622,789 / validation 293,896 / test 402,855, validation
carved from the released train file by date). The SALT paper states 2,319,944; the 404-row difference and its sources
are recorded in `Project_Notes.md`.
