# Provenance

Every external input to this project, what was taken from it, under which licence, and how much it
should be trusted. Licence *scope* per directory is in `README.md` and the 3 `LICENSE` files; this
file records *origin* and *trust*.

Verified 2026-09-28.

## Trust tiers

Facts in the ontology carry a `salt:provenance` triple naming one of these. A claim without a tier
is a bug, enforced by `tests/test_provenance.py`.

| Tier | Meaning |
|---|---|
| `sap-primary` | Read from a file SAP publishes itself |
| `external-standard` | From a published standard by its issuing body |
| `third-party-mirror` | From an unofficial mirror of SAP information. SAP does not publish it directly |
| `convention-based` | Inferred from SAP naming conventions. Plausible, not confirmed |
| `derived-from-data` | Computed from the SALT training split, not from any document |

## Data sources

### SALT, the tables
- Klein, Biehl, Costa, Sres, Kolk and Hoffart (2025). *SALT: Sales Autocompletion Linked Business
  Tables Dataset.* arXiv:2501.03413. NeurIPS 2024 Table Representation Learning Workshop.
- `huggingface.co/datasets/SAP/SALT`, revision `e7ea0258c0d78fb337e6a1af11fa96e8baf06fe8`.
  **Gated: access terms accepted 2026-09-24.**
- Licence **CC BY-NC-SA 4.0**.
- Taken: the 4 relational tables. Not redistributed here; `data/raw/` is git-ignored and
  `scripts/download_data.py` fetches them at the pinned revision.

### SALT-KG, the metadata graph
- Mulang', Sasaki, Klein, Kolk, Grechanov and Hoffart (2026). *SALT-KG: A Benchmark for
  Semantics-Aware Learning on Enterprise Tables.* arXiv:2601.07638.
- `github.com/SAP-samples/salt-kg`, commit `ff9fb30754abdc987e924fe05dd59fc7f56476b9`,
  file `data/salt-kg/salt-kg.json`.
- Licence **CC BY-NC-SA 4.0**, plus SAP's `TDM_RESERVATION.txt` reserving rights against text and
  data mining for commercial purposes. This project is non-commercial. The reservation notice is
  reproduced in `data/LICENSE`.
- Taken: 5 CDS view records, 990 field records. The long `dataElementDescription` texts are SAP
  documentation reproduced verbatim, which is why `ontology/` is CC BY-NC-SA and not MIT.
- Tier `sap-primary`.

### SAP Cloudification Repository, application components
- `github.com/SAP/abap-atc-cr-cv-s4hc`, commit `3ff3101f04f30a7aaf591865cbb48a9fbf0d2c62`.
- Files `src/objectReleaseInfo_PCELatest.json` (private cloud / on-premise, 45,148 records) and
  `src/objectReleaseInfoLatest.json` (public cloud, `-2CL` suffixes).
- Licence **Apache-2.0**.
- Taken: `applicationComponent`, `applicationArea`, `softwareComponent` and release state for the
  5 SALT-KG views and every reference view: 48 attachments over 24 columns, 43 distinct views, 12 components;
  by role, 23 master, 15 text and 10 value-help attachments (19, 14 and 10 distinct views). 15 of the views, those
  of the SALT paper's 8 targets, were independently verified (the verification report says 14; its list names 15).
- **Why this source exists at all:** SAP publishes it so the ABAP Test Cockpit can check whether
  custom ABAP code uses objects released for S/4HANA Cloud. Its use here is incidental to that
  purpose.
- It recovers metadata the SALT-KG paper describes (Section 2: "value help data and the business
  application area"; Figure 1: `objNodeTypeAppArea: SD-SLS`) but does not ship. `SD-SLS` for
  `I_SalesDocument` reproduces Figure 1 exactly.
- Independently verified: 22 of 22 claims matched. See
  `reports/verification_additional_sap_sources.md`.
- Tier `sap-primary`.

### SAP ABAP Keyword Documentation, type labels
- "Overview of All Built-In Dictionary Types", SAP Help Portal.
- Taken: readable names for the 14 ABAP Dictionary types appearing in `fieldType`, for example
  `abap.char` to CHAR, "String".
- Tier `sap-primary`. The paper's rendering "Char String" is **not** used; it does not match SAP's
  documentation.

### SAP release notes, component and area names (decision C10, 2026-09-29)
- SAP, *Release Notes, SAP ERP Central Component 6.0*, 3 chapters, on help.sap.com:
  - SD: `https://help.sap.com/doc/1c9c0921e7434b23bced3e686a64a085/6.00.29/en-US/Chapter_12__SD_Sales_and_DistributionE_(2).PDF`
    (SHA-256 `6b3da8aa33c5c0775e19b5db87f7842f0da8e2bd7f11e0b03494528c70ed5a26`)
  - LO: `https://help.sap.com/doc/602d8158423146859b501686e562dbc7/6.00.29/en-US/Chapter_11__LO_Logistics_-_GeneralE_(2).PDF`
    (SHA-256 `c4eb07699fef1de1a2476ece7eecca654e65ab14b769d3f18cb21f7a3702f3a8`)
  - BC: `https://help.sap.com/doc/a546767d779848a9b772eb8bb55ce27c/6.00.29/en-US/Chapter_27__BC_Basis_ComponentsE_(2).PDF`
    (SHA-256 `7a1b9fba378b41d67908650bc233bc08896fef988120caeffdd56437dfec8bd2`)
- Taken: 6 names, verbatim. Cover page (PDF p. 1): `SD Sales and Distribution`, `LO Logistics - General`,
  `BC Basis Components`. Table of contents (PDF p. 3): `12.3 SD-SLS Sales`, `11.7.5 LO-MD-BP Business Partners`,
  `27.6.1 BC-SRV-ADR Address Management/Business Address`. Checked by the coder with `pdftotext` on 2026-09-29.
- Tier `sap-primary`; in the graph each name carries `salt:sourceDocument`, `salt:sourcePage`, `salt:sourceUrl`.
- Caveat: the naming documents are ECC 6.0 (2006); the codes come from the S/4HANA release list.
- Correction: these names were first read from sapdatasheet.org (a third-party mirror) and recorded here with that
  source. The mirror was accurate, but a fact confirmed at the primary source is cited to the primary source.
  Components without a verified name (10 of the 12 reference-view components) get no name.

### ICC Incoterms
- International Chamber of Commerce standard trading terms.
- Taken: the Incoterms code set, if used as a value list. The other target fields' codes are
  customer configuration, are not public, and are anonymised in SALT, so their value sets are
  `derived-from-data` from the training split only.
- Tier `external-standard`.

### Column to reference-view mapping
- Inferred from SAP naming conventions `I_<Entity>`, `I_<Entity>Text`, `I_<Entity>StdVH`.
- The CDS source declaring the association or `@Consumption.valueHelpDefinition` was not read.
  Every referenced view does exist in SAP's release file with a plausible component, which is
  circumstantial support rather than proof.
- Tier `convention-based`.

### Field kind (decision C9, 2026-09-29)
- `codeList` or `identifier` per property, measured: distinct non-empty values in the **training split only**
  (2018-01-01 to 2020-01-31, 1,622,789 rows of `flat_items`; address columns over the addresses those rows
  reference), limit `max_code_list_cardinality: 2000` in `config/business_context.yaml`.
- Tier `derived-from-data`; in the graph: `salt:fieldKind`, `salt:trainCardinality`, named graph
  `urn:salt:derived-from-data`.

## Builder of the enriched files: rewritten, third-party files deleted (2026-09-29)
- **Decisions C6 and C8** (blueprint 2.4.2 adjudication): the third-party builder had no author or licence, resolved
  branches instead of the pinned commits, and attached `valueHelp` to association records (72 attachments, of which
  49 wrong or outside SALT). It is replaced by original project code under the repository's MIT licence:
  `src/salt_ctx/business_context.py` (algorithm in its docstring) and `scripts/build_business_context.py`. Its rules
  (component names, column-to-entity map, identifiers without code lists, the paper's 8 targets) are data in
  `config/business_context.yaml`, each with its tier.
- **Inputs, pinned by commit and SHA-256** (`config.yaml`, `dataset.sources`): SALT-KG at `ff9fb307...`; SAP's
  `src/objectReleaseInfo_PCELatest.json` (`8c703dc8...`, 12,148,056 bytes) and `src/objectReleaseInfoLatest.json`
  (`407843e4...`, 10,497,675 bytes) at `SAP/abap-atc-cr-cv-s4hc` commit `3ff3101f04f30a7aaf591865cbb48a9fbf0d2c62`,
  fetched from `raw.githubusercontent.com/<repo>/<commit>/<path>`.
- **Output** (`data/raw/salt-kg-enriched/`, re-pinned in `config.yaml`, `obkg.enriched_files`): `valueHelp` only on
  records with `fieldName == target_column` whose column is in that view's SALT table: **23 records**.
- **One-time equivalence check, passed 2026-09-29** (`tests/test_business_context.py`, now skipping): against the
  third-party `salt-kg-enriched.json` (SHA-256 `30dcfed5b5a4a660a9ccfef3894c8e10180182f303235130abc6cbe25b01a53f`),
  the rebuild differs **only** in 49 enumerated `valueHelp` removals; every other value, the view and column data of
  `salt_kg_business_context.json` and the whole CSV (byte-identical) match.
- **Deleted from the tree:** `scripts/vendor/build_business_context.py` (`dd0fcfaf...`) and the 3 third-party
  outputs (`30dcfed5...`, `1c0ce2b5...`, `4cd62bc7...`). The user's copy outside the project was not touched.
- **Component check against SAP directly** (`test_components_match_sap_pinned_source`,
  `test_value_help_views_match_sap_pinned_source`): the 5 view components and the 15 target-column reference views
  (of 43 in total) read from SAP's pinned file. The verification report counts 14 reference views; its own list names 15, all present and released.

## Software and models
| Input | Licence | Used for |
|---|---|---|
| `BAAI/bge-m3` | MIT | Embeddings, run locally |
| Python dependencies | per `requirements.lock` | See `Project_Notes.md` for resolved versions |

## Standards followed
W3C Recommendations, public specifications: Direct Mapping of Relational Data to RDF; R2RML;
RDF 1.1 Concepts; RDF Schema 1.1; OWL 2; SHACL; SPARQL 1.1 Query Language.

## Not redistributed
- **Papers.** The SALT and SALT-KG PDFs are cited and linked, never included. arXiv's default
  licence does not grant third parties redistribution rights. `Papers/` is git-ignored.
- **Tables, graph stores and derived instance data.** `data/raw/`, `data/rdf/`, `data/oxigraph/`
  and `*.duckdb` are git-ignored. `ontology/salt_direct.ttl` is tracked and holds schema only:
  classes, properties and datatypes, no rows.
- **Secrets.** `.env` is git-ignored; `.env.example` holds empty placeholders.

## Non-commercial statement
This repository is a personal learning and portfolio project. There is no commercial deployment of
the system or of any part of it. Publication on a commercial hosting platform does not constitute
commercial use of the datasets.
