# Project notes

Architecture decisions, deviations, assumptions and known debt.
Blueprint: `SAP_Ontology_Context_Engine_Implementation_Blueprint.md` (PI, 2026-09-23).

## Decisions taken at Step 1 (user, 2026-09-23)
- Work mode A: coder implements each component; user writes 1-2 key functions per component from the learning guide.
- Environment: `uv`, `.venv`, Python 3.11. Code licence MIT; `ontology/` and `data/` CC BY-NC-SA 4.0.
- Learning material lives in `learning/` (git-ignored), never in the codebase.
- Arm A baseline is measured after the STAGE 2.6 gates (STAGE 3), not at workflow Step 2.5.

## Resolved environment (2026-09-23, `uv pip compile pyproject.toml --extra dev -o requirements.lock`)
| Package | Version | Note |
|---|---|---|
| rdflib | 7.6.0 | |
| pyoxigraph | 0.5.11 | pre-1.0: API may change between minors |
| pyshacl | 0.40.1 | |
| langgraph | 1.2.12 | |
| anthropic | 1.8.0 | |
| duckdb | 1.5.5 | |
| hdbcli | 2.30.27 | |
| hana-ml | 2.30.26091800 | resolved against pandas 3.0.6; runtime compatibility unchecked until STAGE 3.3 |
| sentence-transformers | 6.1.0 | |
| torch | 2.14.0 | CUDA wheels installed; GPU driver currently unavailable, CPU used |
| pandas | 3.0.6 | major version 3 (copy-on-write default) |

Blueprint states no versions, so no major-version conflict with the blueprint exists.

## Assumptions to verify at data load
- Target field column names in `config.yaml` (`SALESGROUP`, `CUSTOMERPAYMENTTERMS`, `SHIPPINGCONDITION`,
  `HEADERINCOTERMSCLASSIFICATION`, `ITEMINCOTERMSCLASSIFICATION`) are taken from memory of the SALT schema. Verify against
  the downloaded tables before any code depends on them.

## Data acquisition findings (2026-09-24)
- **Source.** HF `SAP/SALT` is gated and this account is not yet authorised. The SALT-KG repo
  (`SAP-samples/salt-kg`, commit `ff9fb30754abdc987e924fe05dd59fc7f56476b9`) ships the SALT parquet files under `data/salt/`.
  All 8 HF parquet files (revision `e7ea0258c0d78fb337e6a1af11fa96e8baf06fe8`) match the SALT-KG copies by SHA-256.
  Initial exploration used an ad-hoc `git clone` (removed). **Final design (2026-09-24):** `scripts/download_data.py`
  fetches SALT from HF at the pinned revision (user accepted the gated terms 2026-09-24) and only 3 files from SALT-KG
  (`salt-kg.json`, `LICENSE`, `TDM_RESERVATION.txt`) from raw.githubusercontent.com at the pinned commit. Every file is
  SHA-256-verified against `config.yaml`.
- **OBKG format.** `data/salt-kg/salt-kg.json`: dict keyed by CDS view; each view has `fields[]` with
  `fieldName, fieldDescription, fieldType, fieldDetails, dataElementDescription, target_column`. Resolves the blueprint's
  STAGE 2.4.2 format risk.
- **Column names verified.** SALESGROUP, CUSTOMERPAYMENTTERMS, SHIPPINGCONDITION, HEADERINCOTERMSCLASSIFICATION,
  ITEMINCOTERMSCLASSIFICATION exist in `JoinedTables_*`. Header table uses INCOTERMSCLASSIFICATION (renamed HEADER... on join).
- **Splits.** Released files: train 2018-01-02..2020-06-30 (train + validation), test 2020-07-01..2020-12-31. Validation
  must be carved from train by date (2020-02-01..2020-06-30), as the blueprint table states.
- **Row counts: paper vs downloaded data.** Resolved 2026-09-25. Evidence below; online sources re-checked by the coder.

## Row counts: paper vs downloaded dataset (2026-09-25)

The downloaded dataset (HF `SAP/SALT` at `e7ea0258c0d78fb337e6a1af11fa96e8baf06fe8`) is the authoritative source for this
project (user decision, 2026-09-25). Paper = Klein et al. (2025), arXiv:2501.03413v1, the only version on arXiv.
Labels: **SOURCE** = a source states it verbatim; **COMPUTED** = derived by us, reproducible; **INFERENCE** = unsourced.

| Table | Paper (Sec. 2, p. 3) | Downloaded data (COMPUTED) |
|---|---|---|
| I_SalesDocument | 500,908 | 500,908 |
| I_SalesDocumentItem | 2,319,944 | 2,319,540 (train 1,916,685 + test 402,855) |
| I_Customer | 139,611 | 139,611 |
| I_AddrOrgNamePostalAddress | 1,788,887 | 1,788,887 |
| Merged flat table (JoinedTables) | 2,319,944 | 2,319,540 |

**SOURCE**
1. Paper Sec. 2 "Structure", p. 3 (https://arxiv.org/html/2501.03413v1#S2.p4): "a total of 500,908 sales orders
   (I_SalesDocument), which include 2,319,944 sales order items (I_SalesDocumentItem)" and "merged to form a single flat
   dataset containing 2,319,944 rows".
2. Paper App. A, Table 8, p. 8 (https://arxiv.org/html/2501.03413v1#A1.T8): SalesDocument unique values 500,908 in
   I_SalesDocument and 501,131 in I_SalesDocumentItem.
3. Paper App. A.4, p. 7 (https://arxiv.org/html/2501.03413v1#A1.SS4.p2): tables "joined together to create a flat
   structure, as described in List. 1". A.4 states no row count.
4. Paper Listing 1, lines 32-34, p. 9 (https://arxiv.org/html/2501.03413v1#lstnumberx32): "INNER JOIN I_SalesDocument ...
   ON SalesDocument.SalesDocument = SalesDocumentItem.SalesDocument". Lines 2-31 select no IncotermsClassification field.
5. HF commit `9f48fdd16e51d9058009139ffed6b09b34889543`, 2024-12-15 16:37 UTC, "Upload 4 files": unsplit
   `I_SalesDocumentItem.parquet`, 36,402,943 B (https://huggingface.co/datasets/SAP/SALT/commit/9f48fdd16e51d9058009139ffed6b09b34889543).
6. HF commit `ff0e0d5f4590399485ab3ac05b3144bc8a82f5c4`, 2024-12-19 08:53 UTC, "Upload 8 files": item file replaced
   (36,335,211 B) and train/test splits added (https://huggingface.co/datasets/SAP/SALT/commit/ff0e0d5f4590399485ab3ac05b3144bc8a82f5c4).
   Same change on GitHub, commit `714b78e5` "Updated data and added train/test splits"
   (https://github.com/SAP-samples/salt/commit/714b78e5d53b8bf48bb3c021d67a98dc9942eaaf).
7. Dataset card, README line 68 at `e7ea025`
   (https://huggingface.co/datasets/SAP/SALT/blob/e7ea0258c0d78fb337e6a1af11fa96e8baf06fe8/README.md):
   "01/11/2025: Updated paper (some results changed due to minor dataset changes, screenshots added to appendix)".
8. arXiv abs page (https://arxiv.org/abs/2501.03413): "[v1] Mon, 6 Jan 2025"; `.../2501.03413v2` returns HTTP 404.

**COMPUTED** (DuckDB 1.5.5; parquet footers read with `pyarrow.parquet.ParquetFile(...).metadata.num_rows` through
`huggingface_hub.HfFileSystem`, path `datasets/SAP/SALT@<commit>/<file>`)
- Item file at `9f48fdd1`: 2,319,944 rows, 501,131 distinct SALESDOCUMENT. At `e7ea025`: 2,319,540 rows, 500,908.
- Anti-join on (SALESDOCUMENT, SALESDOCUMENTITEM), old vs pinned: 404 rows removed, 0 added, 0 values changed.
- The 404 rows belong to 223 orders with no row in I_SalesDocument, in either version. 501,131 - 500,908 = 223.
- Header key sets identical between the 2 versions; I_Customer and I_AddrOrgNamePostalAddress files unchanged (same LFS oid).
- No parquet file changed after 2024-12-19 (every later commit is "Update README.md").

**INFERENCE (not established by any source)**
- That the "minor dataset changes" of source 7 are the 2024-12-19 removal.
- Why the 223 orders had no header row.
- Which data version the paper's Table 2 results were computed on. Matters when comparing our Arm A baseline to the paper.

**Not retrievable:** the NeurIPS 2024 TRL workshop PDF (https://openreview.net/forum?id=UZbELpkWIr, HTTP 403).

**Consequence:** `config.yaml` expects the downloaded counts (`dataset.tables.*.expected_rows`).

## Deviations
### D1, STAGE 2.3: expected row count is the downloaded count (user approved 2026-09-25)
- **Original spec:** "Reproduce the published join exactly ... giving **2,319,944 rows**", assert it in a test.
- **Done instead:** the join is reproduced (see "STAGE 2.3 join" below) and asserted at **2,319,540** rows, the count of
  the downloaded files. Evidence for the difference: section "Row counts" above.
- **Why:** the user takes the dataset SAP released at the pinned revision as the authoritative source.
- **History:** on 2026-09-25 a first version loaded the released tables without building the join, after the coder
  misread the user's "do not do any joined table" (the user meant the row-count question, not the blueprint join).
  Corrected the same day on the user's clarification.

## STAGE 2.3 join (2026-09-25)
- **Sources.** Join logic: Klein et al. (2025), App. A.4, Listing 1, lines 32-50, p. 9 (items INNER JOIN header on
  SalesDocument; LEFT JOIN I_Customer per partner role on Customer; LEFT JOIN I_AddrOrgNamePostalAddress per role on
  AddressID). Reference output: SAP's released `JoinedTables_{train,test}.parquet` at the pinned revision.
- **Why 2 sources.** Listing 1 as printed selects no IncotermsClassification field (lines 2-31), and 2 of the 5 target
  fields are incoterms. The released JoinedTables has both incoterms and `ADDRESSID_*`, but no Country/Region.
- **Implementation.** `queries/flatten_items.sql` builds DuckDB table `flat_items`: columns 1-28 = the released
  JoinedTables columns in their order; columns 29-36 = Listing 1's Country/Region columns (Listing 1 names, upper case);
  plus `split`. The 4 source tables and `joined_items` (the released join, as reference) are loaded as-is.
- **Checks (`check_join`).** Row count of `flat_items` = row count of `sales_document_item` (no dropped item, no fan-out
  from the 2 duplicate CUSTOMER keys 5508069095 and 1025999907, which 0 items reference). On the 28 released columns,
  `EXCEPT ALL` in both directions between `flat_items` and `joined_items` returns 0 rows (COMPUTED on the real data).
- **Split.** On `CREATIONDATE` (header), config ranges; validation carved from the released train file by date.
  Result: train 1,622,789 / validation 293,896 / test 402,855 (COMPUTED). SAP's released test file = our test range,
  row for row (check on `sales_document` and `joined_items`).
- **Dropped column.** `__index_level_0__` (pandas index written into the parquet files, not a data field).

### D2, STAGE 2.4.1: empty text '' treated as a missing value (user approved 2026-09-26)
- **Original spec:** W3C Direct Mapping, Section 2.1: "The direct mapping does not generate triples for NULL values."
- **Done instead:** `''` is treated like NULL (config `ontology.empty_string_is_missing: true`): no literal triple, and no
  reference triple when a foreign-key column is `''`.
- **Why:** SALT contains 0 NULLs; missing values are `''`. The shares match "Missing values (%)" in Klein et al. (2025),
  App. A, Table 8, p. 8 (COMPUTED match: SalesGroup 0.82, CustomerPaymentTerms 1.09, header Incoterms 0.66, item
  Incoterms 0.24, Region 80.11, Country 14.29, AddressRepresentationCode 100). Effect: 3,499,972 fewer triples.

### D3, STAGE 2.4.1: output split into schema file, instance file and store (user chose full data, 2026-09-26)
- **Original spec:** "Emit Turtle to `ontology/salt_direct.ttl`."
- **Done instead:** `ontology/salt_direct.ttl` holds the OWL schema only (small, version-controlled);
  `data/rdf/salt_direct_abox.ttl` holds all rows (git-ignored, several GB); both are bulk-loaded into the on-disk
  pyoxigraph store `data/oxigraph/`.
- **Why:** the user chose to map the full dataset (option B). 52.9M triples do not fit rdflib or pySHACL in memory
  (about 9 GB free); pyoxigraph streams them ("without keeping it all into memory", pyoxigraph 0.5.11 docs, `Store.bulk_load`).

## STAGE 2.4.1 direct mapping (2026-09-26)
- **Sources (verified).** Instances: W3C "A Direct Mapping of Relational Data to RDF" (Arenas et al. 2012), Section 3
  (table IRI, row node `Table/K1=v1;K2=v2`, literal property `Table#col`, reference property `Table#ref-col`; NULL gives no
  triple). Schema: Sequeda, Arenas and Miranker (2012), arXiv 1202.3667v3, Section 4.2 ("a class is any relation that is
  not a binary relation"; "a foreign key represents an object property from the entity containing the foreign key
  (domain) to the referenced entity (range)"; every attribute a datatype property with domain). W3C IRIs are used in both
  layers. Extension: `rdfs:range` of datatype properties from R2RML Section 10.2 (text -> xsd:string, DATE -> xsd:date,
  TIME -> xsd:time); Sequeda et al. leave datatypes out (their Section 8).
- **Keys.** Klein et al. (2025), Figure 1, p. 2: "Primary keys are highlighted in bold letters and with a key symbol.
  Foreign keys interconnecting tables." Declared in `config.yaml` under `ontology.relations`.
- **Types.** Figure 1 marks CreationDate "date" and CreationTime "time". COMPUTED: all CREATIONDATE timestamps are at
  midnight; all CREATIONTIME values are UTC. Written as `xsd:date` and `xsd:time` with canonical `Z`.
- **Known key violation.** I_Customer: 2 CUSTOMER values occur twice (5508069095, 1025999907). Under the direct mapping
  both rows share 1 node, which then has 2 ADDRESSID values. Sequeda et al. (2012), Section 5.3, Example 2: with a violated
  primary key "the resulting RDF graph is consistent", i.e. the mapping does not expose it. Not flagged in the graph;
  to be reported by the STAGE 2.4.4 SHACL shapes.
- **Checks.** SQL-computed triple counts (independent of the generator) = triples written; store size = schema + distinct
  instance triples; 0 dangling references; round trip of 200 random rows per relation from store vs DuckDB (information
  preservation, Sequeda et al. 2012, Theorem 1). Conformance tests: W3C Section 2.1 example graph; W3C Section 2.3 and
  R2RML Section 7.3 IRI examples.
- **Full build (2026-09-26, COMPUTED).** Schema 119 triples; instances 52,948,707 triples (3.39 GB Turtle, 247 s);
  store 52,948,822 triples = 119 + 52,948,703 distinct (6.4 GB, 263 s); round trip 200 rows per relation: 0 mismatches;
  wall time 8 min 42 s; peak memory 2.5 GB. SPARQL check: `cust:ADDRESSID` has 2 values for exactly the 2 duplicated
  customers.
- **Base IRI** `http://example.org/salt/`, as in the lecture (example.org is reserved for documentation, RFC 2606).
- **Note for STAGE 2.4.2.** Properties are per table (`I_SalesDocument#INCOTERMSCLASSIFICATION` vs
  `I_SalesDocumentItem#INCOTERMSCLASSIFICATION`); the enrichment must attach to these IRIs.

## Blueprint revision 2026-09-28 (PI with the user) and STAGE 2.4.2 status
- **Revision read and adopted.** STAGE 2.4.2 corrected from the actual SALT-KG file; application components and
  value-help references recovered from SAP's Cloudification Repository (`SAP/abap-atc-cr-cv-s4hc`, Apache-2.0,
  commit 3ff3101f) and verified 22/22 (`reports/verification_additional_sap_sources.md`); provenance tiers in
  `PROVENANCE.md`; Gate A moved to the entry of 2.4.2; 5 binding recommendations (2.4.2b-g).
- **Done (steps 1-2 of the 2.4.2 sequence):** enriched inputs vendored to `data/raw/salt-kg-enriched/` (SHA-256
  pinned in `config.yaml`, `obkg.enriched_files`); vendored builder in `scripts/vendor/` (kept verbatim, excluded from
  lint). **Integrity gate: 6,955 values compared, 0 mismatches.** `scripts/gate_a_dump_descriptions.py` wrote
  `reports/gate_a_field_descriptions.md` (5 scored columns in full; 990 fields; 639 with a description; 0 parse
  failures).
- **STOPPED (step 3): waiting for the user's Gate A verdict below.** No enrichment code is written until then.

## Conflicts C1-C7: resolved 2026-09-29
Adjudicated by the PI with the user; blueprint section "2.4.2 ADJUDICATION of the Coder's 7 conflicts" (all accepted,
binding, overriding earlier 2.4.2b-g text). Verified by the coder where checkable:
- **C1** exact `fieldName == target_column`; `_` association records never enrich a datatype property (already the
  rule in `obkg.find_field`). **C2** per-table IRIs kept; link to SAP with `salt:sapFieldIRI`. **C5** SAP wording
  verbatim (already in `config/ddic_types.yaml`). **C7** 2,319,540 in every assertion; the paper's 2,319,944 quoted with
  "(as published; our pinned revision has 2,319,540, see D1)".
- **C3** record `objNodeTypes` only for the 3 views with exactly 1. Coder re-check: 1,954 entries, 1,120 unique, the 2
  address lists set-identical (first order difference at position 14), 22 names contain "address", 1,348 labelled,
  `I_ADDRESS_2` has `ADDRESSOBJECTTYPE`; paper Section 2, p. 3 ("These nodes reference a shared set of higher-level
  objects") and Appendix B Table 3, p. 7 verified in the local PDF. SAP Help's `@ObjectModel.sapObjectNodeTypeReference`
  quotes: **not re-verified by the coder** (help.sap.com redirects to a login); the decision does not depend on them.
- **C4** applied: `ADDRESSID_*` -> `I_CUSTOMER.ADDRESSID` in `config/kg_aliases.yaml` (all 9 aliases resolve).
- **C6** done 2026-09-29: `scripts/build_business_context.py` + `src/salt_ctx/business_context.py` (MIT), inputs pinned
  by commit and SHA-256, third-party script and artifacts deleted after the equivalence check (PROVENANCE.md).

## Conflict C8: resolved 2026-09-29 (option B, binding)
- Field classification comes from `salt_kg_business_context.json`, per column: 24 of 31 carry reference views; the 7
  without are identifiers and dates. Never read `valueHelp` from a field record.
- The rewrite emits a corrected enriched file: `valueHelp` only where `fieldName == target_column` and the column is in
  that view's SALT table: 23 records (was 72).
- One-time equivalence test passed: rebuild = third-party artifact except 49 frozen removals; then both third-party
  files deleted. Component values tested directly against SAP's pinned file.
- Observation: the 2 incoterms field records carry no `valueHelp` in either version (the per-column file names them
  HEADER/ITEMINCOTERMSCLASSIFICATION); their reference views are in the per-column file, the source per part 1.

## STAGE 2.4.2b-g enrichment (2026-09-29; updated for C9 and C10 the same day)
- `src/salt_ctx/enrichment.py`, `scripts/build_enrichment.py` -> `ontology/salt_enriched.trig`, 1,014 quads,
  sha256 `62e2706e...2802` (deterministic: identical on rebuild). Named graphs (config `obkg.provenance_graphs`):
  `urn:salt:sap-primary` 662, `urn:salt:convention-based` 231, `urn:salt:derived-from-data` 121. No third-party graph
  remains (C10).
- 31 per-table properties (C2) carry label, full comment, Definition/Use sections, data element, ABAP type, SAP DDIC
  label + source URL, `salt:sapFieldIRI`; `salt:provenance "sap-primary"` + SALT-KG repo/commit. The SALT-KG field
  descriptions are put in the `sap-primary` tier (SAP-samples repository, pinned commit); the blueprint's tier table
  does not list them explicitly.
- 6 properties have no Definition/Use because SALT-KG's `dataElementDescription` is empty for them (CREATIONDATE,
  BILLTOPARTY, ADDRESSID, COUNTRY, REGION, ADDRESSREPRESENTATIONCODE of the address table). Omitted per 2.4.2f.
- Class hierarchy SDSLS < SD, LOMDBP < LO, BCSRVADR < BC; table classes under their component; all 6 codes named from
  SAP release notes with document and page (C10). Object node type on 3 classes (C3). No `objNodeTypeDesc`.
- Reference views (`salt:hasReferenceView`, value-help nodes) kept on all columns that have them, identifiers included.
- Field kind (C9): 18 `codeList`, 13 `identifier`, 0 unclassified, with `salt:trainCardinality`.
- Adaptation, not a deviation: blueprint 2.4.2g is written for rdflib; `tests/test_provenance.py` uses pyoxigraph (the
  project's RDF library), reading the union of the named graphs. 1 guard added (a test that finds no
  provenance-bearing triple fails instead of passing vacuously).

## Conflicts C9 and C10: resolved 2026-09-29 (blueprint adjudication after 2.4.2d, both upheld)
- **C9:** field kind = `codeList` iff reference views AND training-split cardinality <= 2,000
  (`max_code_list_cardinality`, `cardinality_split: train` in `config/business_context.yaml`); tier
  `derived-from-data`. Coder's check: on the training split alone (1,622,789 rows) the result is the blueprint's
  18/13 over the 31 per-column names; the 6 named columns move to `identifier`, nothing else. The blueprint's
  cardinality table was measured on `JoinedTables_train.parquet` = train + validation (1,916,685 rows): its
  figures (543, 13,155, 164,358, 411,966) reproduce exactly on train + validation; train alone gives 501, 11,940,
  145,463, 340,492 ('' not counted, D2). The gap holds either way. Observation: ADDRESSREPRESENTATIONCODE has 0
  non-empty training values but reference views, so it is `codeList` with an empty observed set; not a target.
- **C10:** names from SAP release notes (ECC 6.0), verified by the coder with pdftotext: all 6 strings on the stated
  pages (PDF p. 1 cover, p. 3 table of contents). BC = "Basis Components". Tier `sap-primary` with
  `salt:sourceDocument`/`salt:sourcePage`/`salt:sourceUrl`. PROVENANCE.md corrected, including the reference-view
  counts (48 attachments, 43 distinct views; 23/15/10 attachments by role, 19/14/10 distinct views).
- **Not applied, with reason:** the adjudication asks to change `tests/test_obkg.py:225`. That test builds a made-up
  view with `applicationAreaName=None` to test the Gate A report's "no name" branch; it does not read BC's real
  value, and the branch still exists (10 of 12 reference-view components have no name). Kept unchanged.
- **Stale statement in the release message:** "Gate A is still unrun and still blocks enrichment." Gate A was run by
  the user on 2026-09-29, PASS 4/4 (section Gate results below).

## Conflict C11: resolved 2026-09-29 (blueprint adjudication C11, option b)
- **Decision:** value lists and the precedent index use the **training split alone** (blueprint line 183; 2.4.2e,
  2.4.4, 2.5 unchanged). Pruning mode per field: hard only if the train-only test ceiling is >= 0.99; otherwise
  **soft** (re-rank, never remove; recall 1.0 asserted by `test_soft_pruned_fields_never_remove_a_candidate`).
  Soft: SALESGROUP (0.93947), SHIPPINGPOINT (0.98928). Hard: SALESOFFICE, both incoterms, SHIPPINGCONDITION,
  CUSTOMERPAYMENTTERMS, PLANT (tightest, 0.99342).
- **Gate B (blueprint decision table):** 0.98 per field on the hard-pruned **scored** fields. With
  `evaluation.target_fields` (5 fields) these are 4: CUSTOMERPAYMENTTERMS, SHIPPINGCONDITION, HEADER- and
  ITEMINCOTERMSCLASSIFICATION. The agent's release message says "5 hard-pruned fields"; the blueprint table says
  "every hard-pruned scored field" (= 4). To confirm when Gate B is built.
- **Coder's check:** SALESGROUP ceiling on validation with train-only lists = 0.98414 (4,660 of 293,896 rows
  unreachable), as stated. C9 classification unchanged (18/13). The agent also accepted both coder corrections
  (`tests/test_obkg.py:225` kept; Gate A status) and fixed 2.4.4's row count to 2,319,540.
- **Code impact now:** none. 2.4.2 already measures on the training split; soft/hard pruning belongs to 2.4.4 and
  the reasoner, not yet built.
- Record of the conflict as raised:
- **C11 (raised 2026-09-29): C9b's recall ceilings use train + validation; on the training split alone SALESGROUP's
  ceiling is below the 0.98 guardrail.** Closed-set recall ceiling = share of test rows whose gold value appears in
  the candidate source. Measured by the coder on `flat_items` (402,855 test rows):

  | Target | ceiling, train only | ceiling, train + validation |
  |---|---|---|
  | SALESGROUP | **0.93947** (24,386 unreachable) | 0.98244 (7,075) |
  | SHIPPINGPOINT | 0.98928 | 0.99342 |
  | CUSTOMERPAYMENTTERMS | 0.99665 | 0.99665 |
  | PLANT | 0.99342 | 0.99765 |
  | SHIPPINGCONDITION | 0.99711 | 0.99970 |
  | HEADER/ITEMINCOTERMSCLASSIFICATION | 0.99995 | 1.00000 |
  | SALESOFFICE | 1.00000 | 1.00000 |

  The blueprint's C9b table matches the train + validation column exactly. Blueprint line 183 and 2.4.2e/2.4.4
  ("training split only") define train as 2018-01-01 to 2020-01-31, validation separately. If `sh:in` lists and the
  precedent index use the training split as written, Gate B (per-field, 0.98, C9b) fails on SALESGROUP by
  construction, before any pruning. Needs a decision: (a) the candidate source is train + validation (validation is
  not test, so no test leakage, but validation then cannot be used for tuning), or (b) train only, and Gate B's
  SALESGROUP reading is judged against its 0.939 ceiling, or (c) other. 

## Conflicts pending reconciliation
None.

## Gate results
(STAGE 2.6 — written by the user only.)
### Gate results — Gate A (descriptions)

Run by: Nguegnang · Date: 2026-09-29

| #  | Field                   | Q1 other field? | Q2 rule? | Q3 values? | Any yes? |
|----|-------------------------|-----------------|----------|------------|----------|
| 1  | SalesGroup              |   yes           |   yes    |  yes       |  yes     |
| 2  | CustomerPaymentTerms    |   yes           |  yes     |  yes       |  yes     |
| 3  | ShippingCondition       |    yes          |  yes     |  yes       |  yes     |
| 4  | IncotermsClassification |  yes            |  yes     |  yes       |  yes     |

**Fields with at least one yes:** 4 / 4

**VERDICT:** PASS 

**Notes:** The fields description capture useful details for the ontology


## Conflicts pending reconciliation
None.
