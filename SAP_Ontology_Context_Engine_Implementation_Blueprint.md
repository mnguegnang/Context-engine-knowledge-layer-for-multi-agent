# Implementation blueprint: ontology grounded context engine over SALT / SALT-KG

**Prepared by:** ai-research-scientist (Principal Investigator)
**For:** ml-genai-coder
**Date:** 2026-09-23
**Workspace:** `/home/nguegnang/Documents/Industrial_projects/SAP_Ontology_AgenticAI`
**Language:** Python. Every component in the stack (`rdflib`, `hdbcli`, `hana_ml`, LangGraph,
`sentence-transformers`, DuckDB) is Python.

---

## 0. What this system is, and what it is for

The user is building a **context engine**: a semantic layer over SAP enterprise tables that
supplies business meaning to AI agents at prediction time. A multi agent system consumes that layer
to complete missing fields on sales orders.

**This is a learning and portfolio project, not a research contribution.** Do not optimise for
novelty. Optimise for a correct, measured, well documented system that a reader can verify. The
user holds a PhD in mathematics and is new to ontology engineering, so code should be readable and
commented at the level of intent rather than syntax.

### The argument the system rests on

1. `Klein and Hoffart (2026)` (arXiv:2606.29091) prove that values-only classifiers are bounded at
   0.49 Bayes error on legal versus rule-violating database states whose 1-way and 2-way marginals
   agree to total variation below 0.02. The rules are **absent** from the values, so a semantic
   layer is necessary.
2. `Mulang' et al. (2026)` (arXiv:2601.07638) publish a business ontology over exactly this dataset
   and gain at most **+0.03 mean reciprocal rank** by embedding all descriptors into one vector,
   compressing by PCA, and appending it **identically to all 2,319,944 rows**. A feature with zero
   variance across rows carries no row-specific signal.
3. Therefore: retrieve the ontology **per row, at prediction time, conditioned on the target
   field**. That is the entire thesis of the build.

### Non-negotiables

- 🛑 **STAGE 2.6 is a HARD STOP.** It holds 2 gates that the **user runs personally**. The Coder
  builds the 2 scripts, delivers the reports, and then halts until the user writes a verdict for
  both into `Project_Notes.md` under "Gate results". Proceeding to STAGE 3 without both verdicts is
  the single worst deviation available in this build, because it risks producing an entire
  evaluation that looks valid and is not.
- STAGE 2.5 acceptance thresholds are **frozen** once STAGE 3 begins. Changing them after seeing
  results is a deviation that must be logged in `Project_Notes.md` with justification.
- The LLM **never writes raw SPARQL or SQL that gets executed.** Parameterised templates only. See
  STAGE 4 for the reasoning.
- Every stage records its licence and provenance decisions. Do not discover a licence problem at
  review.

---

## STAGE 1 — Environment and strict versioning

### 1.1 Hardware and cost envelope

| Tier | Where | Used for | Cost |
|---|---|---|---|
| 0 | Local laptop | Ontology, SPARQL, DuckDB, agents, all experiments | 0 |
| 1 | SAP HANA Cloud **free tier** (16 GB, 1 vCPU, 80 GB) | SQL layer, `hana_ml`, vector engine probe | 0 |
| 2 | SAP HANA Cloud **paid, 3 vCPU / 45 GB** | Knowledge Graph Engine port, property graph, demo | Metered, bounded hours |
| 3 | SAP AI Core (optional, STAGE 6) | `sap-rpt-1-oss` arm, generative AI hub | Metered |

**Hard constraint, verified 2026-09-23:** SAP documentation states that JSON document store,
**triple store**, and script server require 3 vCPUs and 45 GB and are unsupported on free tier. The
triple store backs the Knowledge Graph Engine. **KGE cannot run on the free tier.** Do not attempt
it; build against a local triple store and port at STAGE 6.

No GPU purchase is required. LLM inference is API based.

### 1.2 Stack

```
Python 3.11
uv                      # dependency resolution and lockfile
duckdb                  # relational layer, 2.3M rows, local
rdflib                  # RDF graph construction and serialisation
pyoxigraph              # local SPARQL 1.1 endpoint (Tier 0 triple store)
pyshacl                 # SHACL validation
sentence-transformers   # embeddings, CPU
langgraph               # agent orchestration, stateful
anthropic               # LLM client
pandas, pyarrow         # data handling
hdbcli, hana-ml         # SAP HANA connectivity (Tier 1 and 2)
pytest, ruff, mypy, bandit, black
rliable                 # IQM and stratified bootstrap CIs
```

### 1.3 Version pinning instruction

**I have not verified current version numbers for these libraries and will not invent them.** A
stale pin written by me is worse than no pin.

**The Coder must:**
1. Resolve the environment with `uv pip compile pyproject.toml -o requirements.lock`.
2. **Commit the lockfile.**
3. Record the resolved versions of `rdflib`, `pyoxigraph`, `pyshacl`, `langgraph`, `anthropic`,
   `duckdb`, and `hdbcli` in `Project_Notes.md` under "Resolved environment".
4. Flag any library whose major version differs from what this blueprint assumes.

Reproducibility is satisfied by the committed lockfile, not by numbers in this document.

### 1.4 Models

| Role | Model | Licence | Why | Verified |
|---|---|---|---|---|
| Embeddings | `BAAI/bge-m3` | MIT | ~3,000 short texts (990 fields + 1,954 object types). CPU, minutes. 37M downloads. | HF search 2026-09-23 |
| Decider (bulk) | `claude-haiku-4-5` | Commercial API | $1.00 / $5.00 per 1M tokens, 200K context. Ranks a **pre-pruned** candidate set. | Pricing table 2026-06-24 |
| Orchestrator / dev | `claude-opus-5` | Commercial API | $5.00 / $25.00 per 1M. Low volume. | Same |
| Optional arm | `SAP/sap-rpt-1-oss` | **Apache 2.0** | SAP's own tabular in-context learner. Unevaluated on SALT-KG. Authors suggest 80 GB VRAM for best config. | HF fetch 2026-09-23 |

**Model selection note:** the MCP tool `search_huggingface_hub` returns `parameter_count: null` for
every model, so its `max_parameters` filter is **inert**. Verified: `max_parameters=1e9` returned
Llama-3.1-8B. Derive size from the model id and card. Do not trust that filter.

**Design point worth stating in the README:** Haiku is chosen for the bulk Decider on purpose. By
the time it runs, the constraint reasoner has already pruned the candidate set using the ontology.
If the context engine works, a small model should suffice, and demonstrating that is a result. If
Haiku degrades badly, that is diagnostic about the context engine. Run both on a 100-item slice at
STAGE 3 and let measurement decide.

---

## STAGE 2 — Data, state, and context pipeline

### 2.1 Provenance and licensing (mandatory, read before writing code)

| Asset | Source | Licence | Permits this deployment? |
|---|---|---|---|
| SALT | `github.com/sap-samples/salt`, `huggingface.co/datasets/SAP/SALT` | **CC-BY-NC-SA 4.0** | Research/portfolio yes. Commercial **no**. |
| SALT-KG (OBKG) | `github.com/SAP-samples/salt-kg` | **CC-BY-NC-SA 4.0** + explicit TDM reservation against commercial text and data mining | Same, and stricter |
| `BAAI/bge-m3` | Hugging Face | MIT | Yes |
| `SAP/sap-rpt-1-oss` | Hugging Face | Apache 2.0 | Yes |

**Share-alike propagates.** The ontology you generate is a derivative of SALT-KG and inherits
CC-BY-NC-SA 4.0. State this in the repository `LICENSE` and `README`.

**✅ RESOLVED by the user, 2026-09-23.** The project is a portfolio showcase. There is no
commercial deployment of the system or of any part of it. The non-commercial clause and the TDM
reservation are therefore satisfied. No further licence escalation is required. (This unblocks the
licence question only. STAGE 2.6 remains a hard stop for separate reasons.) The `LLMBackend`
protocol in STAGE 4 stays in place for engineering reasons, not licensing ones.

**Two obligations survive the resolution, and both are concrete deliverables.**

1. **BY, attribution.** The `README.md` must credit both datasets by full author list, title, year,
   arXiv identifier, and repository URL. `Klein et al. (2025)` for SALT and `Mulang' et al. (2026)`
   for SALT-KG.
2. **SA, share-alike, and it splits the repository in two.** A portfolio project is published, so
   the derived ontology is distributed. Set licensing per artifact:

   | Artifact | Licence | Why |
   |---|---|---|
   | `src/`, `tests/`, notebooks, FastAPI service | MIT or Apache 2.0, user's choice | Original work, not a derivative of SALT |
   | `ontology/*.ttl`, `data/`, derived indices, results tables containing SALT values | **CC-BY-NC-SA 4.0** | Derivative of SALT-KG; share-alike propagates |

   Place a `LICENSE` at the repository root for the code and a separate `ontology/LICENSE` and
   `data/LICENSE` for the derivatives. Say so explicitly in the `README`. Getting this split right
   is itself a portfolio signal, because most published ML repositories get it wrong.

### 2.2 PII and data minimisation

SALT was anonymised by SAP before release. Do not rely on that alone when data leaves the machine.

Before any row enters an LLM prompt:
1. Replace customer identifiers with **stable pseudonyms** (`CUST_0001`), held in a local map that
   never leaves Tier 0.
2. Replace product identifiers with pseudonyms unless the product string itself carries semantic
   content the model needs. Measure whether it does; do not assume.
3. Drop address free-text. Keep country and region codes only.
4. Assert in a unit test that **no raw identifier from the source tables appears in any prompt**.
   This is a deterministic check and it must pass in CI.

### 2.3 Relational layer

Load the 4 tables into DuckDB. Reproduce the published join exactly: normalise through foreign keys
and flatten to item level, giving **2,319,944 rows**.

Reproduce the temporal split exactly as published (`Klein et al. (2025)`, Section 2):

| Split | Range |
|---|---|
| Train | 2018-01-01 to 2020-01-31 |
| Validation | 2020-02-01 to 2020-06-30 |
| Test | 2020-07-01 to 2020-12-31 |

**Assert the row count and the split boundaries in a test.** If they do not match the paper, stop
and report before proceeding. Every downstream number depends on this.

### 2.4 Ontology construction

This is the user's primary learning objective. Build it, do not download a finished graph.

**Step 2.4.1 — direct mapping.** Apply W3C direct mapping rules (`Sequeda et al. (2012)`): table to
class, row to individual, column to property, foreign key to object property. Emit Turtle to
`ontology/salt_direct.ttl`.

**Step 2.4.2 — semantic enrichment from the OBKG. CORRECTED 2026-09-28 after inspecting the
actual file.** The original version of this step was written from Figure 1 of
`Mulang' et al. (2026)`, which renders SAP's *internal* Enterprise Metadata Knowledge Graph. The
released `salt-kg.json` is a narrower extract. Two attributes the earlier example showed do not
exist in it. Measurements below are from `data/raw/salt-kg/data/salt-kg/salt-kg.json`, 952 KB.

**What the file actually contains.** 5 views (`I_SALESDOCUMENT`, `I_SALESDOCUMENTITEM`,
`I_CUSTOMER`, `I_ADDRORGNAMEPOSTALADDRESS`, `I_ADDRESS_2`), 990 field records, 7 keys per field:
`uri`, `fieldName`, `fieldDescription`, `fieldType`, `fieldDetails`, `dataElementDescription`,
`target_column`.

| Attribute | Status | Action |
|---|---|---|
| `dataElementDescription` | **The payload.** Non-empty on 639 of 990. Holds the long business definition | Source of `rdfs:comment` |
| `fieldDescription` | Short label only, e.g. `"Sales Group"` | Source of `rdfs:label` |
| `fieldType` | ABAP CDS notation, e.g. `abap.char`. 15 distinct values, 324 empty | Map via the table below |
| `target_column` | Set on 63 of 990. The only link to our columns | Join key |
| `fieldDetails` | **Empty in all 990 records** | Do not model it |
| `objNodeTypes` | Only `name` and `label`. 1 entry for the 3 sales/customer views; 1,954 for each address view | Model `name` and `label`, nothing more |
| **`applicationArea`** | **ABSENT.** 0 occurrences of `SD-SLS`, `appArea`, `applicationArea`, `applicationComponent`, `SD-`, `LO-` in the entire file | **DROP.** See below |

**On `applicationArea`: dropped, with the reasoning recorded.** It is SAP's Application Component
Hierarchy code (`SD-SLS` = Sales, under SD = Sales and Distribution). That hierarchy lives in SAP
system metadata and is not published in any SALT-KG artifact. Obtaining it would need an SAP system
or hand-annotation from a third-party mirror. It is also 1 coarse label per view, so at most 5
distinct values across 2.3 M rows, which gives it no row-conditional discriminative power. Emitting
it is not worth the provenance debt. **If the user later wants it, it is 5 hand annotations and each
must carry `salt:provenance "hand-annotated"`, the source URL, and the date. It must never be
presented as derived from SALT-KG.**

**On `fieldType`: map it from an authoritative SAP source.** The values are ABAP CDS built-in type
notation, `abap.<ddic type>`. Descriptions below are SAP's own, from the ABAP Keyword Documentation
page "Overview of All Built-In Dictionary Types". Do not use the string "Char String" from the
paper's figure; it is not what SAP's documentation says.

| `fieldType` | n | DDIC type | SAP's description |
|---|---|---|---|
| `abap.char` | 522 | CHAR | String (fixed-length character field) |
| *(empty)* | 324 | n/a | **Emit no type triple** |
| `abap.dats` | 49 | DATS | Date in the format YYYYMMDD |
| `abap.numc` | 31 | NUMC | Numeric text (digits only) |
| `abap.curr` | 14 | CURR | Currency field in BCD format |
| `abap.dec` | 13 | DEC | Packed number in BCD format |
| `abap.quan` | 12 | QUAN | Quantity field in BCD format |
| `abap.unit` | 8 | UNIT | Unit key of a quantity field |
| `abap.utclong` | 4 | UTCLONG | Time stamp, exact to 100 ns |
| `abap.cuky` | 3 | CUKY | Currency key for currency fields |
| `abap.lang` | 3 | LANG | Language key |
| `abap.tims` | 2 | TIMS | Time in the format HHMMSS |
| `abap.int2` | 2 | INT2 | 2-byte integer |
| `abap.int8` | 2 | INT8 | 8-byte integer |
| `abap.fltp` | 1 | FLTP | Binary floating point number |

Store both: `salt:abapType "abap.char"` verbatim for traceability, and
`salt:ddicTypeLabel "String"` for the prompt.

**How many fields to enrich: 31, not 63, and not 990.** The 990 describe the full CDS views, which
are far wider than the released extract. Measured coverage of our actual data:

| Source table | Parquet columns | Covered by a `target_column` | Of those, with a long definition |
|---|---|---|---|
| `I_SalesDocument` | 15 (14 real + `__index_level_0__`) | 14 | 13 |
| `I_SalesDocumentItem` | 12 (11 real) | 11 | 9 |
| `I_Customer` | 3 (2 real) | 2 | 1 |
| `I_AddrOrgNamePostalAddress` | 5 (4 real) | 4 | 0 |
| **Total** | **35 (31 real)** | **31 of 31 = 100%** | **23** |

**Coverage of the real columns is complete.** Drop `__index_level_0__`, a pandas artifact.

**6 columns in `JoinedTables` need a documented alias**, all verified to resolve:

| Joined column | Resolves to | Definition length |
|---|---|---|
| `HEADERINCOTERMSCLASSIFICATION` | `I_SALESDOCUMENT.INCOTERMSCLASSIFICATION` | 569 chars |
| `ITEMINCOTERMSCLASSIFICATION` | `I_SALESDOCUMENTITEM.INCOTERMSCLASSIFICATION` | 569 chars |
| `ADDRESSID_SOLDTOPARTY` | `I_ADDRORGNAMEPOSTALADDRESS.ADDRESSID` | 0 (short label only) |
| `ADDRESSID_BILLTOPARTY` | same | 0 |
| `ADDRESSID_PAYERPARTY` | same | 0 |
| `ADDRESSID_SHIPTOPARTY` | same | 0 |

Put these in `config/kg_aliases.yaml` with a comment explaining each. After aliasing, 28 of 28 real
joined columns are covered.

**Deduplicate.** Some `target_column` values appear twice, e.g. `BILLTOPARTY`,
`ADDRESSREPRESENTATIONCODE`, `REGION`, `COUNTRY`. Keep the record with the longest
`dataElementDescription` and assert in a test that 1 property receives at most 1 `rdfs:comment`.

**Parse the description into sections.** `dataElementDescription` is structured, for example
`"# VKGRP  ### Definition ... ### Use ... ### Example ... ### Procedure ..."`. The leading token is
the ABAP data element name, worth keeping as `salt:dataElement "VKGRP"`. For the agent prompt use
**Definition and Use only**; Use is where the cross-field references live. Drop Example and
Procedure to save tokens, but keep the full text in the graph.

**Corrected target Turtle:**

```turtle
salt:SALESGROUP a owl:DatatypeProperty ;
    rdfs:label    "Sales Group" ;
    rdfs:comment  "A group of sales people who are responsible for processing sales of certain
                   products or services. Use: By using sales groups you can designate different
                   areas of responsibility within a sales office ..." ;
    salt:dataElement    "VKGRP" ;
    salt:abapType       "abap.char" ;
    salt:ddicTypeLabel  "String" ;
    salt:belongsToView  salt:I_SALESDOCUMENT ;
    salt:objectNodeType salt:SalesDocument ;
    salt:targetColumn   "SALESGROUP" .
```

Note what is gone: no `applicationArea`, no `fieldType "Char String"`, no `fieldDetails`.

**UPDATE 2026-09-28: the missing attributes were recovered and verified. Consume the enriched
file.** `applicationArea` and value-help metadata, which the paper describes and the release omits,
were reconstructed from SAP's Cloudification Repository. I verified 22 of 22 claims against that
source independently; the audit is `reports/verification_additional_sap_sources.md`. The 5
recommendations below are binding.

### 2.4.2 ORDERING CORRECTION 2026-09-28

The original blueprint put **both** gates at STAGE 2.6, after the evaluation spec. That was wrong for
Gate A. Gate A only needs the OBKG parsed, so placing it at 2.6 delays a 30 minute check behind all
of STAGE 2.4 and 2.5, and risks building the ontology against a target field list the gate might
reject.

**Corrected placement:**

| Gate | Needs | Runs at |
|---|---|---|
| **Gate A**, descriptions | The OBKG file, parsed | **Entry to 2.4.2. Its dump script is the FIRST thing the Coder builds in this stage** |
| **Gate B**, pruning recall | Ontology through 2.4.3 plus value-help data | **STAGE 2.6**, unchanged |

**Coder sequence for STAGE 2.4.2, in this order and no other:**

1. Run the integrity gate in 2.4.2a. If it fails, stop.
2. Write `scripts/gate_a_dump_descriptions.py` and produce
   `reports/gate_a_field_descriptions.md`.
3. 🛑 **STOP. Hand the report to the user and wait for the Gate A verdict in `Project_Notes.md`.**
   Do not write any enrichment code while waiting.
4. On receiving the verdict, apply the scoped field list it implies, then build 2.4.2b to 2.4.2g.

**Why the report file must exist even though the PI already read the 4 descriptions aloud in
conversation.** A gate verdict whose evidence lives only in a chat transcript has no provenance. For
this project of all projects, that is unacceptable. The report is the citable artifact; the
conversation is not. Build it.

### 2.4.2 ADJUDICATION of the Coder's 7 conflicts, 2026-09-29

All 7 raised by `ml-genai-coder` are **ACCEPTED**. Each was re-verified by the PI against the file
rather than taken on report. C1 is more serious than the Coder stated. The Coder's proposals become
binding; the earlier text in 2.4.2b to 2.4.2g is overridden where it conflicts.

#### C1 ACCEPTED, and it was a corruption bug in my instruction

Verified: **no `fieldName` occurs twice in any view.** What repeats is `target_column`, because CDS
**associations** carry one too. Association records are prefixed `_` (`_SALESGROUP`,
`_SHIPPINGCONDITION`). **28 of the 63 linked records are associations, so real fields number 35.**

My rule "keep the record with the longest `dataElementDescription`" would have actively corrupted the
graph. Three associations point at a column that is not theirs:

| Association | Its `target_column` | Its desc | The real field's desc |
|---|---|---|---|
| `_PRICELISTTYPE` | `SALESDOCUMENT` | **720 chars** | `SALESDOCUMENT`, 84 chars |
| `_SUBSEQUENTPROCFLOWDOCITEM` | `SALESDOCUMENTITEM` | 0 | `SALESDOCUMENTITEM`, 96 chars |
| `_CUSTOMERHIERARCHYNODE` | `CUSTOMER` | 0 | `CUSTOMER`, 118 chars |

On `SALESDOCUMENT` the longest-description rule picks `_PRICELISTTYPE` and **attaches the price list
type definition to the sales document number**. Silent, plausible-looking, wrong.

**Binding rule:** a record enriches a property only when `fieldName == target_column`. Discard
`_`-prefixed records from datatype-property enrichment. **Assert this in a test**: no property may
receive an `rdfs:comment` from a record whose `fieldName` differs from its `target_column`.

**Opportunity my blueprint missed.** Those 28 association records are CDS associations, meaning
foreign-key navigations. They are the natural source for **`owl:ObjectProperty` declarations**, which
is exactly the ontological depth `Mulang' et al. (2026)` say is absent. Model them as object
properties in a separate step, never as sources of field descriptions. Optional, after Gate B.

#### C2 ACCEPTED

`salt:SALESGROUP` was wrong. All 4 scored fields exist in **both** `I_SALESDOCUMENT` and
`I_SALESDOCUMENTITEM`, so a global name collides. The committed ontology's per-table form,
`salt:I_SalesDocument#SALESGROUP`, is also what W3C Direct Mapping prescribes and what
`Sequeda et al. (2012)` formalise, so it is correct by the standard this blueprint already cites.

**Binding:** keep per-table property IRIs. Link each to SAP's field IRI, for example
`salt:sapFieldIRI <http://schema.sap.com/s4/I_SALESDOCUMENT/Field/SALESGROUP>`. Every corrected
Turtle example elsewhere in this document that shows a global name is superseded.

#### C3 ACCEPTED

**PI CORRECTION 2026-09-29.** My first statement of C3 contained an error and an unsourced
hand-wave. Both are fixed here; the decision is unchanged and now has a documented mechanism.

**What I got wrong.** I wrote that "the 2 address views carry different lists". They do not. The 2
lists are **set-identical**: 1,954 entries each, 0 names in one and not the other, differing only in
order from position 14. I had compared them as ordered lists and reported the ordering difference as
a content difference. The set-identity is in fact *stronger* evidence for the conclusion.

**Measured facts.** File `data/raw/salt-kg/data/salt-kg/salt-kg.json`,
SHA-256 `555163e35f351b5febce241366f46220cfcd9c7bb6b102f914cdd417342503a2`:

| Measurement | Value |
|---|---|
| `objNodeTypes` on each address view | 1,954 |
| `objNodeTypes` on the other 3 views | 1 each |
| Unique names among the 1,954 | **1,120** (834 names appear twice) |
| Names containing "address", any case | **22 of 1,954 = 1.1%** |
| Set difference between the 2 address lists | **0 both ways** |
| Unique names with a matching `I_<name>` CDS view in SAP's release catalogue | 465 of 1,120 = 42% |

**What the paper says, and it agrees.** Appendix B, Table 3, page 7 gives these counts. Section 2,
page 3 explains them: *"object nodes related to address entities exhibit higher out-degree, as
address views connect to numerous other schema components across diverse contexts. **These nodes
reference a shared set of higher-level objects.**"* A shared set is precisely what the measurement
shows.

**The SAP mechanism, which is the part I previously hand-waved.** SAP's ObjectModel annotation
documentation defines `@ObjectModel.sapObjectNodeTypeReference`: a code or ID field carrying it
"points to the SAP object node type that is identified by that field", defining "a kind of foreign
key relation to an SAP object node type". `I_ADDRESS_2` holds exactly such a field,
**`ADDRESSOBJECTTYPE`**, plus its association `_ADDRESSOBJECTTYPE`.

So the 1,954 are **the range of a reference field**: the set of SAP object node types to which an
address may belong. Nearly any SAP business object can own an address, which is why the range is
large and why it includes `DisputeCaseReason`, `WorkOrderType` and `RealEstateProRataMethod`.

**Binding, unchanged:** record `objNodeTypes` only for the 3 views holding exactly 1. Ignore both
1,954-entry lists as *classifications of the view*. They are the domain of a reference field, not
types the address view instantiates. Asserting `I_AddrOrgNamePostalAddress rdfs:subClassOf
WorkOrderType` would be false.

**Open question, not resolved.** `I_ADDRORGNAMEPOSTALADDRESS` carries no `ADDRESSOBJECTTYPE` field of
its own, yet receives the identical list. Either the extraction followed an association into
`I_Address_2`, or it attached the list to both address views by construction. The released file does
not say which, and I will not guess.

**Note for the write-up, restated accurately:** the paper's "1,954 semantic object types" counts
1,954 *entries* covering 1,120 distinct names, and they describe what an address can be attached to
rather than semantics of the SALT tables. Cite Table 3 and the Section 2 sentence together.

#### C4 ACCEPTED, and the Coder's mapping is strictly better than mine

Verified: `I_CUSTOMER.ADDRESSID` exists with `target_column = "ADDRESSID"` and **120 characters of
definition**. My mapping sent `ADDRESSID_*` to `I_ADDRORGNAMEPOSTALADDRESS.ADDRESSID`, which has
**0 characters**. In the join these columns are the parties' customer address pointers, so
`I_CUSTOMER` is both semantically right and the only one with content.

**Binding alias table**, replacing the one in the earlier text:

| Joined column | Source | Definition |
|---|---|---|
| `HEADERINCOTERMSCLASSIFICATION` | `I_SALESDOCUMENT.INCOTERMSCLASSIFICATION` | 569 |
| `ITEMINCOTERMSCLASSIFICATION` | `I_SALESDOCUMENTITEM.INCOTERMSCLASSIFICATION` | 569 |
| `SALESGROUP` | `I_SALESDOCUMENT.SALESGROUP` | 638 |
| `CUSTOMERPAYMENTTERMS` | `I_SALESDOCUMENT.CUSTOMERPAYMENTTERMS` | 1284 |
| `SHIPPINGCONDITION` | `I_SALESDOCUMENT.SHIPPINGCONDITION` | 1851 |
| `ADDRESSID_{SOLDTO,BILLTO,PAYER,SHIPTO}PARTY` | `I_CUSTOMER.ADDRESSID` | 120 |

Name the view explicitly for **every** scored field, not only Incoterms. Ambiguity resolved in
config, never in code.

#### C5 ACCEPTED

SAP's page for CHAR reads `... m blanks **String** c , length m`. The description is **"String"**.
"(fixed-length character field)" was an explanatory gloss produced when I fetched the page, and I
propagated it as if it were SAP's wording.

**Binding:** use SAP's column value verbatim. CHAR "String", NUMC "Numeric text", DATS "Date in the
format YYYYMMDD", CUKY "Currency key for currency fields". Those last 3 were already correct.

#### C6 ACCEPTED, with a decision the Coder asked for

Two real defects: the vendored builder resolves `main` rather than the pinned commits, and it carries
no author or licence. Unlicensed third-party code must not enter a repository that is about to be
published with a stated provenance policy.

**Decision: do not vendor it. Rewrite it.** Write `scripts/build_business_context.py` as original
project work under the repository's MIT licence, with:
- Both commits pinned: `SAP/abap-atc-cr-cv-s4hc` at `3ff3101f04f30a7aaf591865cbb48a9fbf0d2c62`,
  `SAP-samples/salt-kg` at `ff9fb30754abdc987e924fe05dd59fc7f56476b9`
- Fetch from `raw.githubusercontent.com/<repo>/<commit>/<path>`, never a branch
- A docstring naming the algorithm and stating the output is derived from an Apache-2.0 source and a
  CC-BY-NC-SA source
- SHA-256 of each downloaded file asserted against a recorded value

Keep `salt-kg-enriched.json` as a pinned **input artifact**, since its content is independently
verified at 22 of 22 and its licence follows the data sources rather than the script. Record the
rewrite in `PROVENANCE.md` and delete the third-party script from the tree.

#### C7 ACCEPTED

The pinned data has **2,319,540** item rows, not the paper's 2,319,944. Already investigated and
recorded as deviation D1: the paper's figure comes from the first Hugging Face upload (commit
`9f48fdd1`), which contained 404 orphan items belonging to 223 headers with no header row; SAP
removed them in commit `ff0e0d5f`, and every later revision including the pinned `e7ea025` has
2,319,540.

**Binding:** use **2,319,540** in every assertion and every test. Where the paper's 2,319,944 is
quoted, mark it `(as published; our pinned revision has 2,319,540, see D1)`. Do not silently replace
the paper's number in citations.

#### C8 ACCEPTED. Decision: **B, engineered to keep A's guarantee**

Verified independently. The Coder's diagnosis is right and it is the C1 bug propagated into a second
place.

**Measured attachment of `valueHelp` across all 72 records:**

| Bucket | Records | Usable? |
|---|---|---|
| Real field, `fieldName == target_column`, **and** the column is a real SALT column of that view | **23** | **Yes** |
| Association record (`_`-prefixed) | **34** | No. Same bug as C1 |
| Same-named field in the wrong view (item view's `SHIPPINGCONDITION`, etc.) | **12** | No, not our column |
| Real field in `I_ADDRESS_2`, which is not a SALT table at all | **3** | No |
| **Total** | **72** | **23 usable, 49 not** |

Two refinements to the Coder's figures. Usable is **23, not 26**: the other 3 sit in `I_ADDRESS_2`,
which is not one of the 4 SALT tables, so they are structurally well-formed but irrelevant. Wrong or
irrelevant is therefore **49, not 46**.

**The `_PRICELISTTYPE` case, confirmed verbatim:**

```
SALESDOCUMENT    target_column='SALESDOCUMENT'  valueHelp=['I_SALESDOCUMENT','I_SALESDOCUMENTSTDVH']
_PRICELISTTYPE   target_column='SALESDOCUMENT'  valueHelp=['I_SALESDOCUMENT','I_SALESDOCUMENTSTDVH']
```

An association to price list type has been handed the sales document's value-help views.

**`salt_kg_business_context.json` is clean, confirmed.** 31 columns, **24 with `referenceViews`**, 7
without, and those 7 are exactly identifiers and dates: the 4 `ADDRESSID_*`, `CREATIONDATE`,
`CREATIONTIME`, `SALESDOCUMENTITEM`. All 5 scored columns resolve correctly, with both Incoterms
columns pointing to `I_INCOTERMSCLASSIFICATION`.

##### Why not option A

Option A asks the C6 rewrite to reproduce the third-party artifact **exactly**, which means writing
our own MIT-licensed code whose acceptance test is that it reproduces 49 known-wrong attachments. That
is indefensible, and it contradicts C6, whose whole purpose is to stop depending on that script.

It also leaves 49 wrong attachments in a published repository, protected only by the convention that
nobody reads them. **That convention is exactly what failed in C1.** A future reader, or a future
agent, will read `_PRICELISTTYPE.valueHelp` and believe it.

##### Why B is cheaper than the Coder estimated

The 22-of-22 verification covered **component codes read from SAP's pinned file**: 5 view components,
14 value-help view components, 3 public-cloud variants. **None of those depend on which field record
carries a `valueHelp` block.** Fixing the attachment does not touch anything that was verified, so
re-verification is not required. Only re-pinning is, and re-pinning is the expected outcome of C6.

##### Binding decision, 4 parts

1. **Field classification comes from `salt_kg_business_context.json`, per column.** 24 of 31 columns
   carry reference views; the 7 without are identifiers and dates. That is the signal that scopes
   Gate B, per 2.4.2d. **Never read `valueHelp` from a field record.**
2. **The C6 rewrite emits a corrected enriched file.** Attach `valueHelp` only where
   `fieldName == target_column` **and** that column exists in the view's SALT parquet table. Expected
   count: **23**.
3. **Keep option A's reproducibility guarantee as a one-time equivalence test.** Assert the rewrite
   reproduces the third-party artifact on every value **except** a frozen, enumerated list of the 49
   attachment removals. This proves the rewrite is faithful where the original was right and differs
   only where it was wrong. Once that test passes, delete both the third-party artifact and its
   script, and record the deletion in `PROVENANCE.md`.
4. **Re-express the component verification as a direct test against SAP's pinned file**, independent
   of any intermediate artifact:

```python
def test_components_match_sap_pinned_source(sap_release_info):
    expected = {"I_SALESDOCUMENT": "SD-SLS", "I_SALESDOCUMENTITEM": "SD-SLS",
                "I_CUSTOMER": "LO-MD-BP", "I_ADDRORGNAMEPOSTALADDRESS": "BC-SRV-ADR",
                "I_ADDRESS_2": "BC-SRV-ADR"}
    for view, comp in expected.items():
        assert sap_release_info[view]["applicationComponent"] == comp
```

That test is stronger than either option, because it depends on SAP's file rather than on our own
build output.

**Update to 2.4.2d:** the sentence "`valueHelp` is populated on 72 of 990 fields, use it to classify
fields" is **superseded**. Used as written, 49 of the 72 would be wrong or irrelevant. Classify from
the per-column file.

#### What this episode says about the process

Three of my instructions now, C1, C4 and C8, would have injected wrong content into the graph in
ways that produce no error and look plausible. C8 is C1's bug reappearing in a second place, which is
what unreviewed rules do. Both were caught because the Coder checked the blueprint against
the data instead of implementing it. **That behaviour is the control that works here.** Any future
blueprint instruction that conflicts with the file loses to the file, and the Coder should keep
raising conflicts rather than reconciling them quietly.

### 2.4.2a Input files and vendoring

Copy into the repository and pin:

| File | Into | Role |
|---|---|---|
| `salt-kg-enriched.json` | `data/raw/salt-kg-enriched/` | Primary input to enrichment |
| `salt_kg_business_context.json` | same | Lookup table with `_meta` provenance |
| `salt_columns_value_help.csv` | same | Column to reference-view map |
| `build_business_context.py` | `scripts/vendor/` | Reproduces all 3 from the 2 public repos |

**Integrity gate, run first.** Assert `salt-kg-enriched.json` is byte-identical to
`salt-kg.json` on all 7 original field keys and the 5 view-level scalars. Expected: 6,955 values
compared, 0 mismatches. **If this fails, stop.** The enrichment must remain purely additive.

### 2.4.2b Recommendation 1: emit provenance as triples, not as a comment

Three provenance tiers exist and the graph must distinguish them. A note in a README erodes; a
triple does not.

| Tier | Applies to | Triple |
|---|---|---|
| `sap-primary` | `applicationComponent`, `applicationArea`, `softwareComponent`, `releaseState`, and every `valueHelp.applicationComponent` | `salt:provenance "sap-primary"` + `salt:sourceRepo` + `salt:sourceCommit` |
| ~~`third-party-mirror`~~ | `applicationComponentName`, `applicationAreaName` | **SUPERSEDED by C10:** now `sap-primary` + `salt:sourceDocument` + `salt:sourcePage` |
| `convention-based` | the column to reference-view mapping inside `valueHelp` | `salt:confidence "convention-based"` |

SAP's release file carries **no component name field** (verified: the only keys are
`tadirObjName`, `tadirObject`, `objectType`, `objectKey`, `softwareComponent`,
`applicationComponent`, `state`, `successorClassification`, `successorConceptName`, `successors`).
~~So every human-readable name is necessarily third-party and must be labelled.~~ **Superseded by
C10:** the release file has no name field, but SAP publishes the names in its release-notes PDFs, so
they are `sap-primary` with a document and page. `applicationAreaName` for BC is **"Basis
Components"**, not `null`. A code with no verified name still emits no triple rather than a placeholder.

Use RDF reification or a named graph per tier. A named graph is simpler: load `sap-primary` facts
into `<urn:salt:sap-primary>`, third-party into `<urn:salt:third-party>`, and the graph name carries
the provenance for free in every SPARQL result.

### 2.4.2c Recommendation 2: application component drives the class hierarchy, not the prompt

`applicationComponent` takes 3 distinct values across 5 views. It is constant per view, so it has
**no power to distinguish one row from another** and by the Chapter 10 argument cannot improve the
primary metric. **It must not appear in the Decider prompt.** On 12,000 calls it would be paid-for
tokens with zero information content.

Its legitimate use is the class hierarchy, which is what `Mulang' et al. (2026)` name as missing:

```turtle
salt:SD    a owl:Class ; rdfs:label "Sales and Distribution" .
salt:SDSLS a owl:Class ; rdfs:subClassOf salt:SD ; rdfs:label "Sales" .

salt:I_SALESDOCUMENT rdfs:subClassOf salt:SDSLS ;
    salt:applicationComponent "SD-SLS" ;
    salt:provenance "sap-primary" .
```

This hierarchy is **sourced from SAP** rather than invented here, which is the point.

### 2.4.2d Recommendation 3: value help is a field-kind signal, not a value source

`valueHelp` is populated on 72 of 990 fields. It names *which view holds the codes*, never the codes.
Use it to classify fields and therefore to scope pruning:

> **SUPERSEDED by C9 below.** The table's first row is wrong: a reference view says where values
> are defined, not how many there are, so it also catches 6 identifier columns. Use the measured
> rule in the C9 adjudication. The rest of this section stands.

| Field kind | Signal | Pruning applies? |
|---|---|---|
| Coded, controlled vocabulary | has a `valueHelp` entry ~~| **Yes**~~ **superseded, see C9** |
| Identifier or timestamp | in the `NO_REFERENCE` set (dates, times, item numbers, address IDs) | **No** |
| Unclassified | neither | Treat as no, and log it |

This scopes Gate B correctly. Attempting to prune an identifier column is meaningless, and knowing
that in advance saves a wasted gate run.

---

## ADJUDICATION — conflicts C9 and C10 (2026-09-29)

Both raised by the Coder after implementing 2.4.2 as written. Both are upheld. C9 is a conceptual
error in my rule, not a labelling nit, and investigating it surfaced a third problem with Gate B
that neither of us had noticed.

### C9 — "has a reference view" is the wrong test for pruning. UPHELD.

**The Coder is right.** Under 2.4.2d as written, `field_kind` returns `coded` for any column with
reference views, which catches 6 identifier columns: `SALESDOCUMENT`, `PRODUCT`, `SOLDTOPARTY`,
`SHIPTOPARTY`, `BILLTOPARTY`, `PAYERPARTY`.

**SAP's metadata is not wrong; my inference from it was.** `I_Product` and `I_Customer` are genuine
SAP reference views, and a column pointing at one is a true statement about where its values are
defined. It is simply a different statement from "this column draws on a short, closed code list".
I collapsed the two.

Nor can the metadata be made to answer the second question. SAP's release file carries exactly 10
keys, verified by enumerating all 45,148 records of `objectReleaseInfo_PCELatest.json`:
`tadirObjName`, `tadirObject`, `objectType`, `objectKey`, `softwareComponent`,
`applicationComponent`, `state`, `successorClassification`, `successorConceptName`, `successors`.
There is no DDIC delivery class, no master-data flag, nothing separating configuration from master
data. **Pruning eligibility is not recoverable from any metadata we hold. It has to be measured.**

#### Measured evidence, training split only

> **CORRECTED by C11.** The figures first published here were measured on the whole released
> `JoinedTables_train.parquet`, which is **train + validation**, not the training split. Corrected to
> the training split below. The classification is unchanged; see C11.

Distinct values per column in the **training split**, `CREATIONDATE < 2020-02-01`, 1,622,789 of the
1,916,685 rows in `JoinedTables_train.parquet`; the 3 address columns come from
`I_AddrOrgNamePostalAddress.parquet`, which carries no date and is not split:

| Smallest identifiers | distinct (train) | Largest vocabularies | distinct (train) |
|---|---|---|---|
| `SOLDTOPARTY` | 11,940 | `REGION` | 597 |
| `PAYERPARTY` | 11,963 | `SALESGROUP` | 502 |
| `BILLTOPARTY` | 11,996 | `COUNTRY` | 240 |
| `SHIPTOPARTY` | 14,461 | `CUSTOMERPAYMENTTERMS` | 154 |
| `PRODUCT` | 145,463 | `SHIPPINGPOINT` | 81 |
| `SALESDOCUMENT` | 340,492 | `SHIPPINGCONDITION` | 46 |

The two populations are separated by a factor of 24 with nothing in the gap. `SALESDOCUMENT` is the
clearest case: it is the transaction key, and **all 88,942 of its distinct test values are absent
from the training split**, so a train-derived candidate set for it has recall 0 by construction.

#### The corrected rule

Replace the single `coded` flag with two independent predicates, each carrying its own tier.

1. **`hasReferenceView`**, tier `convention-based`. Unchanged. Keep it on identifier columns too:
   `I_Product` is still the right place for an agent to resolve a product code. Do not delete
   reference views, only stop calling these columns coded.
2. **`fieldKind`**, now tier `derived-from-data`, computed from the training split.

```python
def field_kind(entry, column, no_reference, train_cardinality, max_code_list_cardinality):
    """`codeList` only if the column has reference views AND a short, closed value set.

    A reference view says where the values are defined. It does not say how many there are.
    SAP's release file carries no delivery class, so this second question is answerable only
    from the data.
    """
    if column in no_reference:
        return "identifier"
    if not (entry and entry.get("referenceViews")):
        return "unclassified"
    n = train_cardinality.get(column)
    if n is None:
        return "unclassified"
    return "codeList" if n <= max_code_list_cardinality else "identifier"
```

Add to `config/business_context.yaml`, as data with a tier, not a constant in code:

```yaml
# Above this many distinct TRAINING-SPLIT values a column is an identifier, not a code list.
# Training split means CREATIONDATE < 2020-02-01, 1,622,789 rows (C11). Tier: derived-from-data.
# Chosen from the measured gap: 3.35x above the largest observed vocabulary (REGION, 597) and
# 5.97x below the smallest observed identifier (SOLDTOPARTY, 11,940), so it survives either side
# moving substantially. Verified to give the same 18/13 split on train alone and on train+val.
max_code_list_cardinality: 2000
```

**Cardinality must be computed on the training split alone.** Computing it on the test split or on
the full join leaks the evaluation distribution into the predicate that scopes evaluation, and it
raises no error. Assert it:

```python
def test_cardinality_never_reads_test_split(build_log):
    assert not any("test" in p for p in build_log.input_paths)

def test_field_kind_matches_pinned_classification(classification):
    # 18 codeList, 13 identifier, 0 unclassified, over the 31 columns.
    assert classification["SALESDOCUMENT"] == "identifier"
    assert classification["PRODUCT"] == "identifier"
    assert classification["SALESGROUP"] == "codeList"
```

**Verified before specifying.** Dry-run over all 31 columns: exactly the 6 columns the Coder named
change from `coded` to `identifier`, nothing else moves. Result: 18 `codeList`, 13 `identifier`,
0 `unclassified`.

### C9b — Gate B's decision rule is unsafe. Found while checking C9. NOT raised by the Coder.

> **The ceiling figures first published in this section were measured on train + validation and
> labelled "training split". Corrected below by C11. The conclusion of C9b, that Gate B must decide
> per field rather than on an overall average, survives the correction and is strengthened by it.**

Closed-set recall ceiling per target: the fraction of the 402,855 test rows whose gold value appears
anywhere in the candidate source. This is the ceiling a candidate set derived from that source cannot
exceed, before any constraint reasoning removes anything.

| Target | train vocab | **ceiling, train only** | ceiling, train + validation | test rows unreachable (train only) |
|---|---|---|---|---|
| `SALESGROUP` | 502 | **0.93947** | 0.98244 | 24,386 |
| `SHIPPINGPOINT` | 81 | 0.98928 | 0.99342 | 4,319 |
| `PLANT` | 34 | 0.99342 | 0.99765 | 2,649 |
| `CUSTOMERPAYMENTTERMS` | 154 | 0.99665 | 0.99665 | 1,349 |
| `SHIPPINGCONDITION` | 46 | 0.99711 | 0.99970 | 1,163 |
| `HEADERINCOTERMSCLASSIFICATION` | 13 | 0.99995 | 1.00000 | 20 |
| `ITEMINCOTERMSCLASSIFICATION` | 13 | 0.99995 | 1.00000 | 20 |
| `SALESOFFICE` | 30 | 1.00000 | 1.00000 | 0 |

Under the training split as the blueprint defines it, **`SALESGROUP` cannot reach the 0.98 guardrail
at all**: its ceiling is 0.93947. Meanwhile the gate as originally specified decided on the
**overall** figure across all rows, which is about 0.99 either way. So the gate would have passed
while the single hardest scored field sat 4 points below the floor. A guardrail that averages away
the case it exists to catch is not a guardrail.

**Correction, and it is a tightening, not a relaxation.** The threshold stays 0.98 and it stays
applied to the same quantity, absolute per-field pruning recall. The decision rule becomes:
**Gate B fails if any hard-pruned scored field falls below 0.98**; overall recall is reported but
does not decide. Fixed before any result exists, so it is not a post-hoc adjustment of frozen
criteria; it removes an ambiguity in how the frozen number is read.

Record the train-only ceilings above in `reports/gate_b_pruning_recall.md` as pre-registered upper
bounds, together with the **conditional** recall (gold survives, given gold was reachable) so that a
data ceiling is never mistaken for a reasoner defect. Absolute recall decides; conditional recall and
the ceiling are diagnostic.

### C10 — component names: the config is right, the provenance is wrong. UPHELD.

**The Coder is right that the two files disagree**, and right to flag a source cited without a link.
`PROVENANCE.md` lists 4 names from sapdatasheet.org; `config/business_context.yaml` carries 5 and
names "SAP Help" for LO-MD-BP with nothing to check it against.

The tell was already visible in the artifact: `applicationAreaName` is `null` for `BC` while `SD`
and `LO` have names. A list read from a source would not have that hole. It was assembled name by
name as each was needed.

**All 5 names are confirmed verbatim in SAP's own published documents**, and a sixth recovered. SAP
release notes are organised as the application component hierarchy, with headings of the form
`<CODE> <Name>`. Each PDF below was downloaded and read directly, not summarised by a fetch tool.

| Code | Name | Source, exact location |
|---|---|---|
| `SD` | Sales and Distribution | *SD Sales and Distribution, Release Notes, SAP ERP Central Component 6.0*, cover page, p. 1 |
| `SD-SLS` | Sales | same document, table of contents, **p. 3** |
| `LO` | Logistics - General | *LO Logistics - General, Release Notes, SAP ERP Central Component 6.0*, cover page, p. 1 |
| `LO-MD-BP` | Business Partners | same document, table of contents, **p. 3** |
| `BC` | **Basis Components** | *BC Basis Components, Release Notes, SAP ERP Central Component 6.0*, cover page, p. 1 |
| `BC-SRV-ADR` | Address Management/Business Address | same document, table of contents, **p. 3** |

- SD: `https://help.sap.com/doc/1c9c0921e7434b23bced3e686a64a085/6.00.29/en-US/Chapter_12__SD_Sales_and_DistributionE_(2).PDF`
- LO: `https://help.sap.com/doc/602d8158423146859b501686e562dbc7/6.00.29/en-US/Chapter_11__LO_Logistics_-_GeneralE_(2).PDF`
- BC: `https://help.sap.com/doc/a546767d779848a9b772eb8bb55ce27c/6.00.29/en-US/Chapter_27__BC_Basis_ComponentsE_(2).PDF`

Every existing value matches SAP's wording exactly, including the two that look like typing errors
and are not: `Logistics - General` with spaces around the hyphen, and
`Address Management/Business Address` with none around the slash.

**Answering the question directly: for LO and LO-MD-BP the right source is neither sapdatasheet.org
nor the SAP Help topic page.** It is the LO release notes PDF above. Note the trap: SAP Help's
*application help* topic for the same component is titled "Business Partner Master Data
(LO-MD-BP)". That is the topic's title, not the component's name in the hierarchy. Taking it would
have put "Business Partner Master Data" in the graph where SAP's hierarchy says "Business Partners".

#### Changes to make

1. `config/business_context.yaml`, replace the `component_names` block:

```yaml
# Names of SAP application components and areas. SAP's release file has no name field (verified:
# 45,148 records, 10 keys, no name key), so names come from SAP release notes, which are organised
# as the component hierarchy with "<CODE> <Name>" headings. Verified verbatim against the PDFs.
# Tier: sap-primary, with the caveat below. A code with no verified name stays null.
#
# Caveat, recorded deliberately: the naming document is SAP ERP Central Component 6.0 (2006). The
# codes in our release file are S/4HANA codes. These 6 are long-standing hierarchy nodes and the
# strings match, but the naming source is not the same product as the code source.
component_names:
  tier: sap-primary
  sources:
    SD: {name: "Sales and Distribution", doc: "SD Sales and Distribution, Release Notes, SAP ERP Central Component 6.0", page: 1, url: "https://help.sap.com/doc/1c9c0921e7434b23bced3e686a64a085/6.00.29/en-US/Chapter_12__SD_Sales_and_DistributionE_(2).PDF"}
    SD-SLS: {name: "Sales", doc: "SD Sales and Distribution, Release Notes, SAP ERP Central Component 6.0", page: 3, url: "https://help.sap.com/doc/1c9c0921e7434b23bced3e686a64a085/6.00.29/en-US/Chapter_12__SD_Sales_and_DistributionE_(2).PDF"}
    LO: {name: "Logistics - General", doc: "LO Logistics - General, Release Notes, SAP ERP Central Component 6.0", page: 1, url: "https://help.sap.com/doc/602d8158423146859b501686e562dbc7/6.00.29/en-US/Chapter_11__LO_Logistics_-_GeneralE_(2).PDF"}
    LO-MD-BP: {name: "Business Partners", doc: "LO Logistics - General, Release Notes, SAP ERP Central Component 6.0", page: 3, url: "https://help.sap.com/doc/602d8158423146859b501686e562dbc7/6.00.29/en-US/Chapter_11__LO_Logistics_-_GeneralE_(2).PDF"}
    BC: {name: "Basis Components", doc: "BC Basis Components, Release Notes, SAP ERP Central Component 6.0", page: 1, url: "https://help.sap.com/doc/a546767d779848a9b772eb8bb55ce27c/6.00.29/en-US/Chapter_27__BC_Basis_ComponentsE_(2).PDF"}
    BC-SRV-ADR: {name: "Address Management/Business Address", doc: "BC Basis Components, Release Notes, SAP ERP Central Component 6.0", page: 3, url: "https://help.sap.com/doc/a546767d779848a9b772eb8bb55ce27c/6.00.29/en-US/Chapter_27__BC_Basis_ComponentsE_(2).PDF"}
```

2. **Tier change, 2.4.2b.** `applicationComponentName` and `applicationAreaName` move from
   `third-party-mirror` to `sap-primary`, emitted with `salt:sourceDocument` and `salt:sourcePage`
   rather than `salt:sourceUrl` alone. The claim in 2.4.2b that "every human-readable name is
   necessarily third-party" is **superseded**: it followed from the release file having no name
   field, which is true, but SAP publishes the names in a different document.

3. `I_ADDRORGNAMEPOSTALADDRESS` and `I_ADDRESS_2` gain `applicationAreaName: "Basis Components"`.
   `tests/test_obkg.py:225` asserts `applicationAreaName is None` for BC and must be updated.

4. Delete sapdatasheet.org from `PROVENANCE.md` as a source of record. It is where these names were
   first read, and it was accurate, but a fact confirmed at the primary source is cited to the
   primary source. Keep one line noting the correction.

#### Coverage, stated rather than papered over

The 24 classified columns carry **43 distinct reference views across 12 application components**:
`BC-SRV-ADR`, `BC-SRV-BSF-CUR`, `FI-FIO-GL-IS`, `LE-SHP-GF`, `LO-MD-BP`, `LO-MD-MM`, `MM-IM-GF`,
`SD-BIL-GF`, `SD-CRF-ORG`, `SD-MD-MM`, `SD-SLS`, `SD-SLS-GF`. Only 2 of those 12 are named above.

Do not chase the other 10. Some are cheap (`LO-MD-MM` is "Material Master", `SD-SLS-GF` is "Basic
Functions", both already read from the PDFs above) and some are not obtainable this way at all:
`FI-FIO-GL-IS` is an S/4HANA Fiori component that does not exist in a 2006 ECC document. Names are
readability only and `null` is handled. Two rules instead:

- A component with no verified name emits **no name triple**. Never a placeholder, never the code
  reused as its own name.
- Do not add leaf names whose text is meaningless alone. `SD-SLS-GF` is "Basic Functions", which
  says nothing without its parent. If such a name is ever added, render it as the hierarchy path,
  `Sales > Basic Functions`.

Also correct `PROVENANCE.md`: it records "15 value-help reference views". The built artifact carries
48 attachments over 43 distinct views in 3 roles, 23 master, 15 text, 10 value help. The figure 15
matches the text role by coincidence. State all 4 numbers.

### What this pair says about the process, again

C9 is the same failure as C1, C4 and C8 in a new place: an instruction written from what metadata
appeared to imply rather than from what the data shows. The difference is that C9 was caught by the
Coder **implementing the rule and looking at its output**, not by reading the file first, which is
the second line of defence working as intended.

C10 is the more uncomfortable one. Both files were right about the names. What was wrong was my
record of where they came from, and I had already written that record twice. **A source cited
without a location is not a citation.** The rule going forward: a name, a number or a string
attributed to a document carries the document title and the page, or it carries a tier saying it is
unverified. There is no third option.

### ADJUDICATION — conflict C11 (2026-09-29). UPHELD.

**The Coder is right, and the error is mine.** I measured C9 and C9b on the whole of
`JoinedTables_train.parquet` and called it "the training split". That file is **train plus
validation**. Verified directly: its `CREATIONDATE` runs 2018-01-02 to 2020-06-30, and splitting at
the boundary this blueprint itself sets at line 183 gives **1,622,789 training rows and 293,896
validation rows**, summing to 1,916,685. Every figure the Coder reports reproduces exactly, including
the 3 they did not tabulate.

Two things survive the correction and one does not.

- **The C9 classification is unaffected.** Re-run on the training split alone: **0 of 31 columns
  change kind**, still 18 `codeList` and 13 `identifier`. The separation actually widens, from 24x to
  20x on a smaller base: largest vocabulary 597 (`REGION`), smallest identifier with reference views
  11,940 (`SOLDTOPARTY`). The 2,000 threshold is safe either way.
- **The C9b conclusion is unaffected and strengthened.** Deciding Gate B per field rather than on an
  overall average was right, and the corrected numbers make it urgent rather than precautionary.
- **My ceiling figures were wrong** and are corrected in C9b above.

#### Why this is not simply a choice between (a) and (b)

The framing "which data do the value lists come from" hides the decision that actually matters. Ask
first what the 0.98 guardrail is for. It exists because **hard pruning can remove the gold answer,
and Arm A cannot suffer that failure.** Arm A is "the same LLM, same prompt scaffold, raw joined
table rows, no ontology" (STAGE 3.1). Its output space is unconstrained: nothing stops it emitting a
`SALESGROUP` code absent from the training data. Arm B with a SHACL `sh:in` list built from training
data alone is capped at 0.93947 on that field.

**So the ceiling does not cancel between arms.** On `SALESGROUP`, hard pruning hands Arm B a 6-point
reachability penalty that Arm A does not pay, on the field with the most headroom in the whole
benchmark. That is a real, measurable harm, and Gate B failing there is **the guardrail returning the
correct answer**, not an obstacle to route around.

Choosing the candidate source to lift a metric over its threshold is the exact failure mode these
gates exist to prevent. The data source is decided on methodology; the design is what changes.

#### Decision: (b), the training split alone. The per-field Gate B result sets the pruning *mode*.

Four reasons for (b), none of them about hitting 0.98:

1. **Internal consistency.** STAGE 2.5's precedent index is already specified as "computed on the
   training split only". Value lists on train + validation while the precedent index uses train alone
   would leave two components of the same context engine disagreeing about what counts as known.
2. **Validation must stay usable.** `Klein et al. (2025)` Section 3 used it for early stopping, and
   this project needs it for prompt and threshold selection. Building the vocabulary from validation
   and then tuning on validation makes the tuning measurements optimistic about the very component
   being tuned.
3. **No blueprint cascade.** Line 183, 2.4.2e, 2.4.4 and 2.5 all already say training split. (a)
   would require editing each, and every edit is a chance to leave one behind.
4. **Tuning is not affected by the ceiling anyway.** Measured: with train-only value lists, the
   ceiling on the *validation* split is `SALESGROUP` **0.98414**, above the guardrail. The ceiling
   collapse is specific to test, driven by the extra 5 months of drift. So (b) costs nothing during
   development; it only constrains the final test claim.

#### The design change: pruning mode per field

Hard pruning is permitted for a field **only if its train-only ceiling is at least 0.99**, leaving a
full point of headroom for the reasoner to spend before the 0.98 guardrail. Otherwise the field uses
soft pruning.

| Field | train-only ceiling | Mode |
|---|---|---|
| `SALESOFFICE` | 1.00000 | hard (degenerate field, excluded from the headline metric regardless) |
| `HEADER`/`ITEMINCOTERMSCLASSIFICATION` | 0.99995 | hard |
| `SHIPPINGCONDITION` | 0.99711 | hard |
| `CUSTOMERPAYMENTTERMS` | 0.99665 | hard |
| `PLANT` | 0.99342 | hard |
| `SHIPPINGPOINT` | 0.98928 | **soft** |
| `SALESGROUP` | 0.93947 | **soft** |

Of the 4 hard scored fields in the primary metric, only `SALESGROUP` moves to soft.

**Soft pruning defined.** The value list re-ranks candidates; it never removes them. A value outside
`sh:in` is retained, marked as unattested in the training data, and ranked below attested values. The
ontology still contributes its signal on that field through ranking, field descriptions, reference
views and the precedent index. Pruning recall is then 1.0 by construction, and that must be asserted
rather than assumed:

```python
def test_soft_pruned_fields_never_remove_a_candidate(pruning_log):
    for row in pruning_log:
        if row.field in SOFT_PRUNED:            # {"SALESGROUP", "SHIPPINGPOINT"}
            assert row.candidates_out >= row.candidates_in
            assert row.gold_survived
```

Gate B therefore judges the 5 hard-pruned fields against 0.98 absolute, and asserts recall 1.0 on the
2 soft-pruned ones. Report the ceiling and the conditional recall alongside for every field.

#### The cost of this decision, stated plainly

`SALESGROUP` is the field with the largest headroom in the benchmark, best published MRR 0.51, and it
is the one that loses hard pruning. If the hard constraint would have been the main source of Arm B's
gain there, **(b) plausibly lowers the expected primary metric.** That is a genuine cost and it is
accepted deliberately, because the alternative buys the gain by fitting the vocabulary partly to the
split used for tuning, which is the first thing a reviewer of a portfolio project would look for.

If the user overrides to (a): value lists come from train + validation, tuning moves to a held-out
slice *inside* the training split, STAGE 2.5's precedent index must move to train + validation for
consistency, all 4 blueprint locations change, and the pruning-mode table is recomputed against the
train + validation column, which makes `SALESGROUP` hard-prunable at a 0.98244 ceiling with only
about 983 rows of margin before the guardrail. Record the choice and its reason in `PROVENANCE.md`
under a new tier note, because it changes what `derived-from-data` means.

#### On the Coder's two corrections to me

Both accepted; I was wrong on both.

- **`tests/test_obkg.py:225`.** The Coder is right to have left it alone. The test uses a fabricated
  view to exercise the "no name" branch of the report, and does not assert anything about BC's real
  value. That branch is still live: **10 of the 12 components** carried by reference views have no
  verified name. My instruction to change it came from matching on the string `applicationAreaName`
  without reading what the test does with it, which is the same habit C9 and C10 came from.
- **"Gate A is still unrun".** Out of date and my error. Gate A was run by the user on 2026-09-29,
  **PASS, 4 of 4 fields** with a yes on all 3 questions, recorded in `Project_Notes.md`. Nothing is
  blocked on it.

### 2.4.2e Recommendation 4: derive legal value sets from the training split

**The codes themselves are not public.** They are customer configuration and SALT anonymised them.
So for `SALESGROUP`, `CUSTOMERPAYMENTTERMS` and `SHIPPINGCONDITION`, build `sh:in` lists from
**observed values in the training split only**, exactly as STAGE 2.4.4 already specifies. The
value-help pointer confirms the field is coded; it cannot supply the vocabulary.

**One public exception.** Incoterms are an International Chamber of Commerce standard, so that value
set is genuinely recoverable and citable. If used, emit
`salt:valueSetSource "ICC Incoterms standard"` with `salt:provenance "external-standard"`. Do not
mix it silently with data-derived sets.

### 2.4.2f Recommendation 5: omit what has no source

`objNodeTypeDesc` ("Generalization" in Figure 1) has no public source and was correctly not
reconstructed. **Do not emit it.** Same rule as nulls in Chapter 8: omit rather than invent.

### 2.4.2g The provenance test (mandatory, in CI)

`tests/test_provenance.py`. This test is what stops the 3 tiers eroding once iteration starts.

```python
THIRD_PARTY = {"applicationComponentName", "applicationAreaName"}
SAP_PRIMARY = {"applicationComponent", "applicationArea",
               "softwareComponent", "releaseState"}

def test_every_provenance_bearing_triple_is_labelled(graph):
    """No sourced literal may enter the graph without its tier."""
    for pred in SAP_PRIMARY | THIRD_PARTY:
        for subj in graph.subjects(SALT[pred], None):
            prov = set(graph.objects(subj, SALT.provenance))
            assert prov, f"{subj} has {pred} but no salt:provenance"
            expected = "third-party-mirror" if pred in THIRD_PARTY else "sap-primary"
            assert Literal(expected) in prov, f"{subj}/{pred}: expected {expected}, got {prov}"

def test_third_party_names_carry_a_source_url(graph):
    for pred in THIRD_PARTY:
        for subj, obj in graph.subject_objects(SALT[pred]):
            assert set(graph.objects(subj, SALT.sourceUrl)), f"{subj}/{pred} lacks salt:sourceUrl"

def test_value_help_is_marked_convention_based(graph):
    for vh in graph.subjects(SALT.referenceView, None):
        assert Literal("convention-based") in set(graph.objects(vh, SALT.confidence))

def test_application_area_never_reaches_a_prompt(rendered_prompts):
    """Zero-variance features must not be paid for on 12,000 calls."""
    for p in rendered_prompts:
        for banned in ("SD-SLS", "LO-MD-BP", "BC-SRV-ADR",
                       "applicationComponent", "applicationArea"):
            assert banned not in p, f"application metadata leaked into a prompt: {banned}"

def test_objnodetypedesc_absent(graph):
    assert not list(graph.subjects(SALT.objNodeTypeDesc, None)), \
        "objNodeTypeDesc has no public source and must not be emitted"

def test_enrichment_is_purely_additive(orig_json, enriched_json):
    """6,955 values, 0 mismatches. Regression guard on the vendored file."""
    # compare the 7 original field keys + 5 view-level scalars, assert equality
```

The 4th test is the one that will actually fire during development, because putting the application
area into the prompt is the natural mistake to make once it is sitting in the graph.

**Optional, not now.** The 959 field records that do not map to our columns describe the wider CDS
views. They could serve as a domain glossary the agent consults for unfamiliar business terms. If
built, it must be a **separate named graph**, clearly labelled as describing columns absent from
SALT, and never attached to our properties. Do not build it before STAGE 5 error analysis shows a
need.

**Step 2.4.3 — OWL axioms.** `Mulang' et al. (2026)` state their graph lacks class hierarchies,
class-instance relations, transitivity, inverse, and reflexivity. Add:

- A class hierarchy over object node types, grouped by application area
- `owl:inverseOf` between `salt:belongsToDocument` and `salt:hasItem`
- `owl:TransitiveProperty` on organisational containment
- `owl:FunctionalProperty` on single-valued target fields
- A cardinality restriction encoding "every sales group sits within exactly 1 sales office"

Emit `ontology/salt_axioms.ttl`.

**Step 2.4.4 — SHACL validation.** Write shapes encoding real business rules. Run against all
2,319,540 rows (deviation D1: the paper's 2,319,944 predates SAP commit `ff0e0d5f`; the pinned
revision has 1,916,685 + 402,855 = 2,319,540). **Expect violations and do not suppress them.** Write the violation frequency table
to `reports/shacl_violations.md`. Real ERP data violates its own documented rules, and finding that
is part of the deliverable.

**Step 2.4.5 — the diff.** Compare the user's ontology structure against the published OBKG
structure. Where did SAP model something as a node that we modelled as a literal? Write
`reports/ontology_diff.md`. This is the most interesting artifact in the repository.

### 2.5 Triple store and retrieval indices

- Load all 3 Turtle files into **pyoxigraph** (Tier 0, SPARQL 1.1, local, free).
- Embed field and object-type descriptions with `bge-m3`. Store vectors locally.
- Build a **precedent index** in DuckDB: for each (target field, conditioning key) pair, the
  observed value distribution **computed on the training split only**. Conditioning keys: sales
  office, sold-to party, product, sales organisation.

> **Leakage guard.** The precedent index must be built from the training split only. Compute it
> once, assert its date bound in a test, and never recompute it over test rows. A precedent index
> containing test-period rows invalidates every result in this project.

---

## STAGE 2.5 — Evaluation specification (written before anything is built)

### 2.5.1 Scope decision

Score **4 target fields only**: `SalesGroup`, `CustomerPaymentTerms`, `ShippingCondition`,
`IncotermsClassification` (item and header).

**Exclude `SalesOffice`** (0.99 MRR under a random classifier, degenerate) and **`Plant`**
(saturated at 0.99 for every non-trivial method). Document the exclusion and the reason in the
README. Noticing the degeneracy is a stronger signal than beating it.

### 2.5.2 Capability buckets

| Bucket | Measured by |
|---|---|
| Domain-specific capability | MRR on the 4 hard fields against ground-truth labels |
| Generation capability | Ranked-list schema conformance rate; candidate-set validity |
| Instruction-following | Output format validity; candidate values drawn only from the permitted set |
| Cost and latency | Cost per prediction; p50 / p95 end-to-end latency |

### 2.5.3 Published reference values (context, not the target)

From `Klein et al. (2025)` Table 2, MRR on the temporal test split. Best published per field:

| Field | Best published | Method |
|---|---|---|
| SalesGroup | 0.51 | XGBoost |
| CustomerPaymentTerms | 0.62 | CARTE |
| ShippingCondition | 0.74 | CARTE / AutoGluon |
| Incoterms (item) | 0.80 | CatBoost |
| Incoterms (header) | 0.81 | CatBoost |

**Carry the conditions with the numbers.** The authors state no hyperparameter tuning was
performed and the validation set was used only for early stopping. Neither seeds nor dispersion are
reported in either SAP paper. These are single untuned numbers. **Do not treat them as the target**
and do not claim to have beaten a tuned system.

From `Mulang' et al. (2026)` Table 1, best average ΔMRR from schema-level PCA fusion: **+0.03**
(AutoGluon). Two methods degraded. This is the reference for what a poor delivery mechanism buys.

### 2.5.4 Why the primary metric is a delta between arms, and what supports that

Separating what is cited from what is the author's judgment.

**Sourced.** `Mulang' et al. (2026)` Table 1 is itself a **ΔMRR table**. Asking "what does the
ontology buy?", SAP answered with a delta against the same models without ontology context, not
with absolute scores against a leaderboard. Arm A versus Arm B is the identical experimental
design, applied to a different delivery mechanism. The precedent comes from the paper this project
builds on.

**Sourced.** `Klein et al. (2025)`, Section 3, states verbatim that "the validation set was used
for early stopping and no hyperparameter tuning was performed". Comparing a tuned system against
an untuned one is a confounded comparison, and the confound favours the newcomer.

**Sourced.** Neither SAP paper reports seeds or dispersion. Both were read in full to check. A
published point estimate with unknown uncertainty cannot support a significance claim in either
direction.

**Sourced.** `Agarwal et al. (2021)` (arXiv:2108.13264, NeurIPS 2021) show that comparing point
estimates of aggregate performance across a finite number of runs ignores the statistical
uncertainty those runs imply, and propose the interquartile mean with stratified bootstrap
confidence intervals for the small-n regime. This is the grounding for the `rliable` statistical
plan below.

**Author's judgment, not cited.** The specific threshold of **+0.05** is mine. It is calibrated to
clear SAP's +0.03 by a visible margin and to exceed the expected confidence-interval half-width at
n=500 per field. No source prescribes that number. It is frozen because a pre-registered arbitrary
threshold beats a post-hoc convenient one, not because it is derived.

**Also author's judgment.** The requirement that compared systems share splits, preprocessing,
hardware, stopping criteria, and seed count is this pipeline's internal evaluation standard. It
reflects ordinary practice rather than a specific citation.

### 2.5.5 EVALUATION SPEC

```
EVALUATION SPEC
- Task type: agentic retrieval + classification (ranked output)

- Primary metric: macro-averaged delta-MRR (Arm B minus Arm A) across the 4 hard fields,
  computed on eval set E1.

- Measurement method: DETERMINISTIC / functional correctness (tier 1-2 of the preference
  order). MRR is computed against ground-truth labels held in the dataset. There is a real
  oracle. NO LLM JUDGE IS USED FOR THE PRIMARY METRIC.

- Baseline: Arm A — the same LLM, same prompt scaffold, raw joined table rows, no ontology.
  Its score is UNMEASURED at blueprint time and MUST be measured at STAGE 3 before any
  ontology work is evaluated. Record it in Project_Notes.md as the frozen baseline.

- Minimum improvement that counts: +0.05 macro delta-MRR, with the 95% bootstrap CI
  excluding 0.
  Rationale: must clear SAP's schema-level +0.03 by a visible margin, and must exceed
  expected CI half-width at n=500 per field.

- Guardrail metrics (must not regress):
  * Pruning recall (gold label survives constraint reasoning): >= 0.98  [HARD]
  * Cost per prediction: <= $0.004
  * p95 end-to-end latency per prediction: <= 20 s
  * SPARQL template execution success rate: >= 0.95
  * Output schema validity rate: >= 0.99

- Kill criterion: after ONE full error-analysis-driven fix iteration, if macro delta-MRR
  <= +0.01 with 95% CI containing 0, ABANDON the agentic architecture. Do not tune further.
  Write up the null result, cite Xiang et al. (2025) on GraphRAG underperforming flat
  retrieval, and report it as a finding. A well-measured null result is a valid deliverable
  for this project.

- Eval sets:
  * E1 production-distribution: stratified sample of the temporal test split (from
    2020-07-01), 500 items per target field = 2,000 predictions. Stratified by target-value
    frequency so head and tail are both represented.
  * E2 slices: (a) head vs tail target values; (b) customers seen vs unseen in training;
    (c) per target field.
  * E3 pruning-safety set: every E1 row on which constraint pruning fired, checked for gold
    label survival. This set exists solely to police the HARD guardrail.
  * E4 failure-mode sets: constructed AFTER STAGE 5 error analysis, one per discovered mode.
    Cannot be specified now, by construction.

- n (runs/seeds): 3 independent runs per arm. Dispersion reported as stratified bootstrap
  95% CI over items (10,000 resamples) AND interquartile mean via rliable. n=1 is an
  anecdote and must be labelled as such if reported.

- Agentic reliability: pass^k with k=5 on a 100-item subset of E1, reported alongside
  pass^1. Report per-step accuracy AND task accuracy; 95% per-step over 5 steps is ~77%
  task accuracy.

- Judge validated: NO JUDGE USED for the primary metric. If an optional explanation-quality
  metric is added later, it requires the full §6 validation protocol (human labels on
  held-out data, precision and recall reported separately, temperature 0, pinned model,
  position randomised, different model from the generator) before any result is trusted.

- Error analysis: ~30 traces minimum, sampled from E1 failures. Binary verdict plus written
  critique per trace. Open-code into a failure taxonomy; do NOT start from a predefined
  list. Continue sampling until new modes stop appearing. Produce a frequency table
  (mode -> count -> % of sampled traces) in reports/error_analysis.md. Fix priority comes
  from that table, not from intuition.

- Observability: cost per inference; TTFT; p50/p95 latency; SPARQL template success rate;
  pruning recall and pruning ratio; precedent-index hit rate; per-agent tool-selection
  distribution; full per-step trace (prompt, tool call, tool result, state delta); output
  schema failure rate.

- Rollout & rollback: this is a research prototype with no production users, so "rollout"
  means the Tier 0 -> Tier 2 port at STAGE 6. Mechanism: run E1 against the HANA KGE port
  and compare to the local Oxigraph result. Guardrail: |delta-MRR_HANA - delta-MRR_local|
  <= 0.01. Rollback trigger: if parity fails, revert to the local triple store as the
  system of record, and report the discrepancy as a finding rather than hiding it.
```

### 2.5.6 Business outcome mapping

Each metric must mean something. If nobody can state what a number means for the product, the
metric is decorative.

| Metric | What it means here |
|---|---|
| +0.05 macro ΔMRR | The ontology moves the correct value materially up the suggestion list a salesperson sees |
| Pruning recall ≥ 0.98 | The system almost never removes the right answer before ranking. Below this, the feature is harmful |
| Cost ≤ $0.004/prediction | A full 2.3M-row deployment would be affordable in principle |
| p95 ≤ 20 s | Tolerable for a background autocomplete, not for a keystroke-level one |

---

## 🛑 STAGE 2.6 — Mandatory user-run gates (HARD STOP)

> **CODER: READ THIS BEFORE WRITING ANY STAGE 3 CODE.**
>
> This stage contains 2 gates that **the user runs personally**, not you. Your job is to build the
> two small artifacts that make the gates runnable, deliver them, and then **STOP AND WAIT**.
>
> **You may not begin STAGE 3 until the user has written a verdict for both gates into
> `Project_Notes.md` under the heading "Gate results".** Do not proceed on silence. Do not proceed
> on a partial result. Do not proceed because the rest of the build looks ready.
>
> If the user is unavailable, your turn ends. Report what you delivered and what you are waiting
> for. Waiting is the correct behaviour here, not a failure.

**Why these 2 gates exist.** They test the 2 assumptions that would be most expensive to discover
wrong at STAGE 5. Together they cost under 1 hour and they protect a multi-week build. Gate A can
invalidate the project's premise; Gate B can invalidate every number the project later produces.

> **PLACEMENT CORRECTED 2026-09-28. Gate A no longer runs here.** It moved to the entry of
> STAGE 2.4.2, because it needs only the parsed OBKG and holding it until 2.6 would mean building
> the ontology before knowing which fields are worth scoring. See the ordering correction at the top
> of 2.4.2. **By the time you reach STAGE 2.6, Gate A is already closed.** What remains at this
> stage is Gate B alone. The Gate A section below is kept for its decision rule and verdict
> template, which the Coder still needs at 2.4.2.

---

### Gate A — Do the field descriptions actually carry usable information?

**The assumption under test.** The entire design rests on business descriptions containing
information a model can condition on. The known good example is `SalesGroup`, whose SAP description
says it designates areas of responsibility *"within a sales office"*. Those 4 words point at
another target field. If most of the other ~990 descriptions are circular boilerplate of the form
"the payment terms applicable to the customer", there is nothing to retrieve and Arm B will
collapse towards Arm A.

#### What the Coder builds first

`scripts/gate_a_dump_descriptions.py`, which parses the SALT-KG OBKG and writes
`reports/gate_a_field_descriptions.md` containing:

1. **A focused section** for the 4 scored fields (`SalesGroup`, `CustomerPaymentTerms`,
   `ShippingCondition`, `IncotermsClassification` at item and header level). For each: field name,
   `rdfs:label`, the **full untruncated description text**, field type, owning CDS view, object node
   type, and application area.
2. **A full appendix** listing all parsed field descriptions, so the user can browse beyond the 4.
3. **A parse-coverage line**: how many fields were found, how many carry a non-empty description,
   and how many failed to parse.

No LLM. No scoring. The script extracts and formats; it does not judge.

#### What the user does, by hand

Open `reports/gate_a_field_descriptions.md`. Read the description for each of the 4 scored fields
and answer 3 yes/no questions per field.

| Question | What counts as yes |
|---|---|
| **Q1. Does it name another field?** | The text refers to another column or business object, as `SalesGroup` refers to sales office |
| **Q2. Does it state a rule or constraint?** | The text says something must, cannot, or always holds |
| **Q3. Does it restrict the legal values?** | The text lists permitted values, or names where they come from |

Fill this table in and paste it into `Project_Notes.md`:

```
### Gate results — Gate A (descriptions)
Run by: <name>            Date: <date>

| Field                      | Q1 names another field | Q2 states a rule | Q3 restricts values | Any yes? |
|----------------------------|------------------------|------------------|---------------------|----------|
| SalesGroup                 |                        |                  |                     |          |
| CustomerPaymentTerms       |                        |                  |                     |          |
| ShippingCondition          |                        |                  |                     |          |
| IncotermsClassification    |                        |                  |                     |          |

Fields with at least one yes: __ / 4
VERDICT: PASS / WEAK / FAIL
Notes:
```

#### Decision rule

| Result | Verdict | Action |
|---|---|---|
| 3 or 4 of 4 have at least 1 yes | **PASS** | The premise holds. Release the Coder to Gate B |
| 2 of 4 | **WEAK** | Proceed, but lower the expected effect. Consider dropping the 2 weak fields from scoring and say so in the README |
| 0 or 1 of 4 | **FAIL** | **Stop the build.** The premise does not hold for these fields. Options: pick different target fields whose descriptions are richer, or enrich descriptions from SAP Business Accelerator Hub, or convert the project into a measured null result. Bring this back to the PI before writing agent code |

**Time: about 30 minutes. No code to run, no cost, no dependencies.**

---

### Gate B — Does constraint pruning ever delete the correct answer?

**The assumption under test.** The constraint reasoner shrinks the candidate list before the
Decider ranks it. If an OWL axiom or the value-help data is incomplete, pruning removes the true
value, the Decider ranks a set that cannot contain the answer, and MRR for that row is 0.

**This is the most dangerous failure mode in the system because it is silent.** Nothing crashes.
The system returns well-formed ranked lists with traceable exclusion reasons, exactly as designed.
It looks like it is working. A contaminated evaluation is indistinguishable from an honest
disappointing one, so you would conclude the ontology does not help and be wrong.

#### What the Coder builds first

Two things, and nothing else from STAGE 3 or 4:

1. The ontology through **STAGE 2.4.3** (direct mapping, enrichment, OWL axioms) and the
   value-help data loaded.
2. `scripts/gate_b_pruning_recall.py`:

```
python scripts/gate_b_pruning_recall.py \
    --split train \
    --n 200 \
    --fields SalesGroup,CustomerPaymentTerms,ShippingCondition,IncotermsClassification \
    --seed 42 \
    --out reports/gate_b_pruning_recall.md
```

It must sample from the **training** split (where the answer is known and no leakage is possible),
run **only the constraint-reasoning step** (no LLM, no Decider, no agents, no API calls), and for
each row record whether the true value survived pruning.

`reports/gate_b_pruning_recall.md` must contain:

- Per field: rows tested, gold survived, **pruning recall**, and mean candidates before and after
- Overall pruning recall across all rows
- **Up to 10 worked failure cases**, each showing the row, the gold value, and **the exclusion
  reason string that killed it**. This column is the whole diagnostic value of the gate; without it
  a failure tells you that something is wrong but not what

#### What the user does

1. Run the command above. It makes **no API calls and costs nothing.**
2. Open the report and read the overall pruning recall.
3. If it is below 0.98, read the 10 failure cases and identify which axiom or which value-help
   table is responsible.
4. Paste the verdict into `Project_Notes.md`:

```
### Gate results — Gate B (pruning recall)
Run by: <name>            Date: <date>            Command: <as run>

| Field                   | Rows | Gold survived | Recall | Cands before | Cands after |
|-------------------------|------|---------------|--------|--------------|-------------|
| SalesGroup              |      |               |        |              |             |
| CustomerPaymentTerms    |      |               |        |              |             |
| ShippingCondition       |      |               |        |              |             |
| IncotermsClassification |      |               |        |              |             |
| OVERALL                 |      |               |        |              |             |

VERDICT: PASS / FAIL
If FAIL, the responsible axiom or value-help source:
```

#### Decision rule

| Overall recall | Verdict | Action |
|---|---|---|
| ≥ 0.98 **for every hard-pruned scored field**, and recall 1.0 asserted on soft-pruned fields | **PASS** | Guardrail satisfied. Release the Coder to STAGE 3. **Per C9b the decision is per-field, not overall; per C11 it applies only to hard-pruned fields.** `SALESGROUP` and `SHIPPINGPOINT` are soft-pruned because their train-only ceilings (0.93947, 0.98928) leave no headroom. `PLANT` at 0.99342 is the tightest hard-pruned field and is the one to watch |
| 0.90 to 0.98 | **FAIL, repairable** | Fix the offending axiom, rerun the gate. Do not proceed to STAGE 3 with a known-leaky reasoner |
| < 0.90 | **FAIL, structural** | The axioms or value-help data are substantially wrong. Bring back to the PI. Consider making the reasoner **advisory** (down-rank rather than delete candidates), which removes the hard failure mode at the cost of a smaller effect |

**Time: about 20 minutes once the script exists. Zero cost.**

> **A note on the repair option.** If Gate B fails structurally, the cheapest fix is to change the
> constraint reasoner from **eliminating** candidates to **down-ranking** them. A down-ranked gold
> label can still be recovered by the Decider; a deleted one cannot. That change makes pruning
> recall trivially 1.0 and turns the guardrail into a soft signal. It also shrinks the expected
> effect size, so if you take it, revisit the +0.05 threshold **with the PI, and log the change as
> a deviation** rather than editing it silently.

---

### Coder checklist for STAGE 2.6

- [ ] `scripts/gate_a_dump_descriptions.py` written and run; `reports/gate_a_field_descriptions.md` exists
- [ ] Ontology built through STAGE 2.4.3 and value-help data loaded
- [ ] `scripts/gate_b_pruning_recall.py` written and verified to make **zero API calls**
- [ ] Both reports handed to the user with a short message saying which gate to run first
- [ ] **STOPPED. Waiting for both verdicts in `Project_Notes.md`.**
- [ ] Verdicts received and recorded. Only now: proceed to STAGE 3

---

## STAGE 3 — Baseline proof of concept

> **Entry condition:** STAGE 2.6 Gate A and Gate B both have a user-written verdict in
> `Project_Notes.md`. If they do not, you are in the wrong stage.

**Purpose: produce the first number on E1.** A PoC that runs but is unmeasured has not completed
this stage.

### 3.1 Build Arm A

The simplest thing that works: one LLM call per (row, target field), raw joined table row
serialised into the prompt, no ontology, no agents, no retrieval. Ask for a ranked list of
candidate values.

### 3.2 Measure it

Run Arm A on **all of E1**, 3 runs. Compute MRR per field and macro-averaged, with bootstrap CIs.

**Write the result to `Project_Notes.md` under "Frozen baseline" with the date.** This number is
the denominator of the entire project and it may not be recomputed after ontology work begins.

### 3.3 Cheap Coder-run checks (distinct from the STAGE 2.6 user gates)

These are run by the Coder, unattended, and none of them is a gate. The 2 gates are in STAGE 2.6
and belong to the user.

1. `CREATE TABLE t (v REAL_VECTOR(4));` on the HANA free tier. Settles whether vector work can stay
   free. Record the answer.
2. Haiku 4.5 versus Opus 5 for the Decider on a 100-item slice. Settles model choice by measurement.
3. Assert the DuckDB join gives exactly 2,319,944 rows and the split boundaries match the paper.
4. Assert no raw customer identifier appears in any generated prompt.

**Do not proceed to STAGE 4 until Arm A has a number with a confidence interval.**

---

## STAGE 4 — Core implementation and orchestration

### 4.1 Architecture

LangGraph state machine. Four agents plus an orchestrator. Each agent has a job that serves the
primary metric; nothing is decorative.

```
                    ┌──────────────────┐
   (row, field) ──▶ │   Orchestrator   │ ◀── budget guard, retry, trace log
                    └────────┬─────────┘
             ┌───────────────┼───────────────┬──────────────┐
             ▼               ▼               ▼              ▼
   ┌──────────────┐ ┌───────────────┐ ┌──────────────┐ ┌─────────┐
   │   Schema     │ │   Precedent   │ │  Constraint  │ │ Decider │
   │ interpreter  │ │   retriever   │ │   reasoner   │ │         │
   └──────────────┘ └───────────────┘ └──────────────┘ └─────────┘
      SPARQL           DuckDB            SPARQL ASK       LLM call
     (templated)      (templated)        + value help    (no tools)
```

| Agent | Input | Output | Tool access (least privilege) |
|---|---|---|---|
| Schema interpreter | target field name | business definition, object node type, application area | **Read-only** SPARQL `SELECT` from a fixed template set. No `CONSTRUCT`, `INSERT`, `DELETE`, `LOAD`. 5 s timeout |
| Precedent retriever | row conditioning keys | ranked observed values from the **training split only** | **Read-only** parameterised DuckDB query, whitelisted templates only |
| Constraint reasoner | candidate set, row | pruned candidate set + a **reason string per exclusion** | Precompiled SPARQL `ASK` / `SELECT` only |
| Decider | definition, precedent, pruned candidates | ranked list (JSON) | **No tools.** One LLM call |

### 4.2 The rule that matters most

> **The LLM never writes a query that gets executed.**

All SPARQL and SQL comes from parameterised templates in `queries/`. The LLM supplies **parameter
values only**, and those are validated against an allowlist before binding.

Two reasons, and both are load-bearing:

1. **Measured unreliability.** `Gashkov et al. (2025)` show that much of a language model's apparent
   SPARQL competence is memorised from public queries rather than read from the schema in front of
   it. On a private ontology that competence is unavailable. `Pan et al. (2025)` trace the dominant
   error families to limited schema exposure.
2. **Security.** Table values flow into prompts, so prompt injection (OWASP LLM01) and insecure
   output handling (LLM02) are live risks. A templated query surface removes the attack entirely
   rather than mitigating it.

### 4.3 Budget guard (enforced, not advisory)

Read from `config/budget.yaml`, enforced in code, raising on breach:

```yaml
max_spend_usd_per_run: 25.00
max_spend_usd_total: 150.00
max_iterations_per_row: 6
max_llm_calls_per_row: 2
max_tokens_per_call: 4096
```

Fail loudly on breach. Do not silently truncate. Log cumulative spend after every call.

### 4.4 Cost controls

- **Batch API** for all evaluation runs. 50% discount, and evaluation has no latency requirement.
- **Prompt caching** on the stable prefix (system prompt + retrieved ontology block). Put the
  volatile parts (the specific row, the candidate list) **after** the last cache breakpoint.
  **Verify caching works** by asserting `usage.cache_read_input_tokens > 0` across repeated calls.
  If it reads zero, something in the prefix is changing silently.

Budget estimate at Haiku 4.5, ~18M input and ~1.8M output tokens for the full 3-run, 2-arm
evaluation: roughly $27 at list, roughly $14 with batch. Development iteration brings the project
total to $100 to $150.

### 4.5 Fallback architecture

```python
class LLMBackend(Protocol):
    def rank(self, prompt: str, candidates: list[str]) -> list[str]: ...
```

Implement `AnthropicBackend` and `GenAIHubBackend` (SAP AI Core, STAGE 6). A local open-weights
backend is a third implementation and is the fallback if the licence decision in STAGE 2.1 goes the
conservative way. Primary failure path: on API error, exponential backoff with jitter, 3 retries,
then fall back to the precedent-only ranking (no LLM) and **mark those rows in the trace** so they
can be excluded or reported separately.

---

## STAGE 5 — Guardrailed evaluation, error analysis, logging

Execute the STAGE 2.5 spec. Order matters.

### 5.1 Run the arms

Arm A (already frozen at STAGE 3), Arm B, 3 runs each, on E1. Compute per-field and macro MRR,
stratified bootstrap 95% CIs, and IQM via `rliable`.

### 5.2 Check the hard guardrail first

Compute pruning recall on E3. **If it is below 0.98, stop and fix the constraint reasoner before
looking at any MRR number.** A system that prunes away the correct answer is worse than no system,
and a headline MRR gain obtained alongside broken pruning is not a gain.

### 5.3 Error analysis (mandatory, and do it before building anything else)

This is the highest-value step and the one most often skipped. Aggregate statistics describe the
summary; they never tell you how the system fails.

1. Sample ~30 failing traces from E1 with full context: input row, SPARQL results, precedent
   values, pruned candidate set with reasons, prompt, output.
2. Binary verdict per trace (achieved the outcome, yes or no) plus a **written critique** detailed
   enough for a new reader to follow.
3. **Open-code** the failures into a taxonomy. Do not start from a predefined list.
4. Keep sampling until new failure modes stop appearing. That is the stopping rule, not the count.
5. Frequency table: mode → count → % of sampled traces, in `reports/error_analysis.md`.
6. **Fix priority comes from that table.** Not from intuition, not from what is easy.

Then build E4 failure-mode eval sets, one per discovered mode.

### 5.4 Agentic reliability

`pass^k` with k=5 on a 100-item subset, reported alongside `pass^1`. Score the **trajectory** as
well as the final answer: tool selection correctness, SPARQL template success, recovery from
malformed output. Report per-step accuracy and task accuracy together.

### 5.5 Slice reporting

Report wins **per slice** (E2). An aggregate improvement that reverses on the tail-value slice is
not an improvement, and the tail is exactly where an ontology should help most. If the gain is
concentrated in head values, say so.

### 5.6 Observability

Instrument everything in the EVALUATION SPEC observability line. Every trace gets a tag permitting
step-by-step replay of a single prediction.

---

## STAGE 6 — Port, serving, rollout, and the ADR

### 6.1 HANA Knowledge Graph Engine port

Provision HANA Cloud at **3 vCPU / 45 GB** only now, with Tier 0 results already final.

1. Load the RDF graph into KGE. Execute the same query templates through `SPARQL_EXECUTE`.
2. Re-run E1 against the HANA-backed engine.
3. **Parity check:** `|ΔMRR_HANA − ΔMRR_local| ≤ 0.01`. If parity fails, revert to local as the
   system of record and report the discrepancy.
4. **Stop the instance at the end of every session.** Paid HANA instances do not auto-stop; the
   free tier's nightly stop is a cost protection you lose on upgrade. This is the largest financial
   risk in the project.

Run the SAP HANA Cloud Capacity Unit Estimator for a 3 vCPU / 45 GB configuration, then the BTP
price estimator, **before** switching any plan from free to paid. SAP does not publish list prices.

### 6.2 Property graph engine and the ADR

Build a property graph workspace (`CREATE GRAPH WORKSPACE`), run the precedent traversal in
openCypher, and benchmark against the SPARQL equivalent.

**Expected result: little or no difference.** SALT's schema is a shallow star (document → item →
customer → address) with no deep paths, and deep traversal is where property graphs win. Report
that honestly. `Angles et al. (2019)` give the formal apparatus for describing the mapping between
the 2 models.

Write `docs/adr/0001-rdf-vs-property-graph.md`: the decision, the alternatives, the measured
evidence, and the consequences. A null benchmark result with a clear explanation is a good ADR.

### 6.3 Serving

FastAPI, single endpoint `POST /complete`, Pydantic request and response models, Dockerised. No
vLLM (inference is API based). This is a demo surface, not a production service, and should be
labelled as such.

### 6.4 Optional: SAP AI Core (Module 4b)

Gated on the user's BTP entitlement check. Two deliverables: `sap-rpt-1-oss` containerised and run
on an H100 instance through an AI Core workflow, and the Decider routed through generative AI hub.

**The setup cost is the point, not overhead.** Containerising a workload for AI Core is the SAP
MLOps skill this project exists to demonstrate.

### 6.5 Optional: Joule Studio (Module 6)

Free premium AI feature window closes **December 2026**. Schedule accordingly or drop it. Keep it
last and optional; nothing depends on it.

---

## Self-assessment checklist

**This checklist was graded by its author. It establishes completeness, never correctness. It is a
list of what I remembered, not evidence that any of it is right.**

| # | Item | Verdict |
|---|---|---|
| 1 | Version pinning | ❌ **Intentional.** I did not verify current version numbers and refuse to invent them. Mitigated by mandating `uv` lockfile generation, commit, and recording in `Project_Notes.md` (STAGE 1.3). Reproducibility is preserved; the pins are just produced by the Coder rather than by me. |
| 2 | Hardware compliance | ✅ Tier 0 local for all experiments; free-tier KGE limitation verified and designed around; no GPU purchase required |
| 3 | Provenance and licensing | ✅ Every asset has source and licence. CC-BY-NC-SA share-alike propagation stated. **One unresolved decision escalated to the user** (STAGE 2.1), deliberately not resolved by me |
| 4 | Security | ✅ PII pseudonymisation with a CI-enforced assertion; least-privilege tool scoping; templated queries eliminate LLM01/LLM02 rather than mitigating them; LLM06 addressed by data minimisation; LLM08 by no-tool Decider; LLM10 by the budget guard |
| 5 | Evaluation spec (STAGE 2.5) | ✅ Complete EVALUATION SPEC block, written before STAGE 3 |
| 6 | Pre-registered acceptance criteria | ⚠️ **Partial, and this is structural.** Primary metric, minimum improvement (+0.05), all 5 guardrails, and the kill criterion are stated with numbers. **The baseline value is deliberately unmeasured** because Arm A does not exist yet; STAGE 3 must measure and freeze it before any Arm B evaluation |
| 7 | Measurement validity | ✅ Deterministic / functional correctness, tier 1-2. No judge for the primary metric. Full §6 protocol required if a judge is ever added |
| 8 | Error analysis planned | ✅ ~30 traces, binary verdict plus critique, open-coded taxonomy, saturation stopping rule, frequency table drives fix priority |
| 9 | Statistical plan | ✅ n=3 runs, stratified bootstrap 95% CI (10,000 resamples), IQM via `rliable`, `pass^5` for the agentic path |
| 10 | Fallback architecture | ✅ `LLMBackend` protocol, 3 implementations, backoff and retry, precedent-only degradation path with trace marking |
| 11 | Budget guard | ✅ Enforced from `config/budget.yaml`, per-run and total ceilings, iteration and call caps, raises on breach |
| 12 | Reproducibility | ✅ Lockfile, fixed splits asserted against the paper, seeds, precedent-index leakage guard, versioned ontology artifacts |
| 13 | Observability | ✅ Cost, TTFT, p50/p95, SPARQL success rate, pruning recall and ratio, precedent hit rate, tool-selection distribution, full per-step traces |
| 14 | Serving, rollout, rollback | ✅ FastAPI + Docker; rollout reinterpreted honestly as the Tier 0 → HANA port with a parity guardrail and a stated rollback trigger |
| 15 | **Human gate before evaluation** (added 2026-09-23 at the user's request) | ✅ STAGE 2.6, 2 user-run gates with build instructions, decision rules, paste-ready verdict templates, and an enforced Coder halt |

**Score: 12 ✅, 2 ⚠️/partial, 1 ❌ intentional.**

---

## The 3 assumptions this blueprint most depends on

Ranked by what it would cost to discover them wrong at STAGE 5.

**1. That constraint pruning preserves the gold label.**
The whole architecture rests on the ontology narrowing the candidate set before ranking. If the
OWL axioms or value-help data are wrong, pruning removes correct answers, and every MRR number
becomes meaningless while still looking plausible. **Cost of late discovery: the entire
evaluation.** Cheapest early test: at STAGE 3, apply pruning to 200 training rows where the answer
is known and measure gold-label survival. 20 minutes of work.

**2. That the OBKG field descriptions actually contain conditioning information.**
The `SALESGROUP` description says "within a sales office", and the thesis generalises from that one
example. If most of the other ~990 descriptions are generic boilerplate, the context engine has
little to retrieve and Arm B collapses toward Arm A. **Cost of late discovery: the project's
premise.** Cheapest early test: manually read the descriptions for the 4 target fields and count
how many name another field or a constraint. 30 minutes, zero code.

**3. That row-conditional delivery is the actual bottleneck.**
Chapter 10 of the lecture argues SAP's +0.03 is explained by zero-variance features. That
explanation is mine, and it is an inference from their method rather than something they state. If
the real limit is that the descriptions are too coarse regardless of delivery, then fixing delivery
changes nothing. **Cost of late discovery: the kill criterion fires and the project reports a null
result.** That outcome is survivable and pre-planned, which is why this ranks third.

---

## Handoff

```
HANDOFF → ml-genai-coder
- Blueprint: /home/nguegnang/Documents/Industrial_projects/SAP_Ontology_AgenticAI/SAP_Ontology_Context_Engine_Implementation_Blueprint.md
- Workspace: /home/nguegnang/Documents/Industrial_projects/SAP_Ontology_AgenticAI
- Topic: An ontology-grounded context engine over SAP's SALT / SALT-KG enterprise tables, consumed
  by a LangGraph multi-agent system that completes missing sales-order fields.
- Compute envelope: No GPU. All experiments local (DuckDB + pyoxigraph). SAP HANA Cloud free tier
  (16 GB / 1 vCPU / 80 GB) for SQL and vector; free tier CANNOT run the Knowledge Graph Engine
  (triple store needs 3 vCPU / 45 GB). Paid HANA provisioned briefly at STAGE 6 only, stopped after
  every session. LLM inference via API, budget ceiling $150 total enforced in code.
- Dataset: SALT (github.com/sap-samples/salt, HF SAP/SALT) + SALT-KG (github.com/SAP-samples/salt-kg).
  4 tables, 2,319,944 rows flattened. Licence CC-BY-NC-SA 4.0 with a TDM reservation against
  commercial use on SALT-KG. Permits this research/portfolio deployment; forbids commercial use.
  LICENCE RESOLVED by the user 2026-09-23: portfolio only, no commercial deployment, so the NC
  clause and the TDM reservation are satisfied. Two obligations remain and are deliverables:
  attribution in the README, and a SPLIT LICENCE — code MIT/Apache, but ontology/, data/ and any
  results artifact containing SALT values must carry CC-BY-NC-SA 4.0. See STAGE 2.1.
- Models selected: BAAI/bge-m3 (MIT, embeddings, CPU); claude-haiku-4-5 (bulk Decider, chosen
  deliberately because the ontology pre-prunes the candidate set); claude-opus-5 (orchestrator and
  development); SAP/sap-rpt-1-oss (Apache 2.0, optional arm at STAGE 6).
- Acceptance criteria (pre-registered, frozen):
  baseline = Arm A (same LLM, raw rows, no ontology), score UNMEASURED — STAGE 3 must measure and
  freeze it | primary metric = macro-averaged delta-MRR (Arm B − Arm A) across 4 hard fields on
  eval set E1 | minimum improvement = +0.05 with 95% bootstrap CI excluding 0 | guardrails =
  pruning recall >= 0.98 (HARD), cost <= $0.004/prediction, p95 <= 20 s, SPARQL success >= 0.95,
  schema validity >= 0.99 | kill criterion = after ONE error-analysis-driven fix iteration, if
  macro delta-MRR <= +0.01 with CI containing 0, abandon the architecture and write up the null
  result citing Xiang et al. (2025).
- Measurement method: DETERMINISTIC / functional correctness (tier 1-2). MRR against ground-truth
  labels, a real oracle. NO LLM JUDGE for the primary metric. If a judge is ever added for
  explanation quality it needs the full validation protocol first.
- Eval sets specified: E1 production-distribution (500 items × 4 fields = 2,000 predictions,
  stratified by target-value frequency, from the 2020-07-01 temporal test split) | E2 slices (head
  vs tail values, customers seen vs unseen, per field) | E3 pruning-safety set (polices the HARD
  guardrail) | E4 failure-mode sets, constructible only after STAGE 5 error analysis.
- Statistical plan: n=3 independent runs per arm; stratified bootstrap 95% CI over items with
  10,000 resamples; IQM via rliable; pass^5 alongside pass^1 on a 100-item agentic subset.
- Deployment target: FastAPI + Docker, single POST /complete endpoint, demo surface only. No vLLM.
- Rollout & rollback: rollout = the Tier 0 → HANA KGE port at STAGE 6. Guardrail =
  |delta-MRR_HANA − delta-MRR_local| <= 0.01. Rollback trigger = parity failure, revert to local
  Oxigraph as system of record and report the discrepancy as a finding.
- Self-assessment: 11 of 14 ✅, 2 partial, 1 ❌. The ❌ is version pinning and it is intentional — I
  refused to invent version numbers; generate and commit a uv lockfile instead (STAGE 1.3). The
  partials are the baseline value (unmeasurable until STAGE 3, by design).
- MANDATORY HARD STOP — STAGE 2.6: two gates that THE USER runs, not you. Build
  scripts/gate_a_dump_descriptions.py and scripts/gate_b_pruning_recall.py, build the ontology
  through STAGE 2.4.3, deliver both reports, then STOP. Do NOT start STAGE 3 until the user has
  written a verdict for BOTH gates into Project_Notes.md under "Gate results". Do not proceed on
  silence, on a partial result, or because the rest of the build looks ready. If the user is
  unavailable your turn ends: report what you delivered and what you are waiting for. Gate B's
  script must make ZERO API calls.
- Stages most likely to need deviation: STAGE 2.4.2, parsing the SALT-KG OBKG, because its
  serialisation format is not documented in the repository README and must be discovered from the
  files. STAGE 6.1, HANA KGE, because SPARQL_EXECUTE's behaviour under the free-to-paid upgrade
  path is unverified. STAGE 4.4, prompt caching, because the cache-hit assertion may reveal a
  silent prefix invalidator.
- Do not re-litigate: dataset choice (SALT-KG over plain SALT, settled in Phase 1); scope of scored
  fields (4 hard fields, SalesOffice and Plant excluded as degenerate, settled in Phase 2); the
  decision to build the ontology rather than download SAP's (the user's stated learning objective —
  SAP's OBKG is the ANSWER KEY, not the deliverable); local-first infrastructure (settled after the
  free-tier KGE limitation was verified); Python as the language.
```

---

## Appendix: stage to module map

| Blueprint stage | Course module | Primary learning outcome |
|---|---|---|
| STAGE 2.3 | Module 0 | SAP VDM, CDS views, the sales-order process |
| STAGE 2.4 | Module 1 | RDF, RDFS, OWL, SHACL, relational-to-RDF lifting |
| STAGE 2.5, 4.2 | Module 2 | SPARQL, GraphRAG, hybrid retrieval, API design |
| STAGE 4 | Module 3 | LangGraph, tool calling, state, self-correction |
| STAGE 3, 5 | Module 4 | MRR, ablation design, stratified sampling, CIs |
| STAGE 6.1, 6.2 | Module 5 | HANA KGE, Property Graph Engine, the ADR |
| STAGE 6.4, 6.5 | Modules 4b, 6 | SAP AI Core MLOps, Joule Studio |
