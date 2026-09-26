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

**Step 2.4.2 — semantic enrichment from the OBKG.** Parse the SALT-KG metadata and attach, at
**schema level**, for each of ~990 fields: `rdfs:label`, `rdfs:comment` (the business definition),
field type, owning CDS view, object node type, and application area (for example `SD-SLS`). Emit
`ontology/salt_enriched.ttl`.

Worked target, the running example from the lecture:

```turtle
salt:SALESGROUP a owl:DatatypeProperty ;
    rdfs:label   "Sales Group" ;
    rdfs:comment "A group of sales people who are responsible for processing sales of
                  certain products or services. Use: ... designate different areas of
                  responsibility within a sales office ..." ;
    salt:fieldType       "Char String" ;
    salt:belongsToView   salt:I_SalesDocument ;
    salt:objectNodeType  salt:SalesDocument ;
    salt:applicationArea "SD-SLS" .
```

**Step 2.4.3 — OWL axioms.** `Mulang' et al. (2026)` state their graph lacks class hierarchies,
class-instance relations, transitivity, inverse, and reflexivity. Add:

- A class hierarchy over object node types, grouped by application area
- `owl:inverseOf` between `salt:belongsToDocument` and `salt:hasItem`
- `owl:TransitiveProperty` on organisational containment
- `owl:FunctionalProperty` on single-valued target fields
- A cardinality restriction encoding "every sales group sits within exactly 1 sales office"

Emit `ontology/salt_axioms.ttl`.

**Step 2.4.4 — SHACL validation.** Write shapes encoding real business rules. Run against all
2,319,944 rows. **Expect violations and do not suppress them.** Write the violation frequency table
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

Run **Gate A first.** It is cheaper and it fails harder.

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
| ≥ 0.98 | **PASS** | Guardrail satisfied. Release the Coder to STAGE 3 |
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
