# Developer log

Chronological record of errors, root causes and fixes. Written by the coder only.

## [2026-09-23 22:40] — NVIDIA driver not reachable
- **Error:** `nvidia-smi` → "couldn't communicate with the NVIDIA driver"; `torch.cuda.is_available()` → False
- **Root cause:** host driver issue, outside the project.
- **Fix:** none needed. Blueprint STAGE 1.1 runs all tiers on CPU (bge-m3 embeds ~3,000 short texts).
- **Files modified:** none

## [2026-09-23 22:47] — gitleaks reported 224 findings
- **Error:** `gitleaks detect --no-git` → "leaks found: 224"
- **Root cause:** filesystem scan descended into `.venv/` (test fixtures and sample keys inside third-party packages).
- **Fix:** `.gitleaks.toml` extends the default rules and allowlists `.venv/`, caches and `mutants/`. Rescan: no leaks.
- **Files modified:** `.gitleaks.toml`

## [2026-09-23 22:45] — Falsification of tests/test_config.py (gate 8 fallback)
- **Error:** mutant `expected_joined_rows: Field(gt=0) → Field(ge=0)` survived; validation/test overlap check untested.
- **Root cause:** no test exercised those two rules.
- **Fix:** added `test_zero_expected_rows_rejected`, `test_validation_test_overlap_rejected`. All 11 hand mutants now killed
  (extra=forbid, frozen, DateRange order, train/val overlap, val/test overlap, target/excluded clash, gt→ge per-run,
  run≤total, budget file ignored, rows gt→ge). Mutmut diff-scoping needs git; the workspace has no repository yet.
- **Files modified:** `tests/test_config.py`

## [2026-09-23 22:55] — Stop-hook gate re-run failed: ruff F401, pytest collection, pip-audit skipped
- **Error:** (1) `F401 yaml imported but unused` in `src/salt_ctx/config.py:13`. (2) `ModuleNotFoundError: No module named 'hypothesis'`.
  (3) pip-audit skipped: no `requirements.txt`.
- **Root cause:** (1) coder error: gates were run on the reference solution, then the exercise stub was restored without
  re-running ruff, leaving `yaml` unused. (2) the hook resolves tools from PATH, which is anaconda, not `.venv`.
  (3) blueprint names the lockfile `requirements.lock`; the hook audits `requirements.txt`.
- **Fix:** (1) moved parsing into coder-owned `read_yaml_mapping()` (also rejects empty/non-mapping YAML), with 5 new tests,
  falsified (mapping check off → 3 fail; `safe_load`→`unsafe_load` → 1 fail). Gates now run on both the stub and the solution.
  (2) not fixable in code: user must launch Claude Code with `.venv` activated. (3) `requirements.txt` → symlink to `requirements.lock`.
- **Open by design:** 9 tests fail until the user completes Exercise 1.1 (`load_config`).
- **Files modified:** `src/salt_ctx/config.py`, `tests/test_config.py`, `requirements.txt` (symlink), `learning/solutions/ex1_1_load_config.py`

## [2026-09-24 20:45] — Stop-hook pytest collection error (recurring, environmental)
- **Error:** `ModuleNotFoundError: No module named 'hypothesis'` from `/home/nguegnang/anaconda3/.../importlib`.
- **Root cause:** the hook runs `pytest` from PATH (anaconda base), not `.venv`. The project's dependencies live only in `.venv`.
  Same run with `.venv/bin/pytest tests/ -q -m "not live"`: 20 passed.
- **Fix:** none in code (installing test deps into anaconda base would pollute a shared environment). Requires the user to
  launch Claude Code with `.venv` activated, or to put `.venv/bin` first on PATH for this project.
- **Files modified:** none

## [2026-09-24 21:30] — Component 2 (acquire): 3 defects found while building
- **Error 1:** live test `test_live_github_licence_matches_manifest` failed: `assert ...startswith('Attribution-NonCommercial...')`.
  **Root cause:** assertion written from memory; real file starts "Creative Commons Attribution-...". Download and SHA-256 were correct.
  **Fix:** assertion corrected to the observed first line. Lesson: never assert text not yet observed.
- **Error 2:** exercise stub made `hashlib` unused (F401), repeating the 2026-09-23 config defect.
  **Root cause:** stubbing the whole function body removes every use of its imports.
  **Fix:** stubs now keep the first and last lines (`digest = hashlib.sha256()` / `return digest.hexdigest()`);
  procedure: run all gates on BOTH stub and solution states before handing over.
- **Error 3:** `test_acquire_all_wires_both_sources` expected key `saltkg`; subdir is `salt-kg`. Test bug, fixed.
- **Falsification:** 14 hand mutants (chunked read, verify off, skip-without-hash, no .part cleanup, no verify in fetch,
  HF revision "main", GitHub revision "main", no raise_for_status, token dropped, commit unpinned, `..` allowed,
  absolute path allowed, backslash allowed, timeout unchecked) all killed.
- **Files modified:** `src/salt_ctx/acquire.py`, `src/salt_ctx/config.py`, `config.yaml`, `scripts/download_data.py`,
  `tests/test_acquire.py`, `tests/test_config.py`, `pyproject.toml` (httpx declared; lockfile unchanged in versions)

## [2026-09-24 21:55] — Stop-hook pytest collection error, recurrence (see 2026-09-24 20:45)
- **Error:** same `No module named 'hypothesis'` from anaconda's pytest, now for `test_config.py` and `test_acquire.py`.
- **Root cause / fix:** unchanged; environmental. In `.venv`: 9 failed (Exercise 2.1 stub, by design), 36 passed.
- **Files modified:** none

## [2026-09-25 00:40] — Component 3 (relational): 2 defects found while building
- **Error 1:** first version of `check_database` tested that each split's dates lie inside its configured range.
  **Root cause:** the `split` column is assigned from those same ranges, so the check could never fail (tautology).
  **Fix:** replaced with a check against an independent source: rows in SAP's released test file must be exactly the rows
  our date ranges put in `test` (`IS DISTINCT FROM`, both directions tested).
- **Error 2:** bandit B608 (SQL built from strings) on 6 lines after I removed `# nosec` comments that bandit had called
  unused. **Root cause:** the comments carried trailing text (`# nosec B608 - reason`), which bandit parsed as test names;
  its "no failed test" warning is emitted for every active suppression and does not mean the marker is unneeded.
  **Fix:** bare `# nosec B608` per line; the justification (identifiers validated by config patterns or a column
  allow-list, values always bound) lives in 1 module comment.
- **Falsification:** 16 hand mutants (split labels swapped, date cast dropped, inclusive end, pandas index kept, full path
  as source_file, split condition inverted, CREATE without REPLACE, row count one-sided, no-split rows ignored, released
  split checked one way, `>1`→`>=1`, DISTINCT dropped, column allow-list removed, manifest check removed, test_file check
  removed, ColumnName pattern loosened) all killed. Gap found on the way: no test for the `test_file` validator; added.
- **Files modified:** `src/salt_ctx/relational.py` (new), `src/salt_ctx/config.py`, `config.yaml`, `setup.cfg`,
  `scripts/build_database.py` (new), `tests/test_relational.py` (new), `tests/test_config.py`

## [2026-09-25 01:05] — Stop-hook pytest: 9 failures in test_relational.py (open by design)
- **Error:** `AttributeError: 'NoneType' object has no attribute 'fetchone'` at `src/salt_ctx/relational.py:123`, 9 tests.
- **Root cause:** Exercise 3.1 stub (`query = ""`) awaiting the user. DuckDB returns `None` for an empty statement.
  Every failing test calls `multi_valued_documents`; the other 72 pass. With the reference solution: 81 passed.
- **Fix:** none by the coder; writing the query is the user's exercise. No commit is proposed until it passes.
- **Note:** the hook's pytest now imports `hypothesis`, so the environment issue logged 2026-09-24 20:45 no longer recurs.
- **Files modified:** none

## [2026-09-25 01:40] — STAGE 2.3 join built after a misread user decision
- **Error:** the first Component 3 build loaded the released tables without the blueprint's join.
  **Root cause:** coder error. The user's "do not do any joined table" referred to the row-count discussion; I applied it
  to the blueprint join and did not confirm the ambiguity. Lesson: when a user answer could close 2 open questions,
  restate which one it closes before acting.
  **Fix:** `queries/flatten_items.sql` (Listing 1 logic, released columns + Listing 1 geography), `check_join`
  (row count vs items; `EXCEPT ALL` both ways vs released JoinedTables), `JoinConfig` in config. Project_Notes D1 rewritten.
- **Falsification:** 11 join mutants; 2 survived: `EXCEPT ALL`→`EXCEPT` (no test had a duplicated row) and
  `check_join` not called from `check_database`. Added `test_duplicated_reference_row_reported` and
  `test_check_database_includes_join_check`; both now killed (11/11). Original 16 mutants re-run: 16/16. Join config
  validators: 3/3.
- **Files modified:** `queries/flatten_items.sql` (new), `src/salt_ctx/relational.py`, `src/salt_ctx/config.py`,
  `config.yaml`, `scripts/build_database.py`, `tests/test_relational.py`, `tests/test_config.py`, `README.md`,
  `Project_Notes.md`

## [2026-09-25 01:30] — Stop-hook pytest: same 9 Exercise 3.1 failures after the join rebuild (open by design)
- **Error:** `AttributeError: 'NoneType' object has no attribute 'fetchone'` at `src/salt_ctx/relational.py:136`, 9 tests.
- **Root cause:** unchanged from the 01:05 entry: Exercise 3.1 stub (`query = ""`) awaiting the user; the line number moved
  because the join code was added above it. With the reference solution: 96 passed.
- **Fix:** none by the coder (user's exercise). No commit proposed until it passes.
- **Files modified:** none

## [2026-09-25 14:30] — User's Exercise 3.1 passes tests but fails gates 1 and 4 (open, user to fix)
- **Error:** black wants the redundant outer parentheses removed; bandit B608 on the f-string query (no `# nosec B608`).
  `src/salt_ctx/relational.py`, `multi_valued_documents`.
- **Root cause:** exercise code written without the style/security markers the other queries carry.
- **Fix:** none by the coder; the guide (Ch. 3, "Exercise 3.1 (done: review)") gives the user the fix steps.
  Tests: 96 passed, 1 deselected. No commit proposed until all gates pass.
- **Also fixed in the guide:** Ch. 3 test counts conflated file-level (42 tests: 9 failed/33 passed -> 42 passed) and
  suite-level (96) numbers; now given per command.
- **Files modified:** none in the codebase

## [2026-09-25 14:40] — Stop-hook: black + bandit fail on the user's Exercise 3.1 query (recurrence of 14:30 entry)
- **Error / root cause:** as logged at 14:30; `multi_valued_documents` query (user's code). pytest passes (96).
- **Fix:** left to the user by design (guide Ch. 3, "Exercise 3.1 (done: review)"). No commit proposed until gates pass.
- **Files modified:** none

## [2026-09-26 04:10] — Stop-hook: ruff F821 + bandit B608 + mypy, all from user-side exercise edits (open, user to fix)
- **Error:** (1) ruff F821 and mypy errors in `src/salt_ctx/ex3_1_multi_valued_documents.py`, a copy of
  `learning/solutions/ex3_1_multi_valued_documents.py` placed in the package (snippet, not a module).
  (2) bandit B608 on the user's query in `multi_valued_documents`: `# nosec B608` not yet added.
- **Root cause:** user edits in progress on Exercise 3.1.
- **Fix:** user guided (chat 2026-09-26): delete the stray copy; add `# nosec B608` after the closing quote (placement
  verified with bandit 1.9.4). pytest 96 passed. No commit proposed until all gates pass.
- **Files modified:** none by the coder

## [2026-09-26 04:20] — Stop-hook: bandit B608 on the user's Exercise 3.1 query (open, user to fix)
- **Error:** B608 at `src/salt_ctx/relational.py` `multi_valued_documents`; `# nosec B608` absent from the saved file.
  Stray solution copy removed by the user; black, ruff, mypy, pytest (96), pip-audit, gitleaks now pass.
- **Fix:** user to add `# nosec B608` after the closing quote on line 139 and save. No commit proposed until bandit passes.
- **Files modified:** none by the coder

## [2026-09-26 04:35] — black fails on the user's rewritten Exercise 3.1 query (open, user to fix)
- **Error:** layout only (bracket placement, 1 space before `#` instead of 2). bandit now passes; ruff, mypy,
  pytest (96), pip-audit, gitleaks pass.
- **Fix:** user to run `.venv/bin/black src`. No commit proposed until black passes.
- **Files modified:** none by the coder

## [2026-09-26 04:50] — All gates green after the user's Exercise 3.1 (resolves 14:30, 04:10, 04:20, 04:35 entries)
- black, ruff, mypy, bandit, pytest (96 passed, 1 deselected), pip-audit, gitleaks: pass (coder re-run).
- Gate 8 on the user's query: 3 hand mutants (`>1`->`>=1`, DISTINCT dropped, GROUP BY widened) all killed.
- **Files modified:** none by the coder

## [2026-09-26 13:45] — Component 4 (direct mapping): 4 defects found while building
- **Error 1:** stop-hook black/ruff E501 on `direct_mapping.py:386`. **Root cause:** a `sed` edit (adding `?s` to the
  SPARQL projection) lengthened a line and I did not re-run black. **Fix:** black; gates re-run.
- **Error 2:** `RuntimeError: The SPARQL query does not contains variable ?s in its SELECT projection`.
  **Root cause:** pyoxigraph `substitutions` requires the substituted variable in the projection. **Fix:** `SELECT ?s ?p ?o`.
- **Error 3:** `expected_counts` distinct count off by 1 on the W3C Section 2.1 fixture. **Root cause:** in DuckDB,
  `count(DISTINCT (key, c))` counts rows where `c` is NULL, since the row value itself is not NULL. **Fix:**
  `FILTER (WHERE c IS NOT NULL)`. Found by comparing the SQL oracle with the generator on the spec example.
- **Error 4:** bandit B101 on 2 `assert`s used for type narrowing. **Fix:** explicit `RuntimeError`/`TypeError`.
- **Finding (not a defect):** SALT stores missing values as `''`, never NULL (percentages match Klein et al. 2025,
  Table 8). Awaiting user decision on mapping `''` (A: as missing / B: as literal).
- **Files modified:** `src/salt_ctx/direct_mapping.py` (new), `src/salt_ctx/config.py`, `config.yaml`, `.gitignore`,
  `scripts/build_direct_mapping.py` (new), `tests/test_direct_mapping.py` (new)

## [2026-09-26 16:12] — Component 4: empty-string rule (D2) and falsification
- **Change:** `ontology.empty_string_is_missing` (user decision A): `''` gives no literal and no reference triple;
  SQL counts, dangling check and round trip apply the same rule. Expected triples 56,448,679 -> 52,948,707
  (-3,499,972 = sum of the per-column `''` counts, COMPUTED).
- **Falsification:** 14 hand mutants on `direct_mapping.py`; 1 survived: `any` -> `all` in the missing-FK-column test
  (indistinguishable with single-column FKs). Added `test_composite_foreign_key_with_1_missing_column_gives_no_reference`
  (W3C Section 3, "where none of the column values is NULL"); now killed. 14/14.
- **Exercise 4.1 stub:** FK loop body of `schema_triples`; solution in `learning/solutions/`. Stub state: 3 failed
  (by design), 131 passed.
- **Files modified:** `src/salt_ctx/direct_mapping.py`, `src/salt_ctx/config.py`, `config.yaml`,
  `tests/test_direct_mapping.py`

## [2026-09-26 16:55] — gitleaks gate ran > 10 min after the full direct-mapping build
- **Error:** `gitleaks detect --no-git` did not finish within 600 s.
- **Root cause:** the filesystem scan read the generated, git-ignored RDF outputs (3.4 GB Turtle, 6.4 GB store).
  Also: my `pkill -f "gitleaks detect"` matched its own shell and killed the command (exit 144); use `pgrep -x`.
- **Fix:** `.gitleaks.toml` allowlists `data/rdf/`, `data/oxigraph/`, `data/*.duckdb`, like `.venv/`. Scan: 43 s, no leaks.
- **Files modified:** `.gitleaks.toml`

## [2026-09-26 17:00] — Stop-hook pytest: 3 failures from the Exercise 4.1 stub (open by design)
- **Error:** `test_foreign_key_becomes_object_property_with_domain_and_range`, `test_schema_triple_count` (13 vs 19),
  `test_real_schema_shape` (0 object properties vs 6).
- **Root cause:** Exercise 4.1 stub in `schema_triples` (FK loop body) awaiting the user. With the reference solution:
  134 passed.
- **Fix:** none by the coder (user's exercise). No commit proposed until it passes.
- **Files modified:** none

## [2026-09-26 17:40] — Stop-hook pytest: same 3 Exercise 4.1 failures (recurrence of 17:00 entry, open by design)
- Guide-only changes this turn (Ch. 4 SPARQL syntax page + reading routine); no code changed. 131 passed.
- **Files modified:** none in the codebase

## [2026-09-26 18:40] — Security review for guide Ch. 2: 1 untested defence found
- **Gap:** token masking (`SecretStr`) had no test; only the gitleaks gate covered secrets.
- **Fix:** `test_secret_token_is_masked_when_printed` (tests/test_config.py). Falsified: `hf_token: str` -> test fails.
- **Also verified (no code change):** no `verify=False` anywhere (TLS verification on, bandit B501 would flag it);
  PyYAML reads unquoted `0010` as octal 8 (config has no such code; hashes/commit ids are pattern-validated).
- **Guide:** Ch. 2 Python + YAML syntax pages, security table (11 threats -> defence -> proving test -> source),
  code-reading routine; Ch. 3 SQL syntax page + reading routine (PostgreSQL logical evaluation order).
- **Files modified:** `tests/test_config.py`

## [2026-09-26 20:10] — Stop-hook pytest: same 3 Exercise 4.1 failures (recurrence of 17:00 entry, open by design)
- Guide-only changes this turn (syntax references rewritten as manual-style entries); no code changed. 132 passed.
- **Files modified:** none in the codebase

## [2026-09-27 10:40] — Stop-hook gitleaks killed (exit 137) while scanning generated RDF data
- **Error:** hook `gitleaks detect --no-git --no-banner --redact` failed with no output; direct run: exit 137 (SIGKILL,
  out of memory), 6.6 GB RSS even with `--max-target-megabytes 100`. Scanning `data/oxigraph` alone ran > 600 s.
- **Root cause:** the `.gitleaks.toml` path allowlist suppresses findings but does not stop gitleaks from reading the
  generated files: 3.4 GB Turtle in `data/rdf/`, 6.4 GB store in `data/oxigraph/` (many medium files). The 43 s pass on
  2026-09-26 depended on free memory; today 24 of 31 GB are in use.
- **Fix:** pending user decision: move the generated RDF outputs out of the project tree (config `ontology.abox_file`,
  `ontology.store_dir`), or adjust the global hook. Not changed unilaterally.
- **Also open:** the same 3 Exercise 4.1 test failures (by design).
- **Files modified:** none

## [2026-09-27 11:00] — Stop-hook: gitleaks (memory) and 3 Exercise 4.1 failures, recurrence of 10:40 entry
- No change this turn (explanation to the user only). gitleaks fix awaits the user's A/B/C decision; the 3 pytest
  failures await Exercise 4.1.
- **Files modified:** none

## [2026-09-27 11:15] — Stop-hook: gitleaks passed this time; 3 Exercise 4.1 failures remain (open by design)
- gitleaks PASSED in this run (more free memory: 9.3 GB available vs about 6 GB at 10:40), which confirms the
  10:40 failure depends on free RAM. Lasting fix (moving generated RDF out of the tree) still awaits the user.
- pytest: same 3 failures, waiting for Exercise 4.1. No commit proposed.
- **Files modified:** none

## [2026-09-27 20:30] — Stop-hook: only the 3 Exercise 4.1 failures remain (open by design)
- gitleaks passes (user freed RAM: 15 GB free; scan 33 s, peak 8 GB). pytest: 3 failures await Exercise 4.1.
- **Files modified:** none

## [2026-09-28 02:35] — Component 4 (STAGE 2.4.1) complete: user's Exercise 4.1 verified
- All gates pass (coder re-run): black, ruff, mypy, bandit, pytest 135 passed / 1 deselected, pip-audit, gitleaks.
- Gate 8 on the user's loop: 3 hand mutants (range = own class, DatatypeProperty instead of ObjectProperty, domain
  dropped) all killed. `ontology/salt_direct.ttl` equals the code's output (119 triples): no rebuild needed.
- **Files modified:** none by the coder

## [2026-09-28 20:40] — STAGE 2.4.2 steps 1-2 (integrity gate, Gate A report) per the revised blueprint
- **Built:** `src/salt_ctx/obkg.py` (integrity check, exact-name field lookup, definition parser, Gate A renderer),
  `scripts/gate_a_dump_descriptions.py`, `config/kg_aliases.yaml`, `config/ddic_types.yaml` (SAP wording verbatim),
  `obkg` config section with pinned SHA-256 of the vendored files, `tests/test_obkg.py` (21 tests).
- **Results:** integrity 6,955 values / 0 mismatches; report 5 scored columns, 990 fields, 639 described, 0 failures.
- **Defects while building:** (1) first parser used a regex with no capture group (would raise on `group(1)`);
  rewritten after inspecting the real separator (2 spaces after a heading; multi-word headings exist). (2) long
  literal table lines (E501); verdict table now generated. (3) mypy no-any-return in `find_field`.
- **Finding:** SALESGROUP, CUSTOMERPAYMENTTERMS, SHIPPINGCONDITION also exist in I_SALESDOCUMENTITEM; name-only lookup is
  ambiguous, so every scored column names its view (C4 in Project_Notes).
- **Falsification:** 6 hand mutants (scalar/field changes ignored, field count unchecked, lookup by target_column,
  duplicates accepted, description truncated): 6/6 killed. All 7 gates green, 156 tests.
- **Files modified:** see above; `config.yaml`, `src/salt_ctx/config.py`, `README.md`, `Project_Notes.md`

## [2026-09-28 23:25] — Gate A report layout: summary table wrapped and rows were ambiguous (user report)
- **Error:** the verdict table sat in a code block, 104 characters wide; in a preview pane (about 700 px) every row
  wrapped, so the Q3 and "Any yes?" separators appeared under the next field (reproduced with a headless-Chrome
  screenshot).
- **Fix:** (1) a per-field answer table (1 row per question, plus a column for the justifying words) directly under
  each description; (2) the summary is now a real Markdown table, 84 characters wide, numbered rows, short headings,
  full questions and "what counts as yes" (verbatim from blueprint STAGE 2.6) listed above it. Re-screenshotted:
  every cell bordered, no wrapping. Tests: answer sheet per field; summary numbered, <= 90 characters, equal columns.
- **Files modified:** `src/salt_ctx/obkg.py`, `tests/test_obkg.py`, `reports/gate_a_field_descriptions.md`

## [2026-09-29] — Gate A report: added a Q1 reference list (user request)
- **Change:** section 0 lists the 31 SALT columns (read from the released parquet schema) with SAP's label, so the
  user can check Q1 ("names another field") against business words. Section 3 (990 fields) stays as the full list.
- **Tests:** reference rows rendered in order before section 1; absent when no reference is passed. 160 tests.
- **Files modified:** `src/salt_ctx/obkg.py`, `scripts/gate_a_dump_descriptions.py`, `tests/test_obkg.py`,
  `reports/gate_a_field_descriptions.md`

## [2026-09-29] — C1-C7 adjudicated; C4 applied; new conflict C8 found in the enriched file
- **Applied:** C4 (`ADDRESSID_*` -> `I_CUSTOMER.ADDRESSID`, all 9 aliases resolve with definitions). C1, C2, C5 already
  matched the code. C7 already holds in code and tests (2,319,540).
- **Verified:** C3 file measurements and the paper's Section 2 (p. 3) and Table 3 (p. 7) wording. SAP Help annotation
  quotes not retrievable (login redirect).
- **Found (C8):** the vendored builder attaches `valueHelp` via `target_column or fieldName.lstrip("_")`: only 26 of 72
  attachments are on `fieldName == target_column` records; 34 on associations (incl. `_PRICELISTTYPE` via its wrong
  target_column), 12 on same-named fields in the other view. Not reconciled; raised to the user.
- **Held:** C6 rewrite waits for the C8 decision (reproduce the pinned artifact exactly, or correct it).
- **Files modified:** `config/kg_aliases.yaml`, `Project_Notes.md`

## [2026-09-29] — C6/C8: builder rewritten as original code; third-party files deleted
- **Built:** `src/salt_ctx/business_context.py`, `scripts/build_business_context.py`, `config/business_context.yaml`;
  SAP source `sapcr` pinned (commit 3ff3101f, 2 files, SHA-256) and fetched by `download_data.py`;
  `tests/test_business_context.py` (14). Enriched outputs re-pinned.
- **Results:** integrity 6,955/0; `valueHelp` on 23 records; one-time equivalence vs the third-party artifact: only the
  49 frozen removals differ; context views/columns equal; CSV byte-identical. Component and 15 reference-view values
  match SAP's pinned file directly.
- **Falsification:** 6 hand mutants; 2 survived the first fixtures (name==target check dropped; identifiers given
  references) because the fixture could not tell the difference. Fixture sharpened (a PLANT field in the table with
  empty target; an existing entity for CREATIONDATE); now 6/6 killed.
- **Deleted:** `scripts/vendor/`, `data/raw/salt-kg-enriched-thirdparty/` (hashes in PROVENANCE.md).
- **Files modified:** `config.yaml`, `src/salt_ctx/config.py`, `src/salt_ctx/acquire.py`, `tests/test_acquire.py`,
  `PROVENANCE.md`, `Project_Notes.md`, `README.md`, `reports/gate_a_field_descriptions.md`

## [2026-09-29] — Suite errors and gitleaks findings after adding the `sapcr` source (both fixed)
- **Error 1:** 18 errors + 8 failures in `tests/test_relational.py`: `ValidationError ... DatasetConfig` (missing
  `sapcr`). **Root cause:** the test builds a DatasetConfig by hand with only 2 sources; `sapcr` is now required.
  **Fix:** fixture gains a `sapcr` source. I had run only the new test file before the full suite.
- **Error 2:** gitleaks "leaks found: 3063", all `generic-api-key` in `data/raw/sap-cr/` (SAP object names in SAP's
  public, Apache-2.0 release list; git-ignored, SHA-256 pinned). **Fix:** `.gitleaks.toml` allowlists exactly
  `^data/raw/sap-cr/`. Rescan: no leaks.
- **State:** all 7 gates green; 173 passed, 1 skipped (one-time equivalence, by design), 1 deselected.
- **Files modified:** `tests/test_relational.py`, `.gitleaks.toml`, `tests/test_business_context.py` (lint)

## [2026-09-29] — STAGE 2.4.2b-g enrichment built; lint/type failures fixed; 2 mutants killed
- **Built:** `src/salt_ctx/enrichment.py`, `scripts/build_enrichment.py`, `tests/test_provenance.py` (24 tests),
  config `obkg.business_context_file/rules_file/enriched_ontology/provenance_graphs`, rules `property_columns`.
  Output `ontology/salt_enriched.trig`: 883 quads in 3 named graphs.
- **Error 1 (Stop hook):** black would reformat `enrichment.py`; ruff E501 x4 (lines > 100). **Root cause:** I ended a
  turn before running the gates (the permission classifier had blocked the next commands). **Fix:** `black`; docstring
  rewrapped.
- **Error 2:** mypy x4: `find_field` expects `dict` not `Mapping`; `q.object.value` on a union that includes `Triple`;
  bare `dict` in the script; `dict[Literal[...], str]` not accepted as `Mapping[str, str]` (Mapping is invariant in
  its key). **Fix:** `obkg: dict[str, Any]`; `isinstance(q.object, ox.Literal)` guard; `dict[str, Any]`; keys copied
  with `str(tier)`.
- **Falsification (gate 8 fallback; project is not a git repo, so no diff for mutmut):** 11 hand mutants. 2 survived:
  (a) dropping `salt:confidence` on value-help nodes (only the built-file test checked it, and that reads the file on
  disk, not the mutated code); (b) dropping the component de-duplication. Tests sharpened; 11/11 killed.
- **State:** black, ruff, mypy, bandit, pip-audit, gitleaks green; pytest 197 passed, 1 skipped, 1 deselected.
- **Known debt:** the built-file tests read `ontology/salt_enriched.trig` as committed; a stale file would not be
  detected unless the build is re-run (it is deterministic, so a rebuild + SHA check would detect it).
- **Files modified:** `config.yaml`, `config/business_context.yaml`, `src/salt_ctx/config.py`, `Project_Notes.md`

## [2026-09-29] — C9 and C10 applied; C11 raised
- **C10:** `component_names` now per code with document, page, URL (SAP release notes); the coder downloaded the 3
  PDFs and checked all 6 strings with pdftotext (SHA-256 in PROVENANCE.md). Business context rebuilt: only BC's area
  name changed (null -> "Basis Components"); CSV byte-identical; 2 JSON files re-pinned in `config.yaml`.
- **C9:** `relational.split_cardinality` (distinct non-empty values in 1 split; address columns via the addresses
  the split's rows reference); `enrichment.field_kind` per the adjudication; new named graph
  `urn:salt:derived-from-data`. Result 18 codeList / 13 identifier.
- **Found while checking C9 (raised as C11):** the adjudication's numbers are train + validation, not train. Same
  classification; different recall ceilings (SALESGROUP 0.939 on train alone).
- **Error:** `test_component_hierarchy` failed: 40 quads, 37 distinct. **Root cause:** after C10 names and codes are
  both `sap-primary`, so a named node got `salt:provenance "sap-primary"` twice. **Fix:** de-duplicate the output
  (`dict.fromkeys`), which also replaced the separate `seen` set.
- **Falsification:** 19 hand mutants on the new lines; 2 survived (name triples moved to another graph; name looked
  up by area instead of component). Test sharpened; 19/19 killed.
- **State:** all 7 gates green; pytest 210 passed, 1 skipped, 1 deselected.
- **Files modified:** `config.yaml`, `config/business_context.yaml`, `src/salt_ctx/{config,enrichment,relational,
  business_context}.py`, `scripts/build_{enrichment,business_context}.py`, `tests/test_{provenance,relational}.py`,
  `PROVENANCE.md`, `Project_Notes.md`, `ontology/salt_enriched.trig`

## [2026-09-29] — Guide Chapter 5 written; Exercise 5.1 stub installed (suite red by design)
- **Guide:** `learning/guide/chapters/ch05_enrichment.tex` (lessons G1-G5, S11, P11-P13; SPARQL/TriG/SQL
  reference entries; clause-by-clause build on `salt_enriched.trig`; 4 exercises), practice file
  `learning/practice/ch05_toy.py`, worksheet `learning/exercises/ch05_worksheet.md`, solution
  `learning/solutions/ex5_1_component_hierarchy.py`. Every output in the chapter was produced by running it.
  `main.tex`: `upquote=true` for listings (straight quotes in code, all chapters).
- **Exercise 5.1 stub:** `enrichment.component_hierarchy_quads` part 1 (5 quads) removed and part 2 raises
  `NotImplementedError`; `RDF_TYPE` import marked `# noqa: F401` until the user uses it.
- **Expected state until the user finishes:** `tests/test_provenance.py` 3 failed, 28 passed; suite 3 failed,
  207 passed, 1 skipped, 1 deselected; `build_enrichment.py` stops with NotImplementedError. Verified that the
  solution restores 31 passed / 210 passed and the byte-identical TriG (sha256 62e2706e...).

## [2026-10-08] — Exercise 5.1 completed by the user; stub markers removed
- **Verified:** user's `component_hierarchy_quads` part 1 + part 2: `tests/test_provenance.py` 31 passed; rebuild of
  `ontology/salt_enriched.trig` byte-identical to the reference (1,014 quads, sha256 62e2706e...).
- **Cleanup:** both `# noqa: F401` markers removed; black re-indented the 5-quad list.
- **Gates:** black, ruff, mypy, bandit (exit 0), pip-audit, gitleaks (`detect --no-git`; this gitleaks build has no
  `dir` subcommand) all green; pytest 210 passed, 1 skipped, 1 deselected. Gate 8: the 3 exercise tests were observed
  failing against the stub (2026-09-29) and pass now; the 19 hand mutants of 2026-09-29 cover the same lines.
- **Files modified:** `src/salt_ctx/enrichment.py`
