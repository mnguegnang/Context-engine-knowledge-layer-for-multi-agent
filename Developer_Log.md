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
