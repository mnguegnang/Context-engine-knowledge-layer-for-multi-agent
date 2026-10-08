"""Read the SALT-KG field metadata (OBKG) and produce the Gate A report (blueprint STAGE 2.4.2).

The OBKG is SAP's metadata for the 5 CDS views behind SALT: per field, a short label, an ABAP type
and a long business definition (Mulang' et al. 2026). The released file is extended by an enriched
copy that adds SAP application components and value-help references. This module:

* checks that the enriched copy is purely additive (blueprint 2.4.2a, "integrity gate");
* looks up the field record for a column, by view and exact field name;
* splits a definition into its sections (``# VKGRP ### Definition ... ### Use ...``);
* renders ``reports/gate_a_field_descriptions.md`` for the user's Gate A reading.

It extracts and formats only. It does not judge a description, and it calls no model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Obkg = dict[str, Any]
"""The parsed JSON: view name -> view record (with a ``fields`` list)."""

FIELD_KEYS = (
    "uri",
    "fieldName",
    "fieldDescription",
    "fieldType",
    "fieldDetails",
    "dataElementDescription",
    "target_column",
)
VIEW_SCALARS = ("uri", "name", "description", "shortDescription", "details")

_HEADING_MARK = re.compile(r"#{1,6} ")


def read_obkg(path: Path) -> Obkg:
    """Parse a SALT-KG JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object of views")
    return data


# --- integrity gate ----------------------------------------------------------------------------


@dataclass(frozen=True)
class IntegrityResult:
    """Outcome of comparing the enriched OBKG with the original, value by value."""

    compared: int
    mismatches: tuple[str, ...]


def integrity_check(original: Obkg, enriched: Obkg) -> IntegrityResult:
    """Compare every original value with the enriched copy.

    Every view scalar in ``VIEW_SCALARS`` and every field key in ``FIELD_KEYS`` must be present and
    equal in the enriched file, field by field in the same order. Keys the enrichment adds are
    ignored: an additive enrichment passes, any change or loss fails.
    """
    compared = 0
    problems: list[str] = []
    if set(original) != set(enriched):
        problems.append(f"view sets differ: {sorted(set(original) ^ set(enriched))}")
    for view in sorted(set(original) & set(enriched)):
        o, e = original[view], enriched[view]
        for key in VIEW_SCALARS:
            compared += 1
            if o.get(key) != e.get(key):
                problems.append(f"{view}.{key} changed")
        of, ef = o.get("fields", []), e.get("fields", [])
        if len(of) != len(ef):
            problems.append(f"{view}: {len(of)} fields, enriched has {len(ef)}")
        for i, (a, b) in enumerate(zip(of, ef, strict=False)):
            for key in FIELD_KEYS:
                compared += 1
                if a.get(key) != b.get(key):
                    problems.append(f"{view}.fields[{i}] ({a.get('fieldName')}).{key} changed")
    return IntegrityResult(compared, tuple(problems))


# --- lookups -----------------------------------------------------------------------------------


def find_field(obkg: Obkg, view: str, field: str) -> dict[str, Any]:
    """The 1 record of ``view`` whose ``fieldName`` equals ``field`` exactly.

    Exact name, not ``target_column``: several association entries (names starting with ``_``)
    carry a ``target_column`` of a real column, some of them wrongly.

    Raises:
        KeyError: if the view is unknown, or no record or more than 1 record has that name.
    """
    if view not in obkg:
        raise KeyError(f"unknown view {view!r}")
    hits = [f for f in obkg[view]["fields"] if f.get("fieldName") == field]
    if len(hits) != 1:
        raise KeyError(f"{view}: {len(hits)} records named {field!r}, expected 1")
    record: dict[str, Any] = hits[0]
    return record


@dataclass(frozen=True)
class Definition:
    """A ``dataElementDescription`` split into its parts."""

    data_element: str | None
    sections: dict[str, str]


def parse_definition(text: str) -> Definition:
    """Split ``"# VKGRP  ### Definition  A group ...  ### Use  By using ..."`` into its parts.

    In SALT-KG a heading is 1 to 6 ``#`` followed by a title, and 2 spaces separate the title from
    its body. The first heading is the ABAP data element name; each later heading opens a section
    that runs to the next heading. Text without a heading gives no data element and no sections.
    """
    chunks = [c.strip() for c in _HEADING_MARK.split(text)]
    if len(chunks) < 2:
        return Definition(None, {})
    parts = []
    for chunk in chunks[1:]:
        title, _, body = chunk.partition("  ")
        parts.append((title.strip(), body.strip()))
    element = parts[0][0] or None
    sections = {title: body for title, body in parts[1:] if title}
    return Definition(element, sections)


def ddic_label(field_type: str, types: dict[str, dict[str, str]]) -> str | None:
    """SAP's description of an ``abap.<type>``, or ``None`` for an empty or unknown type."""
    entry = types.get(field_type)
    return entry["label"] if entry else None


# --- Gate A report -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """A scored column and the OBKG record that describes it."""

    column: str
    view: str
    field: str


def _view_context(view_record: dict[str, Any]) -> list[str]:
    nodes = view_record.get("objNodeTypes") or []
    names = ", ".join(n.get("name", "") for n in nodes[:3]) + (" ..." if len(nodes) > 3 else "")
    comp = view_record.get("applicationComponent")
    area = view_record.get("applicationArea")
    lines = [f"- **Object node type:** {names or '(none)'} ({len(nodes)} in this view)"]
    if comp:
        lines.append(
            f"- **Application component:** `{comp}` (tier sap-primary); name "
            f"\"{view_record.get('applicationComponentName')}\" (tier third-party-mirror)"
        )
    if area:
        area_name = view_record.get("applicationAreaName")
        name_part = f'name "{area_name}" (tier third-party-mirror)' if area_name else "no name"
        lines.append(f"- **Application area:** `{area}` (tier sap-primary); {name_part}")
    return lines


GATE_A_FIELDS = (
    "SalesGroup",
    "CustomerPaymentTerms",
    "ShippingCondition",
    "IncotermsClassification",
)
GATE_A_QUESTIONS = (
    ("Q1", "Does it name another field?",
     "The text refers to another column or business object, as SalesGroup refers to sales office"),
    ("Q2", "Does it state a rule or constraint?",
     "The text says something must, cannot, or always holds"),
    ("Q3", "Does it restrict the legal values?",
     "The text lists permitted values, or names where they come from"),
)  # fmt: skip
"""The 3 questions and their "what counts as yes", verbatim from blueprint STAGE 2.6, Gate A."""


def _answer_sheet(column: str) -> list[str]:
    """A per-field answer table: 1 row per question, so every answer sits under its own field."""
    rows = [
        f"**Your answers for `{column}`** (fill in while this description is in front of you):",
        "",
        "| Question | yes / no | Words in the description that justify the answer |",
        "|---|---|---|",
    ]
    rows += [f"| {q}. {text} | | |" for q, text, _ in GATE_A_QUESTIONS]
    return [*rows, ""]


def _verdict_table() -> list[str]:
    """The Gate A summary table, narrow enough not to wrap: numbered rows, short headings."""
    head = "| #  | Field                   | Q1 other field? | Q2 rule? | Q3 values? | Any yes? |"
    rule = "|----|-------------------------|-----------------|----------|------------|----------|"
    rows = [f"| {i:<2} | {name:<23} |                 |          |            |          |"
            for i, name in enumerate(GATE_A_FIELDS, start=1)]  # fmt: skip
    return [head, rule, *rows]


@dataclass(frozen=True)
class ReferenceField:
    """A column of the SALT data and SAP's label for it, for the Q1 reference list."""

    table: str
    column: str
    label: str


def render_gate_a(
    obkg: Obkg,
    targets: Iterable[Target],
    types: dict[str, dict[str, str]],
    integrity: IntegrityResult,
    source_note: str,
    reference: Iterable[ReferenceField] = (),
) -> str:
    """The Gate A report as Markdown: the scored fields in full, then every field, then coverage.

    Descriptions are reproduced verbatim inside fenced blocks, never shortened.
    """
    out = [
        "# Gate A: field descriptions of the scored fields",
        "",
        f"Source: {source_note}",
        f"Integrity gate: {integrity.compared:,} values compared, "
        f"{len(integrity.mismatches)} mismatches.",
        "",
        "Generated by `scripts/gate_a_dump_descriptions.py`. It extracts and formats; it does not "
        "judge. The questions and the verdict are the user's (blueprint STAGE 2.6, Gate A).",
        "",
    ]
    ref = list(reference)
    if ref:
        out += [
            "## 0. Reference for Q1: the fields in the SALT data",
            "",
            "Q1 asks whether a description names another field. These are the 31 columns of the 4 "
            "SALT tables, with SAP's label. Descriptions use business words, so match on the label "
            '("sales office"), not on the technical name (`SALESOFFICE`). A description may also '
            "name a business object that is not a column (a route, a loading group); that counts "
            "too. The full list of 990 SAP fields is in section 3.",
            "",
            "| #  | Table | Column | SAP label |",
            "|----|-------|--------|-----------|",
            *(f"| {i:<2} | {r.table} | `{r.column}` | {r.label} |" for i, r in enumerate(ref, 1)),
            "",
        ]
    out += [
        "## 1. The scored fields",
        "",
    ]
    for t in targets:
        f = find_field(obkg, t.view, t.field)
        label = ddic_label(f.get("fieldType", ""), types)
        definition = f.get("dataElementDescription", "")
        element = parse_definition(definition).data_element
        out += [
            f"### {t.column}",
            "",
            f"- **SALT column:** `{t.column}`",
            f"- **OBKG record:** `{t.view}.{t.field}` ({f.get('uri')})",
            f"- **Label (rdfs:label):** {f.get('fieldDescription') or '(none)'}",
            f"- **Field type:** `{f.get('fieldType') or '(none)'}`"
            + (f', SAP: "{label}"' if label else ""),
            f"- **Data element:** `{element}`" if element else "- **Data element:** (none)",
            f"- **Owning CDS view:** `{t.view}`",
            *_view_context(obkg[t.view]),
            f"- **Description length:** {len(definition):,} characters",
            "",
            "Full description, verbatim:",
            "",
            "```text",
            definition or "(empty)",
            "```",
            "",
            *_answer_sheet(t.column),
        ]
    legend = [f"- **{q}** {text} Yes when: {rule}." for q, text, rule in GATE_A_QUESTIONS]
    out += [
        "## 2. Your verdict (copy into Project_Notes.md)",
        "",
        "Transfer your answers from the per-field tables above. The 2 incoterms columns share "
        "1 description, so IncotermsClassification is 1 row. The questions, from blueprint "
        "STAGE 2.6:",
        "",
        *legend,
        "- **Any yes?** yes if at least 1 of Q1 to Q3 is yes.",
        "",
        'Copy from here to *Notes* into `Project_Notes.md`, under the heading "Gate results":',
        "",
        "### Gate results — Gate A (descriptions)",
        "",
        "Run by: <name> · Date: <date>",
        "",
        *_verdict_table(),
        "",
        "**Fields with at least one yes:** __ / 4",
        "",
        "**VERDICT:** PASS / WEAK / FAIL",
        "",
        "**Notes:**",
        "",
        "## 3. Appendix: every field record",
        "",
    ]
    total = described = 0
    for view in sorted(obkg):
        fields = obkg[view].get("fields", [])
        out += [f"### {view} ({len(fields)} fields)", ""]
        for f in fields:
            total += 1
            text = f.get("dataElementDescription", "")
            described += bool(text)
            out.append(
                f"- `{f.get('fieldName')}`: {f.get('fieldDescription') or '(no label)'} "
                f"[{f.get('fieldType') or 'no type'}]"
            )
            if text:
                out += ["", "  ```text", *("  " + line for line in text.splitlines()), "  ```"]
        out.append("")
    out += [
        "## 4. Parse coverage",
        "",
        f"{total:,} field records found; {described:,} carry a non-empty description; "
        "0 failed to parse.",
        "",
    ]
    return "\n".join(out)
