"""Tests for salt_ctx.obkg: integrity gate, field lookup, definition parsing, Gate A report."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from salt_ctx.config import load_config, read_yaml_mapping
from salt_ctx.obkg import (
    FIELD_KEYS,
    VIEW_SCALARS,
    IntegrityResult,
    ReferenceField,
    Target,
    ddic_label,
    find_field,
    integrity_check,
    parse_definition,
    read_obkg,
    render_gate_a,
)

ROOT = Path(__file__).resolve().parents[1]

DEF = (
    "# VKGRP  ### Definition  A group of sales people.  ### Use  Within a sales office .  "
    "### Additional Information  More text."
)


def _field(name: str, **kw: str) -> dict[str, str]:
    base = {
        "uri": f"http://schema.sap.com/s4/V/Field/{name}",
        "fieldName": name,
        "fieldDescription": name.title(),
        "fieldType": "abap.char",
        "fieldDetails": "",
        "dataElementDescription": "",
        "target_column": "",
    }
    return {**base, **kw}


def _obkg() -> dict[str, Any]:
    return {
        "V": {
            "uri": "http://schema.sap.com/cdsView/V",
            "name": "V",
            "description": "A view",
            "shortDescription": "",
            "details": "",
            "objNodeTypes": [{"name": "SalesDocument", "label": "Sales Document"}],
            "fields": [
                _field("SALESGROUP", dataElementDescription=DEF, target_column="SALESGROUP"),
                _field(
                    "_SALESGROUP", fieldType="", fieldDescription="", target_column="SALESGROUP"
                ),
                _field("_PRICELISTTYPE", fieldType="", target_column="SALESDOCUMENT"),
                _field("SALESDOCUMENT", target_column="SALESDOCUMENT"),
            ],
        }
    }


# --- integrity gate ----------------------------------------------------------------------------


def test_identical_copy_passes_and_counts_every_value() -> None:
    o = _obkg()
    result = integrity_check(o, copy.deepcopy(o))
    assert result == IntegrityResult(len(VIEW_SCALARS) + 4 * len(FIELD_KEYS), ())


def test_added_keys_are_allowed() -> None:
    """Purely additive enrichment: new keys at view and field level do not count as changes."""
    o, e = _obkg(), _obkg()
    e["V"]["applicationComponent"] = "SD-SLS"
    e["V"]["fields"][0]["valueHelp"] = [{"view": "I_SALESGROUP"}]
    assert integrity_check(o, e).mismatches == ()


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (
            lambda e: e["V"]["fields"][0].update(dataElementDescription="x"),
            "dataElementDescription",
        ),
        (lambda e: e["V"].update(description="changed"), "V.description changed"),
        (lambda e: e["V"]["fields"][3].pop("target_column"), "target_column"),
        (lambda e: e["V"]["fields"].pop(), "4 fields, enriched has 3"),
        (lambda e: e.update(W={"fields": []}), "view sets differ"),
    ],
)
def test_any_change_or_loss_is_reported(mutate: Any, expected: str) -> None:
    o, e = _obkg(), _obkg()
    mutate(e)
    mismatches = integrity_check(o, e).mismatches
    assert any(expected in m for m in mismatches), mismatches


# --- lookups -----------------------------------------------------------------------------------


def test_find_field_uses_exact_name_not_target_column() -> None:
    """_PRICELISTTYPE claims target_column SALESDOCUMENT; only the field named so is returned."""
    f = find_field(_obkg(), "V", "SALESDOCUMENT")
    assert f["fieldName"] == "SALESDOCUMENT"
    assert find_field(_obkg(), "V", "SALESGROUP")["dataElementDescription"] == DEF


@pytest.mark.parametrize(("view", "field"), [("V", "NOPE"), ("W", "SALESGROUP")])
def test_find_field_rejects_unknown(view: str, field: str) -> None:
    with pytest.raises(KeyError):
        find_field(_obkg(), view, field)


def test_find_field_rejects_duplicates() -> None:
    o = _obkg()
    o["V"]["fields"].append(_field("SALESGROUP"))
    with pytest.raises(KeyError, match="2 records"):
        find_field(o, "V", "SALESGROUP")


def test_parse_definition_splits_element_and_sections() -> None:
    d = parse_definition(DEF)
    assert d.data_element == "VKGRP"
    assert d.sections == {
        "Definition": "A group of sales people.",
        "Use": "Within a sales office .",
        "Additional Information": "More text.",
    }


@pytest.mark.parametrize("text", ["", "plain text without headings"])
def test_parse_definition_without_headings(text: str) -> None:
    d = parse_definition(text)
    assert d.data_element is None
    assert d.sections == {}


def test_ddic_label() -> None:
    types = {"abap.char": {"ddic": "CHAR", "label": "String"}}
    assert ddic_label("abap.char", types) == "String"
    assert ddic_label("", types) is None
    assert ddic_label("abap.unknown", types) is None


# --- report ------------------------------------------------------------------------------------


def _report(o: dict[str, Any]) -> str:
    types = {"abap.char": {"ddic": "CHAR", "label": "String"}}
    return render_gate_a(
        o, [Target("SALESGROUP", "V", "SALESGROUP")], types, IntegrityResult(9, ()), "src"
    )


def test_report_reproduces_the_description_in_full() -> None:
    long_def = DEF + "  ### Procedure  " + "word " * 500
    o = _obkg()
    o["V"]["fields"][0]["dataElementDescription"] = long_def
    report = _report(o)
    assert long_def in report
    assert "```text\n" + long_def + "\n```" in report


def test_report_lists_context_and_verdict_template() -> None:
    o = _obkg()
    o["V"].update(applicationComponent="SD-SLS", applicationComponentName="Sales",
                  applicationArea="SD", applicationAreaName="Sales and Distribution")  # fmt: skip
    report = _report(o)
    for part in ("`V.SALESGROUP`", 'SAP: "String"', "`VKGRP`", "SalesDocument",
                 "`SD-SLS` (tier sap-primary)", '"Sales" (tier third-party-mirror)',
                 "**VERDICT:** PASS / WEAK / FAIL",
                 "Integrity gate: 9 values compared, 0 mismatches"):  # fmt: skip
        assert part in report, part


def test_each_field_gets_its_own_answer_table() -> None:
    """Answers are recorded under the description they refer to, 1 row per question."""
    report = _report(_obkg())
    sheet = report.split("**Your answers for `SALESGROUP`**", 1)[1].split("\n\n## 2.", 1)[0]
    for q in ("| Q1. Does it name another field? | | |", "| Q2. Does it state a rule",
              "| Q3. Does it restrict the legal values?"):  # fmt: skip
        assert q in sheet, q


def test_summary_table_is_narrow_and_numbered() -> None:
    """No line of the summary is wide enough to wrap in a side-by-side preview (about 90 chars)."""
    report = _report(_obkg())
    table = [ln for ln in report.split("## 2.", 1)[1].split("## 3.", 1)[0].splitlines()
             if ln.startswith("|")]  # fmt: skip
    assert len(table) == 2 + 4
    assert all(len(ln) <= 90 for ln in table)
    assert table[2].startswith("| 1  | SalesGroup ") and table[5].startswith("| 4  | Incoterms")
    assert len({ln.count("|") for ln in table}) == 1  # every row has the same columns


def test_report_lists_the_reference_fields_for_q1() -> None:
    types = {"abap.char": {"ddic": "CHAR", "label": "String"}}
    ref = [ReferenceField("I_SalesDocument", "SALESOFFICE", "Sales Office"),
           ReferenceField("I_SalesDocumentItem", "PLANT", "Plant (Own or External)")]  # fmt: skip
    report = render_gate_a(_obkg(), [Target("SALESGROUP", "V", "SALESGROUP")], types,
                           IntegrityResult(9, ()), "src", ref)  # fmt: skip
    assert "## 0. Reference for Q1" in report
    assert "| 1  | I_SalesDocument | `SALESOFFICE` | Sales Office |" in report
    assert "| 2  | I_SalesDocumentItem | `PLANT` | Plant (Own or External) |" in report
    assert report.index("## 0.") < report.index("## 1.")


def test_report_without_reference_has_no_section_0() -> None:
    assert "## 0." not in _report(_obkg())


def test_report_coverage_line_counts_all_fields() -> None:
    assert "4 field records found; 1 carry a non-empty description" in _report(_obkg())


def test_report_says_no_name_when_area_name_missing() -> None:
    o = _obkg()
    o["V"].update(applicationArea="BC", applicationAreaName=None)
    assert "`BC` (tier sap-primary); no name" in _report(o)


# --- the real, vendored files ------------------------------------------------------------------


@pytest.fixture(scope="module")
def real() -> tuple[Any, Any]:
    cfg = load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")
    ob = cfg.obkg
    paths = [ROOT / ob.original_file, ROOT / ob.enriched_dir / ob.enriched_json]
    if not all(p.exists() for p in paths):
        pytest.skip("SALT-KG files missing; see scripts/download_data.py and PROVENANCE.md")
    return cfg, [read_obkg(p) for p in paths]


@pytest.mark.data
def test_real_enrichment_is_purely_additive(real: tuple[Any, Any]) -> None:
    """Blueprint 2.4.2a: 6,955 values compared, 0 mismatches."""
    cfg, (original, enriched) = real
    result = integrity_check(original, enriched)
    assert result.mismatches == ()
    assert result.compared == cfg.obkg.integrity_expected_values == 6955


@pytest.mark.data
def test_real_every_scored_column_resolves(real: tuple[Any, Any]) -> None:
    cfg, (_, enriched) = real
    aliases = read_yaml_mapping(ROOT / cfg.obkg.aliases_file)["columns"]
    for col in cfg.evaluation.target_fields:
        f = find_field(enriched, aliases[col]["view"], aliases[col]["field"])
        assert f["dataElementDescription"], col
        assert parse_definition(f["dataElementDescription"]).data_element, col
