"""Tests for salt_ctx.business_context and its outputs (blueprint 2.4.2, decisions C6 and C8)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from salt_ctx.business_context import (
    CSV_HEADER,
    ReleaseInfo,
    column_context,
    csv_rows,
    enrich,
    load_release_info,
    reference_views,
    strip_value_help,
    value_help_differences,
    view_context,
)
from salt_ctx.config import load_config, read_yaml_mapping
from salt_ctx.obkg import integrity_check, read_obkg

ROOT = Path(__file__).resolve().parents[1]
ROLES = [
    {"role": "master", "suffix": ""},
    {"role": "text", "suffix": "TEXT"},
    {"role": "value_help", "suffix": "STDVH"},
    {"role": "value_help", "suffix": "VH"},
]


def _rec(component: str, software: str = "S4CORE", state: str = "released") -> dict[str, str]:
    return {"applicationComponent": component, "softwareComponent": software, "state": state}


RELEASE: ReleaseInfo = {
    "I_SALESDOCUMENT": _rec("SD-SLS"),
    "I_ADDRESS_2": _rec("BC-SRV-ADR", "SAP_BASIS"),
    "I_SALESGROUP": _rec("SD-CRF-ORG"),
    "I_SALESGROUPTEXT": _rec("SD-CRF-ORG"),
    "I_PLANT": _rec("MM-IM-GF"),
    "I_PLANTSTDVH": _rec("MM-IM-GF"),
    "I_X": _rec("XX-YY"),  # an entity that exists, so only no_reference keeps CREATIONDATE empty
}
RULES: dict[str, Any] = {
    "columns": ["SALESGROUP", "PLANT", "CREATIONDATE", "NOENTITY"],
    "salt_paper_targets": ["SALESGROUP", "PLANT"],
    "column_entity": {"SALESGROUP": "SALESGROUP", "PLANT": "PLANT", "CREATIONDATE": "X"},
    "no_reference": ["CREATIONDATE"],
    "reference_roles": ROLES,
}


def _field(name: str, target: str = "") -> dict[str, str]:
    return {
        "uri": "u",
        "fieldName": name,
        "fieldDescription": "",
        "fieldType": "",
        "fieldDetails": "",
        "dataElementDescription": "",
        "target_column": target,
    }


def _kg() -> dict[str, Any]:
    def view(name: str, nodes: int, fields: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "uri": name,
            "name": name,
            "description": "",
            "shortDescription": "",
            "details": "",
            "objNodeTypes": [{"name": f"N{i}"} for i in range(nodes)],
            "fields": fields,
        }

    return {
        "I_SALESDOCUMENT": view(
            "I_SALESDOCUMENT",
            1,
            [
                _field("SALESGROUP", "SALESGROUP"),  # correct: gets valueHelp
                _field("_SALESGROUP", "SALESGROUP"),  # association: never
                _field("_PRICELISTTYPE", "SALESGROUP"),  # wrong target_column: never
                _field("PLANT", ""),  # empty target_column: never
                _field("NOTINTABLE", "NOTINTABLE"),  # not a SALT column: never
            ],
        ),
        "I_ADDRESS_2": view("I_ADDRESS_2", 3, [_field("SALESGROUP", "SALESGROUP")]),
    }


def _enriched() -> dict[str, Any]:
    views = view_context(_kg(), RELEASE, {}, {"SD-SLS": "Sales", "SD": "Sales and Distribution"})
    # PLANT is in the table and has reference views, but its target_column is empty: it must still
    # get nothing, which only the fieldName == target_column condition guarantees.
    tables = {"I_SALESDOCUMENT": {"SALESGROUP", "PLANT"}}
    return enrich(_kg(), views, column_context(RULES, RELEASE), tables)


# --- views and columns -------------------------------------------------------------------------


def test_view_context_area_is_first_segment_and_missing_names_are_none() -> None:
    v = view_context(["I_SALESDOCUMENT", "I_ADDRESS_2"], RELEASE, {}, {"SD-SLS": "Sales"})
    assert v["I_SALESDOCUMENT"]["applicationArea"] == "SD"
    assert v["I_SALESDOCUMENT"]["applicationComponentName"] == "Sales"
    assert v["I_SALESDOCUMENT"]["applicationAreaName"] is None
    assert v["I_ADDRESS_2"]["softwareComponent"] == "SAP_BASIS"
    assert v["I_ADDRESS_2"]["applicationComponentPublicCloud"] is None


def test_view_missing_from_sap_list_is_an_error() -> None:
    with pytest.raises(KeyError):
        view_context(["I_UNKNOWN"], RELEASE, {}, {})


def test_reference_views_follow_role_order_and_skip_absent() -> None:
    assert [r["view"] for r in reference_views("SALESGROUP", RELEASE, ROLES)] == [
        "I_SALESGROUP",
        "I_SALESGROUPTEXT",
    ]
    assert [(r["role"], r["view"]) for r in reference_views("PLANT", RELEASE, ROLES)] == [
        ("master", "I_PLANT"),
        ("value_help", "I_PLANTSTDVH"),
    ]


def test_column_context_marks_targets_and_skips_identifiers() -> None:
    c = column_context(RULES, RELEASE)
    assert c["SALESGROUP"]["isTarget"] and len(c["SALESGROUP"]["referenceViews"]) == 2
    assert c["CREATIONDATE"]["referenceViews"] == []
    assert c["NOENTITY"] == {"isTarget": False, "referenceEntity": None, "referenceViews": []}


# --- enrichment rules (decision C8) ------------------------------------------------------------


def _with_value_help(kg: dict[str, Any]) -> set[tuple[str, str]]:
    return {(v, f["fieldName"]) for v, n in kg.items() for f in n["fields"] if "valueHelp" in f}


def test_value_help_only_on_matching_fields_of_the_salt_table() -> None:
    """fieldName == target_column AND the column is in that view's SALT table. Associations, wrong
    targets, empty targets and views without a SALT table get nothing."""
    assert _with_value_help(_enriched()) == {("I_SALESDOCUMENT", "SALESGROUP")}


def test_enrich_is_additive_and_leaves_input_untouched() -> None:
    kg = _kg()
    before = copy.deepcopy(kg)
    views = view_context(kg, RELEASE, {}, {})
    out = enrich(kg, views, column_context(RULES, RELEASE), {"I_SALESDOCUMENT": {"SALESGROUP"}})
    assert kg == before
    check = integrity_check(kg, out)
    assert check.mismatches == ()


def test_node_type_area_only_on_single_node_views() -> None:
    e = _enriched()
    assert e["I_SALESDOCUMENT"]["objNodeTypes"][0]["objNodeTypeAppArea"] == "SD-SLS"
    assert all("objNodeTypeAppArea" not in n for n in e["I_ADDRESS_2"]["objNodeTypes"])


def test_csv_has_1_row_per_reference_view_and_1_for_none() -> None:
    rows = csv_rows(column_context(RULES, RELEASE))
    assert rows[0] == CSV_HEADER
    assert [r[0] for r in rows[1:]] == ["SALESGROUP", "SALESGROUP", "PLANT", "PLANT",
                                        "CREATIONDATE", "NOENTITY"]  # fmt: skip


def test_difference_helpers() -> None:
    old, new = _kg(), _kg()
    old["I_SALESDOCUMENT"]["fields"][1]["valueHelp"] = [{"view": "x"}]
    assert value_help_differences(old, new) == {("I_SALESDOCUMENT", "_SALESGROUP")}
    assert strip_value_help(old) == strip_value_help(new)


# --- the real, pinned files --------------------------------------------------------------------


@pytest.fixture(scope="module")
def cfg() -> Any:
    return load_config(ROOT / "config.yaml", ROOT / "config" / "budget.yaml")


@pytest.fixture(scope="module")
def sap_release_info(cfg: Any) -> ReleaseInfo:
    path = ROOT / cfg.paths.raw_dir / cfg.dataset.sources.sapcr.subdir / "src"
    if not (path / "objectReleaseInfo_PCELatest.json").exists():
        pytest.skip("SAP release list missing; run scripts/download_data.py")
    return load_release_info(path / "objectReleaseInfo_PCELatest.json")


@pytest.mark.data
def test_components_match_sap_pinned_source(sap_release_info: ReleaseInfo) -> None:
    """Decision C8, part 4: the components, read straight from SAP's pinned file."""
    expected = {
        "I_SALESDOCUMENT": "SD-SLS",
        "I_SALESDOCUMENTITEM": "SD-SLS",
        "I_CUSTOMER": "LO-MD-BP",
        "I_ADDRORGNAMEPOSTALADDRESS": "BC-SRV-ADR",
        "I_ADDRESS_2": "BC-SRV-ADR",
    }
    for view, comp in expected.items():
        assert sap_release_info[view]["applicationComponent"] == comp


@pytest.mark.data
def test_value_help_views_match_sap_pinned_source(sap_release_info: ReleaseInfo) -> None:
    """The 15 reference views of reports/verification_additional_sap_sources.md (it says 14; its
    list names 15), each released, with its component, from SAP's file."""
    expected = {
        "I_SALESOFFICE": "SD-CRF-ORG", "I_SALESOFFICETEXT": "SD-CRF-ORG",
        "I_SALESGROUP": "SD-CRF-ORG", "I_SALESGROUPTEXT": "SD-CRF-ORG",
        "I_CUSTOMERPAYMENTTERMS": "SD-MD-MM", "I_CUSTOMERPAYMENTTERMSTEXT": "SD-MD-MM",
        "I_SHIPPINGCONDITION": "LE-SHP-GF", "I_SHIPPINGCONDITIONTEXT": "LE-SHP-GF",
        "I_SHIPPINGPOINT": "LE-SHP-GF", "I_SHIPPINGPOINTTEXT": "LE-SHP-GF",
        "I_SHIPPINGPOINTSTDVH": "LE-SHP-GF", "I_PLANT": "MM-IM-GF", "I_PLANTSTDVH": "MM-IM-GF",
        "I_INCOTERMSCLASSIFICATION": "SD-BIL-GF", "I_INCOTERMSCLASSIFICATIONTEXT": "SD-BIL-GF",
    }  # fmt: skip
    for view, comp in expected.items():
        assert sap_release_info[view]["applicationComponent"] == comp, view
        assert sap_release_info[view]["state"] == "released", view


@pytest.fixture(scope="module")
def built(cfg: Any) -> dict[str, Any]:
    path = ROOT / cfg.obkg.enriched_dir / cfg.obkg.enriched_json
    if not path.exists():
        pytest.skip("enriched file missing; run scripts/build_business_context.py")
    return read_obkg(path)


@pytest.mark.data
def test_built_file_has_value_help_on_the_23_correct_records(
    cfg: Any, built: dict[str, Any]
) -> None:
    """Decision C8, part 2: 23 records, each fieldName == target_column, none an association."""
    carriers = [f for n in built.values() for f in n["fields"] if "valueHelp" in f]
    assert len(carriers) == 23
    assert all(f["fieldName"] == f["target_column"] for f in carriers)
    assert not any(f["fieldName"].startswith("_") for f in carriers)
    original = read_obkg(ROOT / cfg.obkg.original_file)
    assert integrity_check(original, built).mismatches == ()


@pytest.mark.data
def test_columns_classify_24_of_31(cfg: Any) -> None:
    """Decision C8, part 1: field kind from the per-column file; 24 of 31 carry reference views."""
    ctx = json.loads((ROOT / cfg.obkg.enriched_dir / "salt_kg_business_context.json").read_text())
    cols = ctx["columns"]
    assert len(cols) == 31
    assert sum(bool(c["referenceViews"]) for c in cols.values()) == 24
    rules = read_yaml_mapping(ROOT / "config" / "business_context.yaml")
    assert {k for k, c in cols.items() if not c["referenceViews"]} == set(rules["no_reference"]) - {
        "ADDRESSID",
        "CUSTOMER",
    }


# --- one-time equivalence with the replaced third-party artifact (decision C8, part 3) ----------

THIRD_PARTY_SHA256 = "30dcfed5b5a4a660a9ccfef3894c8e10180182f303235130abc6cbe25b01a53f"
REMOVED_49 = frozenset(
    tuple(x.split(".", 1))
    for x in (
        "I_ADDRESS_2.ADDRESSREPRESENTATIONCODE",
        "I_ADDRESS_2.COUNTRY",
        "I_ADDRESS_2.REGION",
        "I_ADDRESS_2._COUNTRY",
        "I_ADDRESS_2._REGION",
        "I_ADDRORGNAMEPOSTALADDRESS._ADDRESSREPRESENTATIONCODE",
        "I_ADDRORGNAMEPOSTALADDRESS._COUNTRY",
        "I_ADDRORGNAMEPOSTALADDRESS._REGION",
        "I_CUSTOMER.COUNTRY",
        "I_CUSTOMER.REGION",
        "I_SALESDOCUMENT.SOLDTOPARTY",
        "I_SALESDOCUMENT._BILLINGCOMPANYCODE",
        "I_SALESDOCUMENT._CUSTOMERPAYMENTTERMS",
        "I_SALESDOCUMENT._DISTRIBUTIONCHANNEL",
        "I_SALESDOCUMENT._ORGANIZATIONDIVISION",
        "I_SALESDOCUMENT._PRICELISTTYPE",
        "I_SALESDOCUMENT._SALESDOCUMENTTYPE",
        "I_SALESDOCUMENT._SALESGROUP",
        "I_SALESDOCUMENT._SALESOFFICE",
        "I_SALESDOCUMENT._SALESORGANIZATION",
        "I_SALESDOCUMENT._SHIPPINGCONDITION",
        "I_SALESDOCUMENT._SOLDTOPARTY",
        "I_SALESDOCUMENT._TRANSACTIONCURRENCY",
        "I_SALESDOCUMENTITEM.CUSTOMERPAYMENTTERMS",
        "I_SALESDOCUMENTITEM.DISTRIBUTIONCHANNEL",
        "I_SALESDOCUMENTITEM.ORGANIZATIONDIVISION",
        "I_SALESDOCUMENTITEM.SALESDOCUMENTTYPE",
        "I_SALESDOCUMENTITEM.SALESGROUP",
        "I_SALESDOCUMENTITEM.SALESOFFICE",
        "I_SALESDOCUMENTITEM.SALESORGANIZATION",
        "I_SALESDOCUMENTITEM.SHIPPINGCONDITION",
        "I_SALESDOCUMENTITEM.TRANSACTIONCURRENCY",
        "I_SALESDOCUMENTITEM._BILLTOPARTY",
        "I_SALESDOCUMENTITEM._CUSTOMERPAYMENTTERMS",
        "I_SALESDOCUMENTITEM._DISTRIBUTIONCHANNEL",
        "I_SALESDOCUMENTITEM._ORGANIZATIONDIVISION",
        "I_SALESDOCUMENTITEM._PAYERPARTY",
        "I_SALESDOCUMENTITEM._PLANT",
        "I_SALESDOCUMENTITEM._PRODUCT",
        "I_SALESDOCUMENTITEM._SALESDOCUMENT",
        "I_SALESDOCUMENTITEM._SALESDOCUMENTTYPE",
        "I_SALESDOCUMENTITEM._SALESGROUP",
        "I_SALESDOCUMENTITEM._SALESOFFICE",
        "I_SALESDOCUMENTITEM._SALESORGANIZATION",
        "I_SALESDOCUMENTITEM._SHIPPINGCONDITION",
        "I_SALESDOCUMENTITEM._SHIPPINGPOINT",
        "I_SALESDOCUMENTITEM._SHIPTOPARTY",
        "I_SALESDOCUMENTITEM._SOLDTOPARTY",
        "I_SALESDOCUMENTITEM._TRANSACTIONCURRENCY",
    )
)


@pytest.mark.data
def test_rewrite_reproduces_third_party_artifact_except_49_removals(built: dict[str, Any]) -> None:
    """Run once before the third-party files were deleted (2026-09-29; result in PROVENANCE.md).
    Skips afterwards: the artifact no longer exists."""
    path = ROOT / "data/raw/salt-kg-enriched-thirdparty/salt-kg-enriched.json"
    if not path.exists():
        pytest.skip("third-party artifact deleted after the one-time equivalence check")
    from salt_ctx.acquire import sha256_file

    assert sha256_file(path) == THIRD_PARTY_SHA256
    old = read_obkg(path)
    assert len(REMOVED_49) == 49
    assert value_help_differences(old, built) == REMOVED_49
    for view, name in REMOVED_49:  # every difference is a removal, never an addition
        record = next(f for f in built[view]["fields"] if f["fieldName"] == name)
        assert "valueHelp" not in record
    assert strip_value_help(old) == strip_value_help(built)
