"""Add SAP application components and value-help references to SALT-KG (blueprint STAGE 2.4.2).

Original project code (MIT), written for decisions C6 and C8 of 2026-09-29. It replaces a
third-party script; see PROVENANCE.md.

Algorithm:

1. Read SAP's released-object list (Cloudification Repository, ``SAP/abap-atc-cr-cv-s4hc``,
   Apache-2.0) and keep the CDS views (``tadirObject == "DDLS"``), keyed by ``objectKey``.
2. **Views.** For each SALT-KG view, read ``applicationComponent``, ``softwareComponent`` and
   ``state`` from the on-premise list, and the public-cloud component from the cloud list. The
   application area is the component's first segment (``SD`` for ``SD-SLS``). Names come from
   the config (SAP release notes, decision C10; null when unknown).
3. **Columns.** For each SALT column, look up its entity's reference views by SAP's naming
   convention (``I_<Entity>``, ``I_<Entity>TEXT``, ``I_<Entity>STDVH``, ``I_<Entity>VH``) in the
   on-premise list. Identifiers and dates get none.
4. **Enriched file.** A copy of SALT-KG plus the view-level components; ``objNodeTypeAppArea`` on
   the views with exactly 1 object node type; and ``valueHelp`` **only** on field records whose
   ``fieldName == target_column`` and whose column exists in that view's SALT table (decision C8:
   23 records). Association records (names starting ``_``) never receive it.

The outputs are derived from an Apache-2.0 source (SAP's release list) and a CC BY-NC-SA 4.0 source
(SALT-KG); they follow the data licences, not this code's.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ReleaseInfo = dict[str, dict[str, Any]]
"""CDS view name -> SAP release record."""

CSV_HEADER = (
    "salt_column",
    "is_target",
    "reference_entity",
    "role",
    "sap_view",
    "view_application_component",
    "state",
)


def load_release_info(path: Path) -> ReleaseInfo:
    """SAP's released-object list, CDS views only, keyed by object name."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {o["objectKey"]: o for o in data["objectReleaseInfo"] if o.get("tadirObject") == "DDLS"}


def view_context(
    views: Iterable[str],
    on_premise: ReleaseInfo,
    public_cloud: ReleaseInfo,
    names: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Application component, area, software component and state of each view (step 2).

    Raises:
        KeyError: if a view is not in SAP's on-premise release list.
    """
    out: dict[str, dict[str, Any]] = {}
    for view in views:
        rec = on_premise[view]
        component = rec["applicationComponent"]
        area = component.split("-")[0]
        out[view] = {
            "applicationComponent": component,
            "applicationComponentName": names.get(component),
            "applicationArea": area,
            "applicationAreaName": names.get(area),
            "softwareComponent": rec["softwareComponent"],
            "releaseState": rec["state"],
            "applicationComponentPublicCloud": public_cloud.get(view, {}).get(
                "applicationComponent"
            ),
        }
    return out


def reference_views(
    entity: str, release: ReleaseInfo, roles: Iterable[Mapping[str, str]]
) -> list[dict[str, str]]:
    """The released views of 1 entity, in role order, found by SAP's naming convention."""
    found = []
    for r in roles:
        name = f"I_{entity}{r['suffix']}"
        if name in release:
            rec = release[name]
            found.append(
                {
                    "role": r["role"],
                    "view": name,
                    "applicationComponent": rec["applicationComponent"],
                    "state": rec["state"],
                }
            )
    return found


def column_context(rules: Mapping[str, Any], release: ReleaseInfo) -> dict[str, dict[str, Any]]:
    """Reference views of every SALT column (step 3), from the rules in the config."""
    entity_of: Mapping[str, str] = rules["column_entity"]
    no_ref = set(rules["no_reference"])
    targets = set(rules["salt_paper_targets"])
    out: dict[str, dict[str, Any]] = {}
    for col in rules["columns"]:
        entity = entity_of.get(col)
        refs = (
            reference_views(entity, release, rules["reference_roles"])
            if entity and col not in no_ref
            else []
        )
        out[col] = {"isTarget": col in targets, "referenceEntity": entity, "referenceViews": refs}
    return out


def enrich(
    kg: Mapping[str, Any],
    views: Mapping[str, dict[str, Any]],
    columns: Mapping[str, dict[str, Any]],
    table_columns: Mapping[str, set[str]],
) -> dict[str, Any]:
    """The enriched SALT-KG (step 4). The input is not modified.

    ``table_columns`` maps an OBKG view name to the columns of its SALT table; a view without a
    SALT table (``I_ADDRESS_2``) is absent and none of its fields gets ``valueHelp``.
    """
    out = copy.deepcopy(dict(kg))
    for view, node in out.items():
        info = views[view]
        for key in (
            "applicationComponent",
            "applicationComponentName",
            "applicationArea",
            "applicationAreaName",
        ):
            node[key] = info[key]
        if len(node["objNodeTypes"]) == 1:
            node["objNodeTypes"][0]["objNodeTypeAppArea"] = info["applicationComponent"]
        present = table_columns.get(view, set())
        for field in node["fields"]:
            name = field["fieldName"]
            refs = columns.get(name, {}).get("referenceViews")
            if name == field["target_column"] and name in present and refs:
                field["valueHelp"] = copy.deepcopy(refs)
    return out


def csv_rows(columns: Mapping[str, dict[str, Any]]) -> list[tuple[str, ...]]:
    """1 row per reference view of each column; 1 row with empty view fields if it has none."""
    rows: list[tuple[str, ...]] = [CSV_HEADER]
    for col, c in columns.items():
        entity = c["referenceEntity"] or ""
        if not c["referenceViews"]:
            rows.append((col, str(c["isTarget"]), entity, "", "", "", ""))
        for r in c["referenceViews"]:
            rows.append(
                (
                    col,
                    str(c["isTarget"]),
                    entity,
                    r["role"],
                    r["view"],
                    r["applicationComponent"],
                    r["state"],
                )
            )
    return rows


def value_help_differences(old: Mapping[str, Any], new: Mapping[str, Any]) -> set[tuple[str, str]]:
    """``(view, fieldName)`` of every field whose ``valueHelp`` differs between 2 enriched files."""
    diffs: set[tuple[str, str]] = set()
    for view in old:
        for a, b in zip(old[view]["fields"], new[view]["fields"], strict=True):
            if a.get("valueHelp") != b.get("valueHelp"):
                diffs.add((view, a["fieldName"]))
    return diffs


def strip_value_help(kg: Mapping[str, Any]) -> dict[str, Any]:
    """A copy with every ``valueHelp`` removed, to compare all other values of 2 enriched files."""
    out = copy.deepcopy(dict(kg))
    for node in out.values():
        for field in node["fields"]:
            field.pop("valueHelp", None)
    return out
