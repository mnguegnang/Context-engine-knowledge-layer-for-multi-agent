# Independent verification: Additional-SAP-sources

**Verified by:** ai-research-scientist (PI), 2026-09-28
**Subject:** `~/Documents/Industrial_projects/Additional-SAP-sources/` (4 files), produced by a
third-party AI assistant to recover the `applicationArea` and value-help metadata that
`Mulang' et al. (2026)` describe but do not ship.
**Method:** every factual claim re-checked against the cited primary source, downloaded fresh.
Nothing below is taken from the submitted report.

## 1. Is the claimed primary source real?

`github.com/SAP/abap-atc-cr-cv-s4hc` — **confirmed**. Official SAP organisation, Apache-2.0,
description "ABAP test cockpit cloud readiness check variants for SAP S/4HANA Cloud",
`pushed_at` 2026-09-28. `src/objectReleaseInfo_PCELatest.json` exists, 12,148,056 bytes,
**45,148 records**, each carrying `tadirObjName`, `objectType`, `softwareComponent`,
`applicationComponent`, `state`.

## 2. Do the component claims verify? 22 of 22 MATCH

Downloaded `objectReleaseInfo_PCELatest.json` and `objectReleaseInfoLatest.json` and compared.

**The 5 SALT-KG views (5/5 exact):**

| View | objectType | Software comp. | `applicationComponent` | State |
|---|---|---|---|---|
| `I_SALESDOCUMENT` | CDS_STOB | S4CORE | `SD-SLS` | released |
| `I_SALESDOCUMENTITEM` | CDS_STOB | S4CORE | `SD-SLS` | released |
| `I_CUSTOMER` | CDS_STOB | S4CORE | `LO-MD-BP` | released |
| `I_ADDRORGNAMEPOSTALADDRESS` | CDS_STOB | SAP_BASIS | `BC-SRV-ADR` | released |
| `I_ADDRESS_2` | CDS_STOB | SAP_BASIS | `BC-SRV-ADR` | released |

**Value-help reference views (14/14 exact):** `I_SalesOffice(Text)` and `I_SalesGroup(Text)` =
`SD-CRF-ORG`; `I_CustomerPaymentTerms(Text)` = `SD-MD-MM`; `I_ShippingCondition(Text)`,
`I_ShippingPoint(Text)`, `I_ShippingPointStdVH` = `LE-SHP-GF`; `I_Plant`, `I_PlantStdVH` =
`MM-IM-GF`; `I_IncotermsClassification(Text)` = `SD-BIL-GF`.

**Public-cloud `-2CL` suffix (3/3 exact):** `SD-SLS-2CL`, `LO-MD-BP-2CL`, and `BC-SRV-ADR`
unchanged for SAP_BASIS objects.

**No over-claiming on value help.** Searched SAP's list for `*StdVH` / `*VH` views on all 7 target
entities. Only `PLANT` and `SHIPPINGPOINT` have them, and those are exactly the 2 the report
claimed. It did not invent StdVH views for the other 5.

**All 8 spot-checked derived reference views exist**: `I_SalesDocumentType` (SD-SLS-GF),
`I_SalesOrganization` / `I_DistributionChannel` / `I_Division` (SD-CRF-ORG), `I_CompanyCode`
(FI-FIO-GL-IS), `I_Product` (LO-MD-MM), `I_Country` / `I_Region` (BC-SRV-ADR).

## 3. Does the paper actually promise this? Yes

From the extracted paper text:
- Section 2: "Further metadata includes **value help data and the business application area**"
- Section 2: "additional information such as the **application area of the business object**"
- Figure 1: `objNodeTypeAppArea: SD-SLS`

The gap between paper and release is real, and `SD-SLS` for `I_SalesDocument` reproduces Figure 1
exactly, which is strong evidence this repository is the paper's own upstream source.

## 4. Was any original data altered? No

Compared `salt-kg-enriched.json` against `salt-kg.json` on every original key
(`uri`, `fieldName`, `fieldDescription`, `fieldType`, `fieldDetails`, `dataElementDescription`,
`target_column`, plus the 5 view-level scalars).

**6,955 values compared, 0 mismatches. The enrichment is purely additive.**

Added: `applicationComponent`, `applicationComponentName`, `applicationArea`,
`applicationAreaName` at view level; `valueHelp` on 72 of 990 fields; `objNodeTypeAppArea` on the
3 single-node views. The 1,954 node types on each address view were correctly left untouched.

## 5. Is the build reproducible?

`build_business_context.py` `git clone`s both repositories and reads components from SAP's file.
The only hardcoded component literal is a single `'SD-SLS'` inside an explanatory metadata note
string, not a data value. Components are not hand-entered.

## 6. What is NOT SAP-primary (2 items, both disclosed by the author)

**6.1 Component human-readable names — third-party.** SAP's file carries **no name field**. I
enumerated every record key: `applicationComponent`, `objectKey`, `objectType`, `softwareComponent`,
`state`, `successorClassification`, `successorConceptName`, `successors`, `tadirObjName`,
`tadirObject`. No component name or description. So "Sales", "Business Partners", "Address
Management/Business Address" necessarily come from `sapdatasheet.org`, a third-party mirror, plus
SAP Help for LO-MD-BP. `applicationAreaName` is correctly `null` for BC.
**Action: label these `provenance: third-party-mirror`. Never present them as SAP-primary.**

**6.2 Column to reference-view mapping — convention, unconfirmed.** Derived from SAP's naming
convention (`I_<Entity>`, `I_<Entity>Text`, `I_<Entity>StdVH`). The CDS source declaring the actual
association or `@Consumption.valueHelpDefinition` was not read. Every target view does exist with a
plausible component, which is strong circumstantial support but not proof.
**Action: label `confidence: convention-based`.**

## 7. Verdict

**Adopt, with the 2 provenance labels applied.** The component and area values are verified against
an official, Apache-2.0, SAP-published source and reproduce the paper's Figure 1 exactly. The
submitted report's own stated limits were accurate and, on the StdVH question, conservative rather
than optimistic. No fabrication was found in 22 checkable claims.
