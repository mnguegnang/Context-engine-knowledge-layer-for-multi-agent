"""Typed, validated project configuration.

Non-secret parameters come from ``config.yaml`` and ``config/budget.yaml``.
Secrets come from environment variables or a git-ignored ``.env`` file.
Every other module receives an ``AppConfig`` instead of reading files itself.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_BUDGET_PATH = Path("config/budget.yaml")


class _Frozen(BaseModel):
    """Base for config sections: immutable, and unknown keys are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class PathsConfig(_Frozen):
    raw_dir: Path
    duckdb_path: Path
    ontology_dir: Path
    reports_dir: Path
    queries_dir: Path


class DateRange(_Frozen):
    start: dt.date
    end: dt.date

    @model_validator(mode="after")
    def _start_not_after_end(self) -> DateRange:
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")
        return self


class SplitsConfig(_Frozen):
    train: DateRange
    validation: DateRange
    test: DateRange

    @model_validator(mode="after")
    def _ordered_and_disjoint(self) -> SplitsConfig:
        # A temporal split leaks if a later split starts on or before an earlier one ends.
        if not (self.train.end < self.validation.start and self.validation.end < self.test.start):
            raise ValueError("splits must be ordered train < validation < test with no overlap")
        return self


Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
CommitId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]


class SourceConfig(_Frozen):
    """One pinned upstream: an immutable revision plus the expected hash of every file."""

    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    revision: CommitId  # a full commit id; branch names such as "main" move and are rejected
    subdir: str = Field(pattern=r"^[\w.-]+$")
    files: dict[str, Sha256] = Field(min_length=1)

    @model_validator(mode="after")
    def _relative_paths_only(self) -> SourceConfig:
        # File names become local paths; forbid anything that could escape the target directory.
        for name in self.files:
            parts = PurePosixPath(name).parts
            if name.startswith("/") or "\\" in name or ".." in parts or not parts:
                raise ValueError(f"unsafe file path in manifest: {name!r}")
        return self


class SourcesConfig(_Frozen):
    salt: SourceConfig
    saltkg: SourceConfig
    sapcr: SourceConfig  # SAP Cloudification Repository: application components (STAGE 2.4.2)


TableName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
ColumnName = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]*$")]


class TableConfig(_Frozen):
    """One DuckDB table: the released files it is loaded from and the row count they must give."""

    files: tuple[str, ...] = Field(min_length=1)
    expected_rows: int = Field(gt=0)
    test_file: str | None = None  # the file SAP released as the test split, if any

    @model_validator(mode="after")
    def _test_file_is_listed(self) -> TableConfig:
        if self.test_file is not None and self.test_file not in self.files:
            raise ValueError(f"test_file {self.test_file!r} is not one of files")
        return self


class JoinConfig(_Frozen):
    """The item-level flat table: which SQL builds it and which tables it is checked against."""

    query_file: str = Field(pattern=r"^[\w.-]+\.sql$")  # a bare file name inside paths.queries_dir
    table: TableName
    item_table: TableName
    reference_table: TableName


class DatasetConfig(_Frozen):
    sources: SourcesConfig
    download_timeout_s: float = Field(gt=0)
    tables: dict[TableName, TableConfig] = Field(min_length=1)
    date_column: ColumnName
    join: JoinConfig
    splits: SplitsConfig

    @model_validator(mode="after")
    def _join_refers_to_loaded_tables(self) -> DatasetConfig:
        j = self.join
        missing = sorted({j.item_table, j.reference_table} - set(self.tables))
        if missing:
            raise ValueError(f"join refers to tables that are not loaded: {missing}")
        if j.table in self.tables:
            raise ValueError(f"join table {j.table!r} would overwrite a loaded table")
        return self

    @model_validator(mode="after")
    def _tables_use_manifest_files(self) -> DatasetConfig:
        # A table may only read files whose checksum the SALT manifest pins.
        unknown = {
            f for t in self.tables.values() for f in t.files if f not in self.sources.salt.files
        }
        if unknown:
            raise ValueError(f"table files not in the SALT manifest: {sorted(unknown)}")
        return self


class EvaluationConfig(_Frozen):
    target_fields: tuple[str, ...] = Field(min_length=1)
    excluded_fields: tuple[str, ...] = ()
    seed: int

    @model_validator(mode="after")
    def _no_overlap(self) -> EvaluationConfig:
        clash = set(self.target_fields) & set(self.excluded_fields)
        if clash:
            raise ValueError(f"fields both targeted and excluded: {sorted(clash)}")
        return self


class BudgetConfig(_Frozen):
    """Spend and iteration ceilings. Enforced at runtime by the budget guard."""

    max_spend_usd_per_run: float = Field(gt=0)
    max_spend_usd_total: float = Field(gt=0)
    max_iterations_per_row: int = Field(gt=0)
    max_llm_calls_per_row: int = Field(gt=0)
    max_tokens_per_call: int = Field(gt=0)

    @model_validator(mode="after")
    def _run_within_total(self) -> BudgetConfig:
        if self.max_spend_usd_per_run > self.max_spend_usd_total:
            raise ValueError("per-run spend ceiling exceeds the total ceiling")
        return self


RelationName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]
XsdType = Literal["date", "time"]


class ForeignKeyConfig(_Frozen):
    """A foreign key: these columns reference the primary key of another relation, in order."""

    columns: tuple[ColumnName, ...] = Field(min_length=1)
    references: RelationName


class RelationConfig(_Frozen):
    """One relation of the direct mapping: its DuckDB table and its declared keys."""

    table: TableName
    primary_key: tuple[ColumnName, ...] = Field(min_length=1)
    foreign_keys: tuple[ForeignKeyConfig, ...] = ()


class OntologyConfig(_Frozen):
    """Direct mapping settings (STAGE 2.4.1)."""

    base_iri: str = Field(pattern=r"^https?://\S+/$")  # must end with "/" so relative IRIs resolve
    tbox_file: Path
    abox_file: Path
    store_dir: Path
    batch_rows: int = Field(gt=0)
    empty_string_is_missing: bool
    relations: dict[RelationName, RelationConfig] = Field(min_length=1)
    column_datatypes: dict[ColumnName, XsdType] = {}

    @model_validator(mode="after")
    def _foreign_keys_match_primary_keys(self) -> OntologyConfig:
        # A reference triple points at the referenced row's node, which is built from its primary
        # key; so each foreign key must name a known relation and have as many columns as its key.
        for name, rel in self.relations.items():
            for fk in rel.foreign_keys:
                target = self.relations.get(fk.references)
                if target is None:
                    raise ValueError(
                        f"{name}: foreign key references unknown relation {fk.references}"
                    )
                if len(fk.columns) != len(target.primary_key):
                    raise ValueError(
                        f"{name}: foreign key {fk.columns} does not match key of {fk.references}"
                    )
        return self


class ObkgConfig(_Frozen):
    """SALT-KG metadata inputs for STAGE 2.4.2 and the Gate A report."""

    original_file: Path
    enriched_dir: Path
    enriched_files: dict[str, Sha256] = Field(min_length=1)
    enriched_json: str
    integrity_expected_values: int = Field(gt=0)
    aliases_file: Path
    ddic_types_file: Path
    gate_a_report: Path
    business_context_file: str
    rules_file: Path
    enriched_ontology: Path
    provenance_graphs: dict[
        Literal["sap-primary", "third-party-mirror", "convention-based", "derived-from-data"],
        Annotated[str, StringConstraints(pattern=r"^urn:[a-z0-9-]+:[a-z0-9-]+$")],
    ]

    @model_validator(mode="after")
    def _enriched_json_is_pinned(self) -> ObkgConfig:
        if self.enriched_json not in self.enriched_files:
            raise ValueError(f"enriched_json {self.enriched_json!r} has no pinned SHA-256")
        for name in self.enriched_files:
            parts = PurePosixPath(name).parts
            if name.startswith("/") or "\\" in name or ".." in parts or len(parts) != 1:
                raise ValueError(f"enriched file must be a plain file name: {name!r}")
        return self


class OrgColumnsConfig(_Frozen):
    """Flat-table columns that hold the organisational unit codes (adjudication C13b)."""

    sales_group: ColumnName
    sales_office: ColumnName
    sales_organization: ColumnName
    distribution_channel: ColumnName
    division: ColumnName


class OrgUnitsConfig(_Frozen):
    """Organisational units as nodes, edges derived from the training split (STAGE 2.4.3, C13b)."""

    output: Path
    table: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
    split: Literal["train"]  # C11: training split only; any other value is a validation error
    iri_segment: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*/$")]
    columns: OrgColumnsConfig


class AxiomsConfig(_Frozen):
    """Where the STAGE 2.4.3 axiom rules are read from and the axiom file is written to."""

    rules_file: Path
    output: Path


LocalName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]


class AxiomSource(_Frozen):
    """1 document a sourced axiom cites (blueprint 2.4.2b: tier plus source)."""

    document: str = Field(min_length=1)
    page: int | None = Field(default=None, gt=0)
    url: Annotated[str, StringConstraints(pattern=r"^https://\S+$")]


class PropertyRef(_Frozen):
    """A direct-mapping property: a column (datatype) or a foreign key (object), never both."""

    relation: LocalName
    column: ColumnName | None = None
    reference: tuple[ColumnName, ...] | None = None

    @model_validator(mode="after")
    def _exactly_one_kind(self) -> PropertyRef:
        if (self.column is None) == (self.reference is None):
            raise ValueError(f"{self.relation}: give exactly 1 of column or reference")
        return self


class HasItemRule(_Frozen):
    name: LocalName
    label: str
    domain: LocalName
    range: LocalName
    inverse_of: PropertyRef
    source: str


class OrgClassRule(_Frozen):
    label: str
    source: str


class OrgEdgeRule(_Frozen):
    domain: LocalName
    range: LocalName
    source: str


class RestrictionRule(_Frozen):
    on_class_of: LocalName
    property: LocalName
    cardinality: int = Field(ge=0)
    filler: LocalName


class AxiomRules(_Frozen):
    """Contents of ``config/axioms.yaml`` (STAGE 2.4.3, adjudication parts 1 and 2)."""

    tier: Literal["sap-primary"]
    ontology: LocalName
    imports: LocalName
    sources: dict[str, AxiomSource] = Field(min_length=1)
    has_item: HasItemRule
    functional: tuple[PropertyRef, ...]
    org_root: LocalName
    code_property: LocalName
    containment: LocalName
    org_classes: dict[LocalName, OrgClassRule]
    org_edges: dict[LocalName, OrgEdgeRule]
    restriction: RestrictionRule

    @model_validator(mode="after")
    def _references_resolve(self) -> AxiomRules:
        cited = [self.has_item.source]
        cited += [c.source for c in self.org_classes.values()]
        cited += [e.source for e in self.org_edges.values()]
        unknown = sorted(set(cited) - set(self.sources))
        if unknown:
            raise ValueError(f"unknown sources: {unknown}")
        classes = set(self.org_classes)
        ends = {x for e in self.org_edges.values() for x in (e.domain, e.range)}
        r = self.restriction
        ends |= {r.on_class_of, r.filler}
        if not ends <= classes:
            raise ValueError(f"unknown organisational classes: {sorted(ends - classes)}")
        if r.property not in self.org_edges:
            raise ValueError(f"restriction property {r.property!r} is not an org edge")
        return self


class AppConfig(_Frozen):
    paths: PathsConfig
    dataset: DatasetConfig
    ontology: OntologyConfig
    obkg: ObkgConfig
    orgunits: OrgUnitsConfig
    axioms: AxiomsConfig
    evaluation: EvaluationConfig
    budget: BudgetConfig

    @model_validator(mode="after")
    def _relations_use_loaded_tables(self) -> AppConfig:
        missing = sorted(
            r.table for r in self.ontology.relations.values() if r.table not in self.dataset.tables
        )
        if missing:
            raise ValueError(f"ontology relations use tables that are not loaded: {missing}")
        return self


class Secrets(BaseSettings):
    """Credentials read from the environment or ``.env``. All optional until a stage needs them."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None
    hana_host: str | None = None
    hana_port: int = 443
    hana_user: str | None = None
    hana_password: SecretStr | None = None


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Parse a YAML file whose top level must be a mapping.

    Uses ``yaml.safe_load``, which builds only plain values and never arbitrary objects.

    Raises:
        FileNotFoundError: if the file is missing.
        ValueError: if the file is empty or its top level is not a mapping.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level, got {type(data).__name__}")
    return data


def load_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    budget_path: Path = DEFAULT_BUDGET_PATH,
) -> AppConfig:
    """Read both YAML files and return a validated ``AppConfig``.

    Raises:
        FileNotFoundError: if either file is missing.
        pydantic.ValidationError: if any value is missing, mistyped, or breaks a rule.
    """
    config_data = read_yaml_mapping(config_path)
    budget_data = read_yaml_mapping(budget_path)
    return AppConfig.model_validate({**config_data, "budget": budget_data})
