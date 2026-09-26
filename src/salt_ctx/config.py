"""Typed, validated project configuration.

Non-secret parameters come from ``config.yaml`` and ``config/budget.yaml``.
Secrets come from environment variables or a git-ignored ``.env`` file.
Every other module receives an ``AppConfig`` instead of reading files itself.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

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


class AppConfig(_Frozen):
    paths: PathsConfig
    dataset: DatasetConfig
    evaluation: EvaluationConfig
    budget: BudgetConfig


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
