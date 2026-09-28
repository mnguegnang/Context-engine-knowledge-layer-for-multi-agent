"""Tests for salt_ctx.config: the real config files load, and bad values are rejected."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from salt_ctx.config import (
    BudgetConfig,
    DateRange,
    Secrets,
    SourceConfig,
    load_config,
    read_yaml_mapping,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config.yaml"
BUDGET = ROOT / "config" / "budget.yaml"


def _write(
    tmp_path: Path, config: dict[str, object], budget: dict[str, object]
) -> tuple[Path, Path]:
    c, b = tmp_path / "config.yaml", tmp_path / "budget.yaml"
    c.write_text(yaml.safe_dump(config))
    b.write_text(yaml.safe_dump(budget))
    return c, b


def _raw() -> tuple[dict[str, object], dict[str, object]]:
    return yaml.safe_load(CONFIG.read_text()), yaml.safe_load(BUDGET.read_text())


def test_project_config_loads() -> None:
    cfg = load_config(CONFIG, BUDGET)
    assert cfg.dataset.tables["joined_items"].expected_rows == 2_319_540
    assert cfg.dataset.date_column == "CREATIONDATE"
    assert cfg.dataset.splits.test.start == dt.date(2020, 7, 1)
    assert cfg.budget.max_spend_usd_total == 150.0
    assert "SALESOFFICE" not in cfg.evaluation.target_fields


def test_budget_comes_from_budget_file(tmp_path: Path) -> None:
    config, budget = _raw()
    budget["max_llm_calls_per_row"] = 7
    cfg = load_config(*_write(tmp_path, config, budget))
    assert cfg.budget.max_llm_calls_per_row == 7


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml", BUDGET)


def test_unknown_key_rejected(tmp_path: Path) -> None:
    config, budget = _raw()
    config["pathz"] = {}
    with pytest.raises(ValidationError):
        load_config(*_write(tmp_path, config, budget))


def test_overlapping_splits_rejected(tmp_path: Path) -> None:
    config, budget = _raw()
    config["dataset"]["splits"]["validation"]["start"] = "2020-01-15"  # type: ignore[index]
    with pytest.raises(ValidationError, match="no overlap"):
        load_config(*_write(tmp_path, config, budget))


def test_target_and_excluded_must_not_clash(tmp_path: Path) -> None:
    config, budget = _raw()
    config["evaluation"]["excluded_fields"] = ["SALESGROUP"]  # type: ignore[index]
    with pytest.raises(ValidationError, match="SALESGROUP"):
        load_config(*_write(tmp_path, config, budget))


def test_config_is_immutable() -> None:
    cfg = load_config(CONFIG, BUDGET)
    with pytest.raises(ValidationError):
        cfg.budget.max_spend_usd_total = 1e9  # type: ignore[misc]


@pytest.mark.parametrize("field", list(BudgetConfig.model_fields))
def test_budget_rejects_non_positive(field: str) -> None:
    values = yaml.safe_load(BUDGET.read_text())
    values[field] = 0
    with pytest.raises(ValidationError):
        BudgetConfig(**values)


def test_run_ceiling_above_total_rejected() -> None:
    values = yaml.safe_load(BUDGET.read_text())
    values["max_spend_usd_per_run"] = values["max_spend_usd_total"] + 1
    with pytest.raises(ValidationError, match="total"):
        BudgetConfig(**values)


@given(st.dates(), st.dates())
def test_date_range_accepts_iff_ordered(a: dt.date, b: dt.date) -> None:
    """Property: a DateRange is valid exactly when start <= end."""
    if a <= b:
        assert DateRange(start=a, end=b).start == a
    else:
        with pytest.raises(ValidationError):
            DateRange(start=a, end=b)


def test_validation_test_overlap_rejected(tmp_path: Path) -> None:
    config, budget = _raw()
    config["dataset"]["splits"]["test"]["start"] = "2020-06-15"  # type: ignore[index]
    with pytest.raises(ValidationError, match="no overlap"):
        load_config(*_write(tmp_path, config, budget))


def test_zero_expected_rows_rejected(tmp_path: Path) -> None:
    config, budget = _raw()
    config["dataset"]["tables"]["joined_items"]["expected_rows"] = 0  # type: ignore[index]
    with pytest.raises(ValidationError):
        load_config(*_write(tmp_path, config, budget))


def test_table_file_outside_manifest_rejected(tmp_path: Path) -> None:
    config, budget = _raw()
    config["dataset"]["tables"]["customer"]["files"] = ["unpinned.parquet"]  # type: ignore[index]
    with pytest.raises(ValidationError, match="unpinned.parquet"):
        load_config(*_write(tmp_path, config, budget))


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("tables", {"Bad-Name": {"files": ["I_Customer.parquet"], "expected_rows": 1}}),
        ("tables", {}),
        ("date_column", "creationdate; DROP TABLE x"),
    ],
)
def test_sql_identifiers_validated(tmp_path: Path, key: str, bad: object) -> None:
    """Table and column names end up inside SQL text, so only plain identifiers are accepted."""
    config, budget = _raw()
    config["dataset"][key] = bad  # type: ignore[index]
    with pytest.raises(ValidationError):
        load_config(*_write(tmp_path, config, budget))


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "just a string\n"])
def test_read_yaml_mapping_rejects_non_mapping(tmp_path: Path, text: str) -> None:
    f = tmp_path / "x.yaml"
    f.write_text(text)
    with pytest.raises(ValueError, match="mapping"):
        read_yaml_mapping(f)


def test_read_yaml_mapping_refuses_python_tags(tmp_path: Path) -> None:
    f = tmp_path / "evil.yaml"
    f.write_text("x: !!python/object/apply:os.system ['echo pwned']\n")
    with pytest.raises(yaml.YAMLError):
        read_yaml_mapping(f)


_GOOD_SOURCE = {"repo": "o/r", "revision": "a" * 40, "subdir": "s", "files": {"f": "b" * 64}}


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("revision", "main"),  # a branch moves; only a full commit id pins content
        ("revision", "A" * 40),
        ("repo", "no-slash"),
        ("subdir", "../up"),
        ("files", {"f": "not-a-hash"}),
        ("files", {}),
    ],
)
def test_source_rejects_unpinned_or_malformed(key: str, bad: object) -> None:
    with pytest.raises(ValidationError):
        SourceConfig(**{**_GOOD_SOURCE, key: bad})


@pytest.mark.parametrize("name", ["../escape", "/etc/passwd", "a/../../b", "a\\b"])
def test_source_rejects_path_traversal(name: str) -> None:
    with pytest.raises(ValidationError, match="unsafe"):
        SourceConfig(**{**_GOOD_SOURCE, "files": {name: "b" * 64}})


def test_zero_timeout_rejected(tmp_path: Path) -> None:
    config, budget = _raw()
    config["dataset"]["download_timeout_s"] = 0  # type: ignore[index]
    with pytest.raises(ValidationError):
        load_config(*_write(tmp_path, config, budget))


def test_test_file_must_be_one_of_the_table_files(tmp_path: Path) -> None:
    config, budget = _raw()
    config["dataset"]["tables"]["joined_items"]["test_file"] = "I_Customer.parquet"  # type: ignore[index]
    with pytest.raises(ValidationError, match="test_file"):
        load_config(*_write(tmp_path, config, budget))


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("reference_table", "no_such_table", "not loaded"),
        ("item_table", "no_such_table", "not loaded"),
        ("table", "customer", "overwrite"),
        ("query_file", "../escape.sql", "query_file"),
    ],
)
def test_join_config_validated(tmp_path: Path, key: str, value: str, match: str) -> None:
    config, budget = _raw()
    config["dataset"]["join"][key] = value  # type: ignore[index]
    with pytest.raises(ValidationError, match=match):
        load_config(*_write(tmp_path, config, budget))


def test_secret_token_is_masked_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A token must not appear in logs or error messages: SecretStr prints as asterisks."""
    monkeypatch.setenv("HF_TOKEN", "hf_example_not_a_real_token")
    secrets = Secrets(_env_file=None)
    assert "hf_example_not_a_real_token" not in repr(secrets)
    assert "hf_example_not_a_real_token" not in str(secrets.hf_token)
    assert secrets.hf_token is not None
    assert secrets.hf_token.get_secret_value() == "hf_example_not_a_real_token"
