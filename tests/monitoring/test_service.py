"""Tests for one drift check on the fakes: reference, current window, retraining rule and the MLflow run."""

import logging
from contextlib import AbstractContextManager
from pathlib import Path

import pandas as pd
import pytest
from fakes import FakePredictionStore, FakeRegistry, FakeTracker
from monitoring_helpers import add_reference_champion, log_records, shifted_records

from campaign_response.data.cleaning import CleaningParams
from campaign_response.data.schema import FEATURE_COLUMNS
from campaign_response.monitoring.reference import ReferenceUnavailableError
from campaign_response.monitoring.retraining import MonitoringParams
from campaign_response.monitoring.service import (
    MONITORING_EXPERIMENT,
    NO_PREDICTIONS,
    REPORT_FILE,
    SUMMARY_FILE,
    DriftService,
)
from campaign_response.smoke import records_from_raw

PARAMS = MonitoringParams()


class BrokenTracker(FakeTracker):
    def run(self, experiment: str, run_name: str, parent_run_id: str | None = None) -> AbstractContextManager[str]:
        raise ConnectionError("mlflow at http://secret-host:5000 unreachable")


@pytest.fixture
def registry() -> FakeRegistry:
    return FakeRegistry(FakeTracker())


@pytest.fixture
def store() -> FakePredictionStore:
    return FakePredictionStore()


def service(registry: FakeRegistry, store: FakePredictionStore) -> DriftService:
    return DriftService(registry, registry.tracker, store, CleaningParams(), PARAMS)


def test_check_same_customers_no_drift(
    registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    version = add_reference_champion(registry, customers, tmp_path)
    log_records(store, records_from_raw(raw_customers))

    check = service(registry, store).check(window=500)

    assert (check.reference_version, check.n_reference, check.n_current) == (version, len(customers), 240)
    assert check.drifted_columns == [] and not check.dataset_drift and not check.retrain_recommended
    assert check.reason == "0 of 25 columns drifted (alarm at 3)"
    assert tuple(check.column_scores) == FEATURE_COLUMNS and check.threshold == PARAMS.drift_threshold


def test_check_shifted_traffic_retrain(
    registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    log_records(store, shifted_records(records_from_raw(raw_customers)))

    check = service(registry, store).check(window=500)

    assert {"Income", "MntWines", "Recency", "NumWebVisitsMonth"} <= set(check.drifted_columns)
    assert check.dataset_drift and check.retrain_recommended
    assert check.share_drifted == len(check.drifted_columns) / len(FEATURE_COLUMNS)


def test_check_small_window_no_retrain(
    registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    log_records(store, shifted_records(records_from_raw(raw_customers)))

    check = service(registry, store).check(window=150)

    assert check.n_current == 150
    assert check.dataset_drift and not check.retrain_recommended
    assert check.reason.startswith("only 150 predictions in the window, at least 200 needed")


def test_check_logs_mlflow_run(
    registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    version = add_reference_champion(registry, customers, tmp_path)
    log_records(store, records_from_raw(raw_customers), model_version=version)

    check = service(registry, store).check(window=300, model_version=version)

    assert check.report_run_id is not None
    run = registry.tracker.runs[check.report_run_id]
    assert (run.experiment, run.name) == (MONITORING_EXPERIMENT, f"drift-v{version}")
    assert run.tags == {
        "reference_version": str(version), "window": "300", "model_version_filter": str(version),
        "dataset_drift": "false", "retrain_recommended": "false",
    }
    assert run.metrics["n_current"] == 240 and run.metrics["n_drifted"] == 0
    assert run.metrics["drift_Income"] == check.column_scores["Income"]
    assert registry.tracker.json_artifact(check.report_run_id, SUMMARY_FILE)["reason"] == check.reason
    assert run.artifacts[REPORT_FILE].lstrip().startswith(b"<!DOCTYPE html>")


def test_check_model_version_filter(
    registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    records = records_from_raw(raw_customers)
    log_records(store, records[:100], model_version=1)
    log_records(store, records[100:], model_version=2)

    assert service(registry, store).check(window=500, model_version=1).n_current == 100
    assert service(registry, store).check(window=500).n_current == 240


def test_check_empty_log_no_report(
    registry: FakeRegistry, store: FakePredictionStore, customers: pd.DataFrame, tmp_path: Path
) -> None:
    version = add_reference_champion(registry, customers, tmp_path)

    check = service(registry, store).check(window=500)

    assert (check.reference_version, check.n_current, check.reason) == (version, 0, NO_PREDICTIONS)
    assert not check.retrain_recommended and check.report_run_id is None
    assert [run.experiment for run in registry.tracker.runs.values()] == ["training"]


def test_check_no_champion_ReferenceUnavailableError(registry: FakeRegistry, store: FakePredictionStore) -> None:
    with pytest.raises(ReferenceUnavailableError, match="no champion"):
        service(registry, store).check(window=500)


def test_check_logging_failure_result_kept(
    store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame, tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = FakeRegistry(FakeTracker())
    add_reference_champion(registry, customers, tmp_path)
    log_records(store, records_from_raw(raw_customers))
    drift = DriftService(registry, BrokenTracker(), store, CleaningParams(), PARAMS)

    with caplog.at_level(logging.ERROR):
        check = drift.check(window=500)

    assert check.n_current == 240 and check.report_run_id is None
    [record] = caplog.records
    assert record.error_type == "ConnectionError"  # type: ignore[attr-defined]  # set through extra=
    assert "secret-host" not in caplog.text


def test_check_report_html_kept_out_of_summary(
    registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    log_records(store, records_from_raw(raw_customers))

    check = service(registry, store).check(window=500)

    assert check.html is not None and check.html.lstrip().startswith("<!DOCTYPE html>")
    assert set(check.summary()) == {*check.__dataclass_fields__} - {"report_run_id", "html"}
    assert "html" not in repr(check)


def test_check_empty_log_no_html(
    registry: FakeRegistry, store: FakePredictionStore, customers: pd.DataFrame, tmp_path: Path
) -> None:
    add_reference_champion(registry, customers, tmp_path)

    check = service(registry, store).check(window=10)

    assert check.html is None and check.summary()["reason"] == NO_PREDICTIONS


@pytest.mark.parametrize(("min_drifted_columns", "verdict"), [
    (3, "Dataset Drift is detected"), (25, "Dataset Drift is NOT detected"),
])
def test_check_report_verdict_from_params(
    registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame, customers: pd.DataFrame,
    tmp_path: Path, min_drifted_columns: int, verdict: str,
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    log_records(store, shifted_records(records_from_raw(raw_customers)))
    params = MonitoringParams(min_drifted_columns=min_drifted_columns)

    check = DriftService(registry, registry.tracker, store, CleaningParams(), params).check(window=500)

    assert check.html is not None and verdict in check.html
