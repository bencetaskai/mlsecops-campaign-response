"""Tests for the dashboard tables: versions, recent traffic per record and per request, drift scores."""

import logging
import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import pandas as pd
import pytest
from api_stub import METRICS, StubApi, ok
from fakes import FakePredictionStore, FakeRegistry, FakeTracker
from monitoring_helpers import add_reference_champion, log_records
from pydantic import SecretStr

from campaign_response.api_client import ApiClient
from campaign_response.data.cleaning import CleaningParams
from campaign_response.data.schema import FEATURE_COLUMNS
from campaign_response.monitoring.dashboard import (
    DRIFT_COLUMNS,
    DRIFT_UNAVAILABLE,
    LOG_UNAVAILABLE,
    NO_API_KEY,
    RECORD_COLUMNS,
    REGISTRY_UNAVAILABLE,
    REQUEST_COLUMNS,
    VERSION_COLUMNS,
    Dashboard,
    DashboardError,
    drift_table,
    recent_traffic,
    versions_table,
)
from campaign_response.monitoring.retraining import MonitoringParams
from campaign_response.monitoring.service import DriftCheck, DriftService
from campaign_response.serving.schemas import AliasedVersion, Prediction, PredictResponse
from campaign_response.smoke import records_from_raw
from campaign_response.storage.prediction_store import PredictionRecord

START = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)


def log_request(
    store: FakePredictionStore, raw: pd.DataFrame, request: int, labels: list[int], source: str = "simulator"
) -> None:
    """One /predict request of len(labels) customers, a minute after the previous one."""
    customers = records_from_raw(raw.head(len(labels)))
    store.save([
        PredictionRecord(
            request_id=f"req-{request}", created_at=START + timedelta(minutes=request), model_version=2,
            source=source, customer_id=customer.ID, features=customer.model_dump(include=set(FEATURE_COLUMNS)),
            probability=0.2 + 0.6 * label, label=label,
        )
        for customer, label in zip(customers, labels, strict=True)
    ])


def check(scores: dict[str, float], drifted: list[str]) -> DriftCheck:
    return DriftCheck(
        reference_version=2, n_reference=1550, n_current=200, threshold=0.2, column_scores=scores,
        drifted_columns=drifted, share_drifted=len(drifted) / 25, dataset_drift=len(drifted) >= 3,
        retrain_recommended=len(drifted) >= 3, reason="test", report_run_id="run-9",
    )


def test_versions_table_rows_and_missing_metrics() -> None:
    champion = AliasedVersion(alias="champion", version=2, run_id="run-2", best_candidate="random_forest",
                              threshold=0.31, holdout_metrics=METRICS, promoted=True, gate_reason="better")
    manual = AliasedVersion(alias="challenger", version=3, run_id="run-3", best_candidate=None, threshold=None,
                            holdout_metrics=None, promoted=None, gate_reason=None)

    table = versions_table([champion, manual])

    assert tuple(table.columns) == VERSION_COLUMNS
    assert table.iloc[0].tolist() == ["champion", 2, "random_forest", 0.31, 0.69, 0.9, 0.66, True, "better"]
    assert table.iloc[1][["PR-AUC", "ROC-AUC", "recall"]].isna().all()


def test_versions_table_empty_keeps_columns() -> None:
    table = versions_table([])

    assert table.empty and tuple(table.columns) == VERSION_COLUMNS


def test_traffic_records_newest_first(raw_customers: pd.DataFrame) -> None:
    store = FakePredictionStore()
    log_request(store, raw_customers, 1, [0, 1])
    log_request(store, raw_customers, 2, [1, 1, 0], source="swagger")

    traffic = recent_traffic(store, 100)

    assert tuple(traffic.records.columns) == RECORD_COLUMNS and not traffic.empty
    assert traffic.records["request"].tolist() == ["req-2"] * 3 + ["req-1"] * 2
    assert traffic.records.iloc[0]["time"] == START + timedelta(minutes=2)


def test_traffic_requests_summed_oldest_first(raw_customers: pd.DataFrame) -> None:
    store = FakePredictionStore()
    log_request(store, raw_customers, 1, [0, 1, 0, 0])
    log_request(store, raw_customers, 2, [1, 1], source="swagger")

    requests = recent_traffic(store, 100).requests

    assert tuple(requests.columns) == REQUEST_COLUMNS
    assert requests[["request", "source", "model version", "records"]].values.tolist() == [
        ["req-1", "simulator", 2, 4], ["req-2", "swagger", 2, 2],
    ]
    assert requests["responder rate"].tolist() == [0.25, 1.0]
    assert requests["mean probability"].tolist() == pytest.approx([0.35, 0.8])


def test_traffic_window_cuts_oldest_request(raw_customers: pd.DataFrame) -> None:
    store = FakePredictionStore()
    log_request(store, raw_customers, 1, [1, 1, 1, 0])
    log_request(store, raw_customers, 2, [0, 0])

    requests = recent_traffic(store, 3).requests

    assert requests[["request", "records"]].values.tolist() == [["req-1", 1], ["req-2", 2]]


def test_traffic_empty_log_keeps_columns() -> None:
    traffic = recent_traffic(FakePredictionStore(), 100)

    assert traffic.empty
    assert tuple(traffic.records.columns) == RECORD_COLUMNS and tuple(traffic.requests.columns) == REQUEST_COLUMNS
    assert traffic.requests.empty


def test_drift_table_highest_first() -> None:
    table = drift_table(check({"Income": 0.4, "Recency": 0.05, "MntWines": 0.25}, ["Income", "MntWines"]))

    assert tuple(table.columns) == DRIFT_COLUMNS
    assert table.values.tolist() == [["Income", 0.4, True], ["MntWines", 0.25, True], ["Recency", 0.05, False]]


def test_drift_table_no_scores_empty() -> None:
    table = drift_table(check({}, []))

    assert table.empty and tuple(table.columns) == DRIFT_COLUMNS


SECRET_URI = "http://user:secret@mlflow:5000"


def dashboard(
    registry: FakeRegistry, store: FakePredictionStore, raw_path: Path = Path("missing.csv"),
    api: Callable[[], ApiClient] | None = None,
) -> Dashboard:
    drift = DriftService(registry, registry.tracker, store, CleaningParams(), MonitoringParams())
    return Dashboard(registry=registry, store=store, drift=drift, raw_path=raw_path, api=api)


def refuse(*args: object) -> None:
    raise ConnectionError(f"cannot reach {SECRET_URI}")


@pytest.fixture
def registry() -> FakeRegistry:
    return FakeRegistry(FakeTracker())


def test_dashboard_versions_from_registry(registry: FakeRegistry, customers: pd.DataFrame, tmp_path: Path) -> None:
    version = add_reference_champion(registry, customers, tmp_path)

    table = dashboard(registry, FakePredictionStore()).versions()

    assert table[["alias", "version"]].values.tolist() == [["champion", version]]


def test_dashboard_registry_down_safe_error(
    registry: FakeRegistry, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(registry, "get_by_alias", refuse)

    with caplog.at_level(logging.ERROR), pytest.raises(DashboardError, match=f"^{REGISTRY_UNAVAILABLE}$"):
        dashboard(registry, FakePredictionStore()).versions()

    assert [record.error_type for record in caplog.records] == ["ConnectionError"]  # type: ignore[attr-defined]
    assert "secret" not in caplog.text


def test_dashboard_traffic_and_log_down(
    registry: FakeRegistry, raw_customers: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FakePredictionStore()
    log_request(store, raw_customers, 1, [1, 0])

    assert len(dashboard(registry, store).traffic(10).records) == 2

    monkeypatch.setattr(store, "latest", refuse)
    with pytest.raises(DashboardError, match=f"^{LOG_UNAVAILABLE}$"):
        dashboard(registry, store).traffic(10)


def test_dashboard_drift_check_with_report(
    registry: FakeRegistry, raw_customers: pd.DataFrame, customers: pd.DataFrame, tmp_path: Path
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    store = FakePredictionStore()
    log_records(store, records_from_raw(raw_customers))

    result = dashboard(registry, store).check_drift(500)

    assert result.n_current == 240 and result.html is not None


def test_dashboard_drift_no_champion_reason_shown(registry: FakeRegistry) -> None:
    with pytest.raises(DashboardError, match="^no champion model yet"):
        dashboard(registry, FakePredictionStore()).check_drift(500)


def test_dashboard_drift_registry_down_safe_error(registry: FakeRegistry, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "get_by_alias", refuse)

    with pytest.raises(DashboardError, match=f"^{DRIFT_UNAVAILABLE}$"):
        dashboard(registry, FakePredictionStore()).check_drift(500)


def test_dashboard_simulate_report(
    registry: FakeRegistry, raw_customers_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(secrets, "randbelow", lambda upper: 77)
    stub = StubApi({"POST /predict": [ok(PredictResponse(
        request_id="req-1", model_name="campaign-response-classifier", model_version=2, model_alias="champion",
        threshold=0.3, predictions=[Prediction(ID=None, probability=0.5, label=0)] * 50,
    ))]})
    api = partial(ApiClient, "http://api", SecretStr("k" * 40), stub.transport)

    report = dashboard(registry, FakePredictionStore(), raw_customers_file, api).simulate("drifted", 100)

    assert report.startswith("100 drifted customers, seed 77\nRequest 1: 50 records")
    assert report.endswith("Sent 100 of 100 records in 2 requests, model version 2, predicted responders 0.0%")
    assert {stub.body(index)["source"] for index in range(2)} == {"simulator"}


def test_dashboard_simulate_without_key_refused(registry: FakeRegistry) -> None:
    with pytest.raises(DashboardError, match=f"^{NO_API_KEY}$"):
        dashboard(registry, FakePredictionStore()).simulate("normal", 10)
