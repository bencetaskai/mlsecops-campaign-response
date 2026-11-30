"""Tests for GET /monitoring/drift: the check over HTTP, its limits, the API key and the 503 cases."""

import logging
from pathlib import Path

import pandas as pd
import pytest
from fakes import FakePredictionStore, FakeRegistry, FakeTracker
from fastapi.testclient import TestClient
from monitoring_helpers import add_reference_champion, log_records, shifted_records
from serving_helpers import AUTH, make_dependencies

from campaign_response.data.schema import FEATURE_COLUMNS
from campaign_response.monitoring.service import MONITORING_EXPERIMENT, NO_PREDICTIONS, REPORT_FILE
from campaign_response.serving.app import DRIFT_CHECK_FAILED, create_app
from campaign_response.serving.security import API_KEY_HEADER
from campaign_response.smoke import records_from_raw
from campaign_response.storage.prediction_store import MAX_WINDOW

SECRET_URI = "http://user:secret@mlflow:5000"


@pytest.fixture
def registry() -> FakeRegistry:
    return FakeRegistry(FakeTracker())


@pytest.fixture
def store() -> FakePredictionStore:
    return FakePredictionStore()


@pytest.fixture
def client(registry: FakeRegistry, store: FakePredictionStore) -> TestClient:
    return TestClient(create_app(make_dependencies(registry, store=store)))


def test_drift_shifted_traffic_retrain(
    client: TestClient, registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame,
    customers: pd.DataFrame, tmp_path: Path,
) -> None:
    version = add_reference_champion(registry, customers, tmp_path)
    log_records(store, shifted_records(records_from_raw(raw_customers)))

    response = client.get("/monitoring/drift", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert (body["reference_version"], body["n_reference"], body["n_current"]) == (version, len(customers), 240)
    assert body["dataset_drift"] and body["retrain_recommended"]
    assert {"Income", "MntWines"} <= set(body["drifted_columns"])
    assert tuple(body["column_scores"]) == FEATURE_COLUMNS and "html" not in body
    run = registry.tracker.runs[body["report_run_id"]]
    assert run.experiment == MONITORING_EXPERIMENT and REPORT_FILE in run.artifacts


def test_drift_window_and_version_passed(
    client: TestClient, registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame,
    customers: pd.DataFrame, tmp_path: Path,
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    records = records_from_raw(raw_customers)
    log_records(store, records[:100], model_version=1)
    log_records(store, records[100:], model_version=2)

    small = client.get("/monitoring/drift", params={"window": 50}, headers=AUTH).json()
    first_model = client.get("/monitoring/drift", params={"model_version": 1}, headers=AUTH).json()

    assert small["n_current"] == 50 and small["reason"].startswith("only 50 predictions")
    assert first_model["n_current"] == 100


def test_drift_empty_log_200_no_report(
    client: TestClient, registry: FakeRegistry, customers: pd.DataFrame, tmp_path: Path
) -> None:
    add_reference_champion(registry, customers, tmp_path)

    response = client.get("/monitoring/drift", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert (body["n_current"], body["retrain_recommended"], body["reason"]) == (0, False, NO_PREDICTIONS)
    assert body["report_run_id"] is None


def test_drift_no_champion_503(client: TestClient) -> None:
    response = client.get("/monitoring/drift", headers=AUTH)

    assert response.status_code == 503
    assert response.json() == {"detail": "no champion model yet; call POST /train"}


def test_drift_registry_unreachable_503_uri_hidden(
    client: TestClient, registry: FakeRegistry, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(alias: str) -> None:
        raise ConnectionError(f"cannot reach {SECRET_URI}")

    monkeypatch.setattr(registry, "get_by_alias", refuse)

    with caplog.at_level(logging.ERROR):
        response = client.get("/monitoring/drift", headers=AUTH)

    assert response.status_code == 503
    assert response.json() == {"detail": DRIFT_CHECK_FAILED}
    assert [(record.message, record.error_type) for record in caplog.records] == [  # type: ignore[attr-defined]
        (DRIFT_CHECK_FAILED, "ConnectionError")
    ]
    assert "secret" not in caplog.text


@pytest.mark.parametrize("query", [{"window": 0}, {"window": MAX_WINDOW + 1}, {"model_version": 0}])
def test_drift_invalid_query_422(client: TestClient, query: dict[str, int]) -> None:
    assert client.get("/monitoring/drift", params=query, headers=AUTH).status_code == 422


@pytest.mark.parametrize("headers", [{}, {API_KEY_HEADER: "w" * 40}])
def test_drift_without_valid_key_401(client: TestClient, headers: dict[str, str]) -> None:
    assert client.get("/monitoring/drift", headers=headers).status_code == 401


def test_drift_openapi_documents_key_and_limits(client: TestClient) -> None:
    operation = client.get("/openapi.json").json()["paths"]["/monitoring/drift"]["get"]

    assert operation["security"]
    window = next(parameter for parameter in operation["parameters"] if parameter["name"] == "window")
    assert (window["schema"]["minimum"], window["schema"]["maximum"], window["schema"]["default"]) == (
        1, MAX_WINDOW, 500,
    )
