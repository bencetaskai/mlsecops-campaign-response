"""Runs the Streamlit app script headless with Streamlit's AppTest, on the in-memory fakes."""

from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from api_stub import StubApi, ok
from fakes import FakePredictionStore, FakeRegistry, FakeTracker
from monitoring_helpers import add_reference_champion, log_records
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from campaign_response import logging_setup
from campaign_response.api_client import ApiClient
from campaign_response.data.cleaning import CleaningParams
from campaign_response.monitoring import dashboard_main
from campaign_response.monitoring.dashboard import (
    DRIFT_UNAVAILABLE,
    LOG_UNAVAILABLE,
    NO_API_KEY,
    REGISTRY_UNAVAILABLE,
    Dashboard,
)
from campaign_response.monitoring.retraining import MonitoringParams
from campaign_response.monitoring.service import NO_PREDICTIONS, DriftService
from campaign_response.serving.schemas import Prediction, PredictResponse
from campaign_response.smoke import records_from_raw

APP = Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py"


@pytest.fixture
def registry() -> FakeRegistry:
    return FakeRegistry(FakeTracker())


@pytest.fixture
def store() -> FakePredictionStore:
    return FakePredictionStore()


@pytest.fixture
def api() -> list[Callable[[], ApiClient]]:
    """Empty: the dashboard runs without an API key; a test appends a client factory to give it one."""
    return []


@pytest.fixture
def app(
    registry: FakeRegistry, store: FakePredictionStore, api: list[Callable[[], ApiClient]], raw_customers_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[AppTest]:
    drift = DriftService(registry, registry.tracker, store, CleaningParams(), MonitoringParams())

    def build(settings: object) -> Dashboard:
        return Dashboard(registry=registry, store=store, drift=drift, raw_path=raw_customers_file,
                         api=api[0] if api else None)

    monkeypatch.setattr(dashboard_main, "build_dashboard", build)
    monkeypatch.setattr(logging_setup, "configure_logging", lambda level, log_format: None)
    # The app caches its Dashboard for the server process; each test needs its own.
    st.cache_resource.clear()
    yield AppTest.from_file(str(APP), default_timeout=60)
    st.cache_resource.clear()


def click(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()


def test_app_empty_stack_explains(app: AppTest) -> None:
    app.run()

    assert not app.exception
    assert app.dataframe[0].value.empty
    assert [info.value for info in app.info] == ["No predictions logged yet: simulate some traffic above."]


def test_app_drift_check_shows_result(
    app: AppTest, registry: FakeRegistry, store: FakePredictionStore, raw_customers: pd.DataFrame,
    customers: pd.DataFrame, tmp_path: Path,
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    log_records(store, records_from_raw(raw_customers))
    app.run()

    click(app, "Run drift check")

    assert not app.exception
    assert [metric.value for metric in app.metric] == ["version 1", "0 of 25", "not needed"]
    assert "0 of 25 columns drifted (alarm at 3)" in [element.value for element in app.markdown]
    assert app.caption[0].value.startswith("Report logged as MLflow run run-")
    assert len(app.dataframe[-1].value) == 25


def test_app_registry_down_error_shown(
    app: AppTest, registry: FakeRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(alias: str) -> None:
        raise ConnectionError("cannot reach http://user:secret@mlflow:5000")

    monkeypatch.setattr(registry, "get_by_alias", refuse)

    app.run()

    assert [error.value for error in app.error] == [REGISTRY_UNAVAILABLE]


def test_app_simulate_without_key_error_shown(app: AppTest) -> None:
    app.run()

    click(app, "normal 200")

    assert NO_API_KEY in [error.value for error in app.error]


def test_app_simulate_shows_report(app: AppTest, api: list[Callable[[], ApiClient]]) -> None:
    stub = StubApi({"POST /predict": [ok(PredictResponse(
        request_id="req-1", model_name="campaign-response-classifier", model_version=1, model_alias="champion",
        threshold=0.3, predictions=[Prediction(ID=None, probability=0.5, label=0)] * 50,
    ))]})
    api.append(partial(ApiClient, "http://api", SecretStr("k" * 40), stub.transport))
    app.run()

    click(app, "drifted 200")

    assert not app.exception and len(stub.requests) == 4
    assert app.code[0].value.endswith(
        "Sent 200 of 200 records in 4 requests, model version 1, predicted responders 0.0%"
    )


def test_app_log_down_error_shown(app: AppTest, store: FakePredictionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(limit: int, model_version: int | None = None) -> None:
        raise ConnectionError("database down")

    monkeypatch.setattr(store, "latest", refuse)

    app.run()

    assert [error.value for error in app.error] == [LOG_UNAVAILABLE]


def test_app_drift_no_champion_error_shown(app: AppTest) -> None:
    app.run()

    click(app, "Run drift check")

    assert [error.value for error in app.error] == ["no champion model yet; call POST /train"]
    assert not app.metric


def test_app_drift_empty_log_no_report(
    app: AppTest, registry: FakeRegistry, customers: pd.DataFrame, tmp_path: Path
) -> None:
    add_reference_champion(registry, customers, tmp_path)
    app.run()

    click(app, "Run drift check")

    assert NO_PREDICTIONS in [element.value for element in app.markdown]
    assert not app.caption and app.dataframe[-1].value.empty
    assert DRIFT_UNAVAILABLE not in [error.value for error in app.error]
