"""Tests for building the dashboard from the settings with the real adapters."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import pytest
from serving_helpers import API_KEY

from campaign_response.api_client import ApiClient
from campaign_response.config import Settings
from campaign_response.monitoring.dashboard_main import build_dashboard
from campaign_response.registry.mlflow_adapter import MlflowRegistry
from campaign_response.serving.main import RAW_FILE, SQLITE_FILE
from campaign_response.storage.prediction_store import SqlPredictionStore

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def restore_tracking_uri() -> Iterator[None]:
    """MlflowTracker sets the process-wide tracking URI; other tests must not inherit it."""
    previous = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(previous)


def settings(tmp_path: Path, **changes: Any) -> Settings:
    values: dict[str, Any] = {
        "data_dir": tmp_path, "mlflow_tracking_uri": "http://localhost:1", "params_path": REPO / "params.yaml",
        **changes,
    }
    return Settings(_env_file=None, **values)


def test_build_dashboard_real_adapters(tmp_path: Path) -> None:
    built = build_dashboard(settings(tmp_path, api_key=API_KEY))

    assert isinstance(built.registry, MlflowRegistry) and isinstance(built.store, SqlPredictionStore)
    assert built.raw_path == tmp_path / RAW_FILE
    assert built.api is not None and isinstance(client := built.api(), ApiClient)
    client.close()


def test_build_dashboard_log_only_read(tmp_path: Path) -> None:
    """The API creates the prediction log; the dashboard must not create an empty one beside it."""
    build_dashboard(settings(tmp_path))

    assert not (tmp_path / SQLITE_FILE).exists()


def test_build_dashboard_without_key_no_api(tmp_path: Path) -> None:
    assert build_dashboard(settings(tmp_path, api_key=None)).api is None
