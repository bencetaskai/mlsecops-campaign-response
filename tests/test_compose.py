"""Rules the compose file must keep, checked without Docker: hardening of our own services and local-only ports."""

from pathlib import Path
from typing import Any

import pytest
import yaml

COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.yaml"
APP_IMAGE = "campaign-response-app:local"


@pytest.fixture(scope="module")
def services() -> dict[str, dict[str, Any]]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


def app_services(services: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {name: service for name, service in services.items() if service.get("image") == APP_IMAGE}


def test_compose_read_only_services_have_tmp(services: dict[str, dict[str, Any]]) -> None:
    """A read-only container without /tmp crashes as soon as matplotlib or tempfile needs a scratch folder."""
    missing = [name for name, service in services.items()
               if service.get("read_only") and "/tmp" not in service.get("tmpfs", [])]

    assert missing == []


def test_compose_app_services_hardened(services: dict[str, dict[str, Any]]) -> None:
    ours = app_services(services)

    assert set(ours) >= {"api", "model-bootstrap", "streamlit"}
    for name, service in ours.items():
        assert service.get("read_only") is True, name
        assert service.get("cap_drop") == ["ALL"], name
        assert "no-new-privileges:true" in service.get("security_opt", []), name


def test_compose_ports_bound_to_localhost(services: dict[str, dict[str, Any]]) -> None:
    ports = [port for service in services.values() for port in service.get("ports", [])]

    assert ports
    assert all(port.startswith("127.0.0.1:") for port in ports), ports


def test_compose_dashboard_after_api(services: dict[str, dict[str, Any]]) -> None:
    """The API creates the prediction log's table; a dashboard started earlier would fail on its first query."""
    assert services["streamlit"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_compose_mlflow_jobs_off(services: dict[str, dict[str, Any]]) -> None:
    """MLflow's background job system took 1.6 of its 2.2 GB and is unused; Airflow needs the room."""
    assert services["mlflow"]["environment"]["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] == "false"


def test_compose_airflow_hardened(services: dict[str, dict[str, Any]]) -> None:
    airflow = services["airflow"]

    assert airflow["read_only"] is True and "/tmp" in airflow["tmpfs"]
    assert airflow["cap_drop"] == ["ALL"] and "no-new-privileges:true" in airflow["security_opt"]
    assert "./airflow/dags:/opt/airflow/dags:ro" in airflow["volumes"]


def test_compose_airflow_secrets_minimal(services: dict[str, dict[str, Any]]) -> None:
    """The database login, the UI admin and the API key for the DAG; nothing of MLflow or the prediction log."""
    assert set(services["airflow"]["secrets"]) == {"airflow_db_password", "airflow_admin_password", "api_key"}


def test_compose_airflow_admin_not_default(services: dict[str, dict[str, Any]]) -> None:
    """With the default admin:admin, standalone looks for the admin's password to print it."""
    users = services["airflow"]["environment"]["AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS"]

    assert users != "admin:admin" and users.endswith(":admin")


def test_compose_external_images_pinned(services: dict[str, dict[str, Any]]) -> None:
    external = {name: service["image"] for name, service in services.items()
                if "build" not in service and service.get("image") != APP_IMAGE}

    assert "airflow" in external
    assert all("@sha256:" in image for image in external.values()), external


def test_compose_services_have_limits(services: dict[str, dict[str, Any]]) -> None:
    """Without a memory limit one service can starve the whole stack; a PID limit stops a runaway process."""
    unlimited = [name for name, service in services.items()
                 if not service.get("mem_limit") or not service.get("pids_limit")]

    assert unlimited == []
