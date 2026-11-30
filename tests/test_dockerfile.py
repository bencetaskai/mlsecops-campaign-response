"""Rules the app image must keep, checked without Docker."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCKERFILE = REPO / "docker" / "app.Dockerfile"


def image_env() -> dict[str, str]:
    """NAME=value pairs of the ENV instructions, continuation lines included."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    blocks = re.findall(r"^ENV ((?:.*\\\n)*.*)$", text, flags=re.MULTILINE)
    return dict(re.findall(r"([A-Z_]+)=(\S+)", " ".join(blocks)))


def test_image_mlflow_failure_fast() -> None:
    """MLflow's default retries wait 262 s when it is down; health checks and /predict must answer within seconds."""
    env = image_env()

    assert int(env["MLFLOW_HTTP_REQUEST_MAX_RETRIES"]) <= 3
    assert float(env["MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR"]) <= 1
    assert int(env["MLFLOW_HTTP_REQUEST_TIMEOUT"]) <= 60


def test_image_env_parsed_completely() -> None:
    """Guards the parser: a variable before and after the continuation lines must both be found."""
    env = image_env()

    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and env["DO_NOT_TRACK"] == "1"
    assert env["GIT_SHA"] == "${GIT_SHA}"


def test_image_contains_dashboard() -> None:
    """.dockerignore is an allow-list: a folder missing there is silently absent from the image."""
    allowed = (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
    copied = DOCKERFILE.read_text(encoding="utf-8")

    for folder in ("streamlit_app/", ".streamlit/"):
        assert f"!{folder}" in allowed and f"COPY {folder} {folder}" in copied, folder
