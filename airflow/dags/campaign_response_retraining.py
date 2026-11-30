"""Drift-triggered retraining: check drift through the API, retrain when it recommends it, log the outcome.

A thin layer: every decision is made by the API (the retraining rule in GET /monitoring/drift, the promotion
gate in POST /train). The DAG talks HTTP only, through the campaign_api connection that docker/airflow/start.sh
builds from the API key secret.
"""

from datetime import datetime, timedelta
from typing import Any

from airflow.providers.http.hooks.http import HttpHook
from airflow.sdk import BaseHook, dag, get_current_context, task

CONNECTION = "campaign_api"
# A training run takes about 2 minutes with the API's defaults, at most about 4 within its limits.
TRAIN_TIMEOUT_SECONDS = 900


def call_api(method: str, endpoint: str, timeout: int, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """One API call with the key from the connection; an error status fails the task (HttpHook raises)."""
    key = BaseHook.get_connection(CONNECTION).password
    hook = HttpHook(method=method, http_conn_id=CONNECTION)
    response = hook.run(endpoint, json=body, headers={"X-API-Key": key}, extra_options={"timeout": timeout})
    return response.json()


@dag(
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["campaign-response", "monitoring"],
)
def campaign_response_retraining() -> None:
    @task
    def check_drift() -> dict[str, Any]:
        return call_api("GET", "/monitoring/drift", timeout=120)

    @task.branch
    def decide(drift: dict[str, Any]) -> str:
        print(f"{drift['reason']}; MLflow report run {drift['report_run_id']}")
        return "retrain" if drift["retrain_recommended"] else "skip_training"

    # No retries: a retry after a timeout could start a second training while the first still runs.
    @task(retries=0, execution_timeout=timedelta(seconds=TRAIN_TIMEOUT_SECONDS + 60))
    def retrain() -> dict[str, Any]:
        return call_api("POST", "/train", timeout=TRAIN_TIMEOUT_SECONDS, body={"trained_by": "airflow"})

    @task
    def skip_training() -> None:
        print("no retraining needed")

    # Runs after whichever branch ran; the training result exists only if retrain ran.
    @task(trigger_rule="none_failed_min_one_success")
    def log_outcome() -> None:
        result = get_current_context()["ti"].xcom_pull(task_ids="retrain")
        if result is None:
            print("champion unchanged: no retraining was needed")
            return
        verdict = "promoted" if result["promoted"] else "kept the champion"
        print(f"trained model version {result['model_version']} ({result['best_candidate']}): gate {verdict}; "
              f"champion {result['champion_before']} -> {result['champion_after']}; {result['gate_reason']}")

    branches = [retrain(), skip_training()]
    decide(check_drift()) >> branches
    branches >> log_outcome()


campaign_response_retraining()
