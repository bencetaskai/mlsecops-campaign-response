"""Everything the Streamlit dashboard shows and does, built from the ports, so the app only lays it out.

Column names are the labels the dashboard shows. Every table keeps its columns also when there is nothing to show,
so the app needs no special case beyond saying so. Failures become DashboardError with a message that is safe to
display: no tracking URI, no database values.
"""

import io
import logging
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from campaign_response.api_client import ApiClient
from campaign_response.data.io import load_raw
from campaign_response.data.schema import ID_COLUMN
from campaign_response.monitoring.reference import ReferenceUnavailableError
from campaign_response.monitoring.service import DriftCheck, DriftService
from campaign_response.registry.ports import ModelRegistry
from campaign_response.serving.overview import aliased_versions
from campaign_response.serving.schemas import AliasedVersion
from campaign_response.simulation.traffic import Mode, sample_requests, send_traffic
from campaign_response.storage.prediction_store import PredictionStore

logger = logging.getLogger(__name__)

VERSION_COLUMNS: Final = (
    "alias", "version", "candidate", "threshold", "PR-AUC", "ROC-AUC", "recall", "promoted", "gate reason",
)
RECORD_COLUMNS: Final = ("time", "request", "source", "model version", "customer ID", "probability", "responder")
REQUEST_COLUMNS: Final = ("time", "request", "source", "model version", "records", "responder rate",
                          "mean probability")
DRIFT_COLUMNS: Final = ("column", "score", "drifted")
SIMULATION_BATCH_SIZE: Final = 50
REGISTRY_UNAVAILABLE: Final = "model registry unavailable"
LOG_UNAVAILABLE: Final = "prediction log unavailable"
DRIFT_UNAVAILABLE: Final = "drift check failed: model registry or prediction log unavailable"
NO_API_KEY: Final = "no API key configured: set CRP_API_KEY or the crp_api_key secret"


class DashboardError(RuntimeError):
    """A part of the dashboard cannot be shown; the message is safe to display."""


@dataclass(frozen=True)
class RecentTraffic:
    records: pd.DataFrame
    requests: pd.DataFrame

    @property
    def empty(self) -> bool:
        return self.records.empty


def versions_table(versions: Sequence[AliasedVersion]) -> pd.DataFrame:
    """One row per aliased version; metrics are empty for a version made outside the training pipeline."""
    rows = [
        (
            version.alias, version.version, version.best_candidate, version.threshold,
            *((metrics.pr_auc, metrics.roc_auc, metrics.recall) if (metrics := version.holdout_metrics) else
              (None, None, None)),
            version.promoted, version.gate_reason,
        )
        for version in versions
    ]
    return pd.DataFrame(rows, columns=list(VERSION_COLUMNS))


def recent_traffic(store: PredictionStore, limit: int) -> RecentTraffic:
    """The last `limit` scored records, newest first, and the same records summed up per request, oldest first.

    The oldest request can lie partly before the window; its row then counts only the records inside it.
    """
    logged = store.latest(limit)
    records = logged[["created_at", "request_id", "source", "model_version", ID_COLUMN, "probability", "label"]]
    records = records.iloc[::-1].reset_index(drop=True)
    records.columns = list(RECORD_COLUMNS)
    requests = (
        logged.groupby("request_id", sort=False)
        .agg(
            time=("created_at", "min"), source=("source", "first"), model_version=("model_version", "first"),
            records=("label", "size"), responder_rate=("label", "mean"), mean_probability=("probability", "mean"),
        )
        .reset_index()
        .sort_values("time", kind="stable")
        .reset_index(drop=True)
    )
    requests = requests[["time", "request_id", "source", "model_version", "records", "responder_rate",
                         "mean_probability"]]
    requests.columns = list(REQUEST_COLUMNS)
    return RecentTraffic(records=records, requests=requests)


def drift_table(check: DriftCheck) -> pd.DataFrame:
    """The score per feature, highest first, and whether it reaches the threshold."""
    rows = sorted(check.column_scores.items(), key=lambda item: item[1], reverse=True)
    return pd.DataFrame(
        [(column, score, column in check.drifted_columns) for column, score in rows], columns=list(DRIFT_COLUMNS),
    )


@dataclass(frozen=True)
class Dashboard:
    registry: ModelRegistry
    store: PredictionStore
    drift: DriftService
    raw_path: Path
    # None without an API key: the dashboard still shows everything, only the simulation is refused.
    api: Callable[[], ApiClient] | None

    def versions(self) -> pd.DataFrame:
        try:
            return versions_table(aliased_versions(self.registry))
        # Broad on purpose, as in the API: MLflow raises many types when it is down; only the type is logged.
        except Exception as error:
            raise _failed(REGISTRY_UNAVAILABLE, error) from error

    def traffic(self, limit: int) -> RecentTraffic:
        try:
            return recent_traffic(self.store, limit)
        # Broad on purpose: SQLAlchemy messages can contain the bound values, so only the type is logged.
        except Exception as error:
            raise _failed(LOG_UNAVAILABLE, error) from error

    def check_drift(self, window: int) -> DriftCheck:
        try:
            return self.drift.check(window)
        except ReferenceUnavailableError as error:
            raise DashboardError(str(error)) from error
        # Broad on purpose, as for GET /monitoring/drift.
        except Exception as error:
            raise _failed(DRIFT_UNAVAILABLE, error) from error

    def simulate(self, mode: Mode, count: int) -> str:
        """Send simulated traffic through the API, with a fresh seed each time; returns the report to display."""
        if self.api is None:
            raise DashboardError(NO_API_KEY)
        seed = secrets.randbelow(2**31)
        records = sample_requests(load_raw(self.raw_path), mode, count, seed)
        out = io.StringIO()
        client = self.api()
        try:
            result = send_traffic(client, records, SIMULATION_BATCH_SIZE, out)
        finally:
            client.close()
        return f"{count} {mode} customers, seed {seed}\n{out.getvalue()}Sent {result.describe(count)}"


def _failed(message: str, error: Exception) -> DashboardError:
    logger.error(message, extra={"error_type": type(error).__name__})
    return DashboardError(message)
