"""Tables for the Streamlit dashboard, built from the ports and the drift check, so the app only lays them out.

Column names are the labels the dashboard shows. Every function returns a frame with its columns also when there
is nothing to show, so the app needs no special case beyond saying so.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import pandas as pd

from campaign_response.data.schema import ID_COLUMN
from campaign_response.monitoring.service import DriftCheck
from campaign_response.serving.schemas import AliasedVersion
from campaign_response.storage.prediction_store import PredictionStore

VERSION_COLUMNS: Final = (
    "alias", "version", "candidate", "threshold", "PR-AUC", "ROC-AUC", "recall", "promoted", "gate reason",
)
RECORD_COLUMNS: Final = ("time", "request", "source", "model version", "customer ID", "probability", "responder")
REQUEST_COLUMNS: Final = ("time", "request", "source", "model version", "records", "responder rate",
                          "mean probability")
DRIFT_COLUMNS: Final = ("column", "score", "drifted")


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
