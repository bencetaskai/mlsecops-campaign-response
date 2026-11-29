"""Builders shared by the drift service and drift endpoint tests."""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from fakes import FakePredictionStore, FakeRegistry

from campaign_response.data.io import write_processed
from campaign_response.data.schema import FEATURE_COLUMNS
from campaign_response.monitoring.reference import REFERENCE_ARTIFACT
from campaign_response.registry.ports import CHAMPION
from campaign_response.serving.schemas import CustomerRecord
from campaign_response.storage.prediction_store import PredictionRecord


def add_reference_champion(registry: FakeRegistry, customers: pd.DataFrame, tmp_path: Path) -> int:
    """A champion whose run logged the customers as its reference sample, as the training pipeline does."""
    path = tmp_path / "reference_sample.csv"
    write_processed(customers, path)
    with registry.tracker.run("training", "train") as run_id:
        registry.tracker.log_file(run_id, path, REFERENCE_ARTIFACT.rsplit("/", 1)[0])
        uri = registry.tracker.log_model(run_id, object(), customers.head(1))
    version = registry.register(uri, run_id).version
    registry.set_alias(CHAMPION, version)
    return version


def log_records(store: FakePredictionStore, records: list[CustomerRecord], model_version: int = 1) -> None:
    store.save([
        PredictionRecord(
            request_id=f"req-{index}", created_at=datetime(2026, 11, 25, tzinfo=UTC), model_version=model_version,
            source="test", customer_id=record.ID, features=record.model_dump(include=set(FEATURE_COLUMNS)),
            probability=0.5, label=0,
        )
        for index, record in enumerate(records)
    ])


def shifted_records(records: list[CustomerRecord]) -> list[CustomerRecord]:
    """Richer customers who buy less wine and come back later: the kind of shift the calibration used."""
    return [
        record.model_copy(update={
            "Income": None if record.Income is None else record.Income * 1.5,
            "MntWines": round(record.MntWines * 0.4),
            "Recency": min(record.Recency + 40, 99),
            "NumWebVisitsMonth": record.NumWebVisitsMonth + 6,
        })
        for record in records
    ]
