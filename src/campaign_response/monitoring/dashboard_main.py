"""Builds the dashboard from the settings with the real adapters; the Streamlit app calls only this and Dashboard."""

from functools import partial

from campaign_response.api_client import ApiClient
from campaign_response.config import Settings
from campaign_response.monitoring.dashboard import Dashboard
from campaign_response.monitoring.service import DriftService
from campaign_response.params import load_params
from campaign_response.registry.mlflow_adapter import MlflowRegistry, MlflowTracker
from campaign_response.serving.main import RAW_FILE, prediction_db_engine
from campaign_response.storage.prediction_store import SqlPredictionStore


def build_dashboard(settings: Settings) -> Dashboard:
    """The same registry, prediction log and drift settings as the API; the log is only read, never created."""
    tracker = MlflowTracker(settings.mlflow_tracking_uri)
    registry = MlflowRegistry(settings.mlflow_tracking_uri, settings.model_name)
    params = load_params(settings.params_path)
    store = SqlPredictionStore(prediction_db_engine(settings))
    return Dashboard(
        registry=registry,
        store=store,
        drift=DriftService(registry, tracker, store, params.cleaning, params.monitoring),
        raw_path=settings.data_dir / RAW_FILE,
        api=partial(ApiClient, settings.api_url, settings.api_key) if settings.api_key is not None else None,
    )
