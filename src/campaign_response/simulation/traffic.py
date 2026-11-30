"""Simulated /predict traffic: random customers from the raw file, as they are, shifted, or only late enrollees.

The requests carry raw values, exactly as a client would send them; the API's cleaning and the drift report then
see them like real traffic. Measured through that path at 200 rows, 20 samples each (02 §6): normal 0/20 alarms,
drifted 20/20, late 20/20.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final, Literal, TextIO, get_args

import httpx2
import pandas as pd

from campaign_response.api_client import ApiClient
from campaign_response.data.schema import DATE_COLUMN, DATE_FORMAT
from campaign_response.serving.schemas import LATEST_ENROLLMENT, CustomerRecord, PredictRequest
from campaign_response.smoke import records_from_raw

Mode = Literal["normal", "drifted", "late"]
MODES: Final[tuple[str, ...]] = get_args(Mode)
# Customers enrolled from this day on are missing from data version v1: natural drift, no change to any value.
LATE_ENROLLEES_FROM: Final = date(2014, 1, 1)


@dataclass(frozen=True)
class DriftScenario:
    """The combined shift of the drift calibration: richer, younger, less wine, longer since the last purchase."""

    income_factor: float = 1.3
    recency_shift: int = 20
    birth_year_shift: int = 8
    wine_factor: float = 0.7
    enrollment_shift_days: int = 180


@dataclass(frozen=True)
class TrafficResult:
    sent: int
    requests: int
    model_version: int | None
    positive_rate: float | None

    def describe(self, requested: int) -> str:
        rate = f"{self.positive_rate:.1%}" if self.positive_rate is not None else "n/a"
        return (f"{self.sent} of {requested} records in {self.requests} requests, model version "
                f"{self.model_version}, predicted responders {rate}")


def apply_drift(raw: pd.DataFrame, scenario: DriftScenario = DriftScenario()) -> pd.DataFrame:
    """A shifted copy of raw rows, still in the raw file's types and date format."""
    result = raw.copy()
    result["Income"] = result["Income"] * scenario.income_factor
    result["Recency"] = result["Recency"] + scenario.recency_shift
    result["Year_Birth"] = result["Year_Birth"] + scenario.birth_year_shift
    result["MntWines"] = (result["MntWines"] * scenario.wine_factor).round().astype("Int64")
    # Timedelta(n, unit="D"), not Timedelta(days=n): the keyword form hits a numpy deprecation under pandas 2.
    shift = pd.Timedelta(scenario.enrollment_shift_days, unit="D")
    enrolled = pd.to_datetime(result[DATE_COLUMN], format=DATE_FORMAT) + shift
    # The API rejects enrollment dates after the cleaning reference date; the real data ends six months before it.
    latest = pd.Timestamp(LATEST_ENROLLMENT)
    capped = enrolled.mask(enrolled > latest, latest).dt.strftime(DATE_FORMAT)
    result[DATE_COLUMN] = capped.astype(raw[DATE_COLUMN].dtype)
    return result


def late_enrollees(raw: pd.DataFrame) -> pd.DataFrame:
    enrolled = pd.to_datetime(raw[DATE_COLUMN], format=DATE_FORMAT)
    return raw[enrolled >= pd.Timestamp(LATE_ENROLLEES_FROM)]


def sample_requests(
    raw: pd.DataFrame, mode: Mode, count: int, seed: int, scenario: DriftScenario = DriftScenario()
) -> list[CustomerRecord]:
    """`count` customers for the mode; drawn with replacement only when the pool is smaller than `count`."""
    pool = late_enrollees(raw) if mode == "late" else raw
    if pool.empty:
        raise ValueError(f"no customers for mode {mode!r}")
    sample = pool.sample(n=count, replace=count > len(pool), random_state=seed)
    return records_from_raw(apply_drift(sample, scenario) if mode == "drifted" else sample)


def send_traffic(client: ApiClient, records: Sequence[CustomerRecord], batch_size: int, out: TextIO) -> TrafficResult:
    """Send the records in /predict requests of `batch_size`, one line per request; stops at the first error."""
    sent = requests = positives = 0
    model_version: int | None = None
    for start in range(0, len(records), batch_size):
        batch = list(records[start:start + batch_size])
        started = time.perf_counter()
        try:
            response = client.predict(PredictRequest(records=batch, source="simulator"))
        except httpx2.HTTPError as error:
            print(f"Request {requests + 1} failed: {type(error).__name__}: {error}", file=out)
            break
        sent, requests = sent + len(batch), requests + 1
        model_version = response.model_version
        batch_positives = sum(prediction.label for prediction in response.predictions)
        positives += batch_positives
        print(f"Request {requests}: {len(batch)} records, {batch_positives} predicted responders, "
              f"{time.perf_counter() - started:.2f} s, request id {response.request_id}", file=out)
    return TrafficResult(sent, requests, model_version, positives / sent if sent else None)
