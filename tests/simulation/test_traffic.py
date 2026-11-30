"""Tests for the simulated traffic: the three modes on raw rows, and sending them in batches to the stand-in API."""

import io

import httpx2
import pandas as pd
import pytest
from api_stub import StubApi, ok, status
from pydantic import SecretStr

from campaign_response.api_client import ApiClient
from campaign_response.serving.schemas import LATEST_ENROLLMENT, Prediction, PredictResponse
from campaign_response.simulation.traffic import (
    LATE_ENROLLEES_FROM,
    DriftScenario,
    apply_drift,
    late_enrollees,
    sample_requests,
    send_traffic,
)
from campaign_response.smoke import records_from_raw


def answer(labels: list[int]) -> httpx2.Response:
    return ok(PredictResponse(
        request_id="req-1", model_name="campaign-response-classifier", model_version=3, model_alias="champion",
        threshold=0.3, predictions=[Prediction(ID=None, probability=0.5, label=label) for label in labels],
    ))


def client_for(stub: StubApi) -> ApiClient:
    return ApiClient("http://api", SecretStr("k" * 40), stub.transport)


def test_drift_shifts_each_column(raw_frame: pd.DataFrame) -> None:
    before = raw_frame.copy()

    shifted = apply_drift(raw_frame)

    assert shifted["Income"].tolist()[0] == pytest.approx(58138.0 * 1.3) and pd.isna(shifted["Income"].iloc[1])
    assert shifted["Recency"].tolist() == [20, 20, 20]
    assert shifted["Year_Birth"].tolist() == [1965, 1962, 1973]
    assert shifted["MntWines"].tolist() == [444, 8, 298]
    assert shifted["Dt_Customer"].tolist() == ["03-03-2013", "04-09-2014", "17-02-2014"]
    assert shifted.dtypes.equals(raw_frame.dtypes)
    pd.testing.assert_frame_equal(raw_frame, before)


def test_drift_enrollment_capped_at_reference_date(raw_frame: pd.DataFrame) -> None:
    shifted = apply_drift(raw_frame, DriftScenario(enrollment_shift_days=1000))

    assert set(shifted["Dt_Customer"]) == {"31-12-2014"} == {LATEST_ENROLLMENT.strftime("%d-%m-%Y")}


def test_late_enrollees_from_2014(raw_customers: pd.DataFrame) -> None:
    late = late_enrollees(raw_customers)
    enrolled = pd.to_datetime(raw_customers["Dt_Customer"], format="%d-%m-%Y")

    assert 0 < len(late) < len(raw_customers)
    assert len(late) == (enrolled >= pd.Timestamp(LATE_ENROLLEES_FROM)).sum()


def test_sample_normal_unchanged_and_seeded(raw_customers: pd.DataFrame) -> None:
    records = sample_requests(raw_customers, "normal", 50, seed=1)

    assert len(records) == 50 and records == sample_requests(raw_customers, "normal", 50, seed=1)
    originals = {record.ID: record for record in records_from_raw(raw_customers)}
    assert all(record == originals[record.ID] for record in records)


def test_sample_drifted_shifted_customers(raw_customers: pd.DataFrame) -> None:
    normal = sample_requests(raw_customers, "normal", 30, seed=2)
    drifted = sample_requests(raw_customers, "drifted", 30, seed=2)

    assert [record.ID for record in drifted] == [record.ID for record in normal]
    assert all(after.Year_Birth == before.Year_Birth + 8 for before, after in zip(normal, drifted, strict=True))


def test_sample_late_only_late_enrollees(raw_customers: pd.DataFrame) -> None:
    records = sample_requests(raw_customers, "late", 40, seed=3)

    assert all(record.Dt_Customer >= LATE_ENROLLEES_FROM for record in records)


def test_sample_larger_than_pool_with_replacement(raw_customers: pd.DataFrame) -> None:
    records = sample_requests(raw_customers, "late", 1000, seed=4)

    assert len(records) == 1000 and len({record.ID for record in records}) < 1000


def test_sample_no_late_enrollees_ValueError(raw_customers: pd.DataFrame) -> None:
    early = raw_customers[pd.to_datetime(raw_customers["Dt_Customer"], format="%d-%m-%Y") < "2014-01-01"]

    with pytest.raises(ValueError, match="no customers for mode 'late'"):
        sample_requests(early, "late", 10, seed=1)


def test_send_batches_and_summary(raw_customers: pd.DataFrame) -> None:
    stub, out = StubApi({"POST /predict": [answer([1] * 10 + [0] * 40), answer([1] * 5 + [0] * 45),
                                           answer([0] * 20)]}), io.StringIO()
    records = sample_requests(raw_customers, "normal", 120, seed=1)

    result = send_traffic(client_for(stub), records, batch_size=50, out=out)

    assert (result.sent, result.requests, result.model_version) == (120, 3, 3)
    assert result.positive_rate == pytest.approx(15 / 120)
    assert [len(stub.body(index)["records"]) for index in range(3)] == [50, 50, 20]
    assert {stub.body(index)["source"] for index in range(3)} == {"simulator"}
    assert out.getvalue().splitlines()[0].startswith("Request 1: 50 records, 10 predicted responders")


def test_send_stops_at_first_error(raw_customers: pd.DataFrame) -> None:
    stub, out = StubApi({"POST /predict": [answer([0] * 10), status(503)]}), io.StringIO()

    result = send_traffic(client_for(stub), sample_requests(raw_customers, "normal", 30, seed=1), 10, out)

    assert (result.sent, result.requests) == (10, 1) and len(stub.requests) == 2
    assert "Request 2 failed: HTTPStatusError" in out.getvalue()


def test_send_nothing_sent_no_rate(raw_customers: pd.DataFrame) -> None:
    stub = StubApi({"POST /predict": [status(503)]})

    result = send_traffic(client_for(stub), sample_requests(raw_customers, "normal", 5, seed=1), 5, io.StringIO())

    assert (result.sent, result.model_version, result.positive_rate) == (0, None, None)
