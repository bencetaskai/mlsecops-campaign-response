"""Tests for the simulate command against the scripted stand-in API."""

from pathlib import Path

import httpx2
import pytest
from api_stub import StubApi, ok, status

from campaign_response import cli
from campaign_response.api_client import ApiClient
from campaign_response.serving.schemas import Prediction, PredictResponse

PARAMS = str(Path(cli.__file__).parents[2] / "params.yaml")


def answer(size: int) -> httpx2.Response:
    return ok(PredictResponse(
        request_id="req-1", model_name="campaign-response-classifier", model_version=2, model_alias="champion",
        threshold=0.3,
        predictions=[Prediction(ID=None, probability=0.5, label=int(index % 5 == 0)) for index in range(size)],
    ))


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StubApi:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CRP_API_KEY", "k" * 40)
    monkeypatch.setattr(cli, "configure_logging", lambda level, log_format: None)
    api = StubApi({"POST /predict": [answer(50)]})
    monkeypatch.setattr(cli, "ApiClient", lambda url, key: ApiClient(url, key, api.transport))
    return api


def test_simulate_drifted_batches_exit_0(
    stub: StubApi, raw_customers_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["--params", PARAMS, "simulate", "--mode", "drifted", "--raw", str(raw_customers_file),
                     "--records", "200", "--batch-size", "50", "--seed", "5"])

    assert code == 0
    assert len(stub.requests) == 4 and {stub.body(index)["source"] for index in range(4)} == {"simulator"}
    out = capsys.readouterr().out
    assert "Traffic    200 drifted customers in requests of 50, seed 5" in out
    assert "Sent       200 of 200 records in 4 requests, model version 2, predicted responders 20.0%" in out


def test_simulate_random_seed_printed(
    stub: StubApi, raw_customers_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli.secrets, "randbelow", lambda upper: 1234)

    cli.main(["--params", PARAMS, "simulate", "--raw", str(raw_customers_file), "--records", "50"])

    assert "seed 1234" in capsys.readouterr().out


def test_simulate_request_failure_exit_1(
    stub: StubApi, raw_customers_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stub.answers["POST /predict"] = [answer(50), status(503)]

    code = cli.main(["--params", PARAMS, "simulate", "--raw", str(raw_customers_file), "--records", "120"])

    assert code == 1
    assert "Sent       50 of 120 records in 1 requests" in capsys.readouterr().out


def test_simulate_nothing_sent_rate_na(
    stub: StubApi, raw_customers_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stub.answers["POST /predict"] = [status(401)]

    code = cli.main(["--params", PARAMS, "simulate", "--raw", str(raw_customers_file), "--records", "10"])

    assert code == 1
    assert "model version None, predicted responders n/a" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [
    ["--records", "0"], ["--records", "10001"], ["--batch-size", "0"], ["--batch-size", "1001"],
    ["--mode", "chaos"],
])
def test_simulate_invalid_arguments_rejected(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser(Path("data")).parse_args(["simulate", *arguments])


def test_simulate_defaults() -> None:
    args = cli.build_parser(Path("data")).parse_args(["simulate"])

    assert (args.mode, args.records, args.batch_size, args.seed) == ("normal", 200, 50, None)
