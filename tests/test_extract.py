"""Pruebas unitarias offline para la capa de extraccion Open-Meteo."""

import json
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from clima_ml.extract import (
    ApiRequestError,
    InvalidResponseError,
    fetch_city_archive,
    fetch_city_recent,
    main,
    resolve_archive_date_range,
    run_extract,
)


def test_run_extract_success_creates_raw_bundle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_response,
    daily_payload_factory,
) -> None:
    payload = daily_payload_factory(n_days=10)
    mock_get = Mock(
        return_value=make_response(status_code=200, json_data=[payload, payload])
    )
    monkeypatch.setattr("clima_ml.extract.requests.get", mock_get)

    out_path = run_extract(
        cities=["santiago", "temuco"],
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 10),
        raw_dir=tmp_path / "raw",
    )

    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(saved["cities"].keys()) == {"santiago", "temuco"}
    assert saved["metadata"]["start_date"] == "2025-01-01"
    assert mock_get.call_count == 1


def test_fetch_city_recent_success(
    monkeypatch: pytest.MonkeyPatch,
    make_response,
    daily_payload_factory,
) -> None:
    payload = daily_payload_factory(n_days=15)
    mock_get = Mock(return_value=make_response(status_code=200, json_data=payload))
    monkeypatch.setattr("clima_ml.extract.requests.get", mock_get)

    res = fetch_city_recent("santiago", past_days=14, forecast_days=1)
    assert len(res["daily"]["time"]) == 15
    assert mock_get.call_args.kwargs["params"]["past_days"] == 14


def test_extract_errors_timeout_http_and_malformed(
    monkeypatch: pytest.MonkeyPatch,
    make_response,
) -> None:
    monkeypatch.setattr(
        "clima_ml.extract.requests.get",
        Mock(side_effect=requests.Timeout("Timeout")),
    )
    with pytest.raises(ApiRequestError, match="Timeout"):
        fetch_city_archive("santiago", date(2025, 1, 1), date(2025, 1, 10))

    monkeypatch.setattr(
        "clima_ml.extract.requests.get",
        Mock(return_value=make_response(status_code=503, text="Unavailable")),
    )
    with pytest.raises(ApiRequestError, match="503"):
        fetch_city_archive("santiago", date(2025, 1, 1), date(2025, 1, 10))

    monkeypatch.setattr(
        "clima_ml.extract.requests.get",
        Mock(return_value=make_response(status_code=200, json_exc=ValueError("bad"))),
    )
    with pytest.raises(InvalidResponseError, match="JSON"):
        fetch_city_archive("santiago", date(2025, 1, 1), date(2025, 1, 10))

    monkeypatch.setattr(
        "clima_ml.extract.requests.get",
        Mock(return_value=make_response(status_code=200, json_data={"daily": {}})),
    )
    with pytest.raises(InvalidResponseError):
        fetch_city_archive("santiago", date(2025, 1, 1), date(2025, 1, 10))


def test_extract_parameter_validation_and_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_response,
    daily_payload_factory,
) -> None:
    with pytest.raises(ValueError, match="anterior"):
        resolve_archive_date_range(date(2025, 5, 10), date(2025, 5, 1))

    with pytest.raises(ValueError, match="desconocida"):
        fetch_city_archive("ciudad_falsa", date(2025, 1, 1), date(2025, 1, 10))

    payload = daily_payload_factory(n_days=10)
    monkeypatch.setattr(
        "clima_ml.extract.requests.get",
        Mock(return_value=make_response(status_code=200, json_data=payload)),
    )
    assert (
        main(
            [
                "--cities",
                "santiago",
                "--start-date",
                "2025-01-01",
                "--end-date",
                "2025-01-10",
                "--raw-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--cities",
                "santiago",
                "--start-date",
                "2025-05-10",
                "--end-date",
                "2025-05-01",
                "--raw-dir",
                str(tmp_path),
            ]
        )
        == 1
    )
