"""Fixtures compartidas y aislamiento offline para pruebas de clima_ml."""

from datetime import date, timedelta
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import requests


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Impide llamadas HTTP reales durante pytest."""

    def _disabled_request(*args: object, **kwargs: object) -> object:
        raise RuntimeError("Red deshabilitada en tests")

    monkeypatch.setattr(requests.sessions.Session, "request", _disabled_request)


@pytest.fixture
def make_response():
    """Factory de respuestas HTTP simuladas para requests.get."""

    def _factory(
        status_code: int = 200,
        json_data: Any = None,
        json_exc: Exception | None = None,
        text: str = "",
    ) -> Mock:
        response = Mock()
        response.status_code = status_code
        response.text = text
        if json_exc is not None:
            response.json.side_effect = json_exc
        else:
            response.json.return_value = json_data
        return response

    return _factory


def build_daily_payload(
    start: date = date(2025, 1, 1),
    n_days: int = 20,
    base_temp_max: float = 22.0,
) -> dict[str, Any]:
    """Construye un payload sintetico compatible con Open-Meteo daily."""
    dates = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
    temp_max = [round(base_temp_max + (i % 5) * 0.8, 2) for i in range(n_days)]
    temp_min = [round(t - 10.0, 2) for t in temp_max]
    precip = [25.0 if i % 9 == 0 else 0.5 for i in range(n_days)]
    wind = [round(15.0 + (i % 4) * 3.0, 2) for i in range(n_days)]
    return {
        "latitude": -33.45,
        "longitude": -70.67,
        "timezone": "America/Santiago",
        "daily": {
            "time": dates,
            "temperature_2m_max": temp_max,
            "temperature_2m_min": temp_min,
            "precipitation_sum": precip,
            "wind_speed_10m_max": wind,
        },
    }


@pytest.fixture
def daily_payload_factory():
    """Fixture factory para crear payloads diarios sinteticos de Open-Meteo."""
    return build_daily_payload


@pytest.fixture
def synthetic_daily_df() -> pd.DataFrame:
    """Dataset sintetico multi-ciudad de 80 dias con eventos extremos variados."""
    rng = np.random.default_rng(42)
    start = date(2025, 1, 1)
    n_days = 80
    city_profiles = {
        "antofagasta": (23.0, 15.0, 0.2),
        "santiago": (28.0, 10.0, 2.0),
        "temuco": (18.0, 5.0, 8.0),
        "punta_arenas": (9.0, 1.5, 5.0),
    }

    rows: list[dict[str, Any]] = []
    for city, (base_max, base_min, base_rain) in city_profiles.items():
        for i in range(n_days):
            day = start + timedelta(days=i)
            wave = 4.5 * np.sin(2.0 * np.pi * i / 30.0)
            t_max = float(base_max + wave + rng.normal(0, 1.5))
            t_min = float(min(t_max - 4.0, base_min + wave * 0.7 + rng.normal(0, 1.2)))
            precip = float(max(0.0, base_rain + rng.exponential(2.0)))

            # Inyecta eventos extremos reproducibles tanto en train como en test
            if city == "santiago" and i % 11 == 0:
                t_max = 35.2
            if city == "punta_arenas" and i % 10 == 0:
                t_min = -2.5
            if city == "temuco" and i % 9 == 0:
                precip = 28.0

            wind_speed = float(12.0 + rng.uniform(0, 20))
            pressure = float(1013.0 - precip * 0.4 + rng.normal(0, 3.5))
            humidity = float(
                np.clip(62.0 + precip * 1.1 + rng.normal(0, 8.0), 15.0, 99.0)
            )
            t_mean = (t_max + t_min) / 2.0
            dew_point = t_mean - (100.0 - humidity) / 5.0
            cloud = float(
                np.clip(35.0 + precip * 2.0 + rng.normal(0, 15.0), 0.0, 100.0)
            )
            solar = float(max(2.0, 24.0 - cloud * 0.16 + rng.normal(0, 1.5)))

            rows.append(
                {
                    "city": city,
                    "date": day.isoformat(),
                    "temp_max": round(t_max, 2),
                    "temp_min": round(t_min, 2),
                    "temp_mean": round(t_mean, 2),
                    "apparent_temp_max": round(t_max - 0.5, 2),
                    "precipitation_sum": round(precip, 2),
                    "precipitation_hours": round(min(24.0, precip * 0.4), 1),
                    "wind_speed_max": round(wind_speed, 2),
                    "wind_gusts_max": round(wind_speed * 1.6, 2),
                    "wind_direction_deg": round(float(rng.uniform(0, 360)), 1),
                    "solar_radiation_mj": round(solar, 2),
                    "et0_mm": round(max(0.5, solar * 0.22), 2),
                    "humidity_mean": round(humidity, 1),
                    "dew_point_mean": round(dew_point, 2),
                    "surface_pressure_hpa": round(pressure, 2),
                    "cloud_cover_pct": round(cloud, 1),
                }
            )

    return pd.DataFrame(rows)
