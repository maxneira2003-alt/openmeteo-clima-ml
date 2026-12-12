"""Pruebas unitarias offline de ingenieria de variables y ausencia de data leakage."""

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from clima_ml.config import CLF_TARGET_COL, FEATURE_COLUMNS, REG_TARGET_COL
from clima_ml.features import build_feature_frame, is_extreme_event, run_features


def test_features_lags_rolling_and_no_cross_city_leakage() -> None:
    start = date(2025, 1, 1)
    rows = []
    for city, offset in [("santiago", 20.0), ("temuco", 10.0)]:
        for i in range(12):
            rows.append(
                {
                    "city": city,
                    "date": (start + timedelta(days=i)).isoformat(),
                    "temp_max": offset + i,
                    "temp_min": offset + i - 8.0,
                    "precipitation_sum": float(i),
                    "wind_speed_max": 15.0,
                }
            )
    raw_df = pd.DataFrame(rows)
    ml_df = build_feature_frame(raw_df, include_targets=True)

    # Con 12 dias: se pierden 7 por lag_7 y 1 por target t+1 -> 4 filas por ciudad
    assert len(ml_df) == 8

    stgo_day8 = ml_df[
        (ml_df["city"] == "santiago") & (ml_df["date"] == "2025-01-08")
    ].iloc[0]
    assert stgo_day8["temp_max"] == 27.0
    assert stgo_day8["temp_range"] == 8.0
    assert stgo_day8["temp_max_lag_1"] == 26.0
    assert stgo_day8["temp_max_lag_7"] == 20.0
    assert stgo_day8["temp_max_roll_mean_3"] == pytest.approx(26.0)
    assert stgo_day8[REG_TARGET_COL] == 28.0

    # Verifica que Temuco no herede valores de Santiago
    temuco_day8 = ml_df[
        (ml_df["city"] == "temuco") & (ml_df["date"] == "2025-01-08")
    ].iloc[0]
    assert temuco_day8["temp_max_lag_1"] == 16.0
    assert temuco_day8["temp_max_lag_7"] == 10.0


def test_no_future_to_past_data_leakage(synthetic_daily_df: pd.DataFrame) -> None:
    """Modificar el dia t+1 no debe alterar ninguna feature del dia t."""
    base_ml = build_feature_frame(synthetic_daily_df, include_targets=True)

    perturbed = synthetic_daily_df.copy()
    target_date = "2025-02-15"
    prev_date = "2025-02-14"
    mask = (perturbed["city"] == "santiago") & (perturbed["date"] == target_date)
    perturbed.loc[mask, "temp_max"] = 45.0
    perturbed.loc[mask, "precipitation_sum"] = 99.0

    perturbed_ml = build_feature_frame(perturbed, include_targets=True)

    row_base = base_ml[
        (base_ml["city"] == "santiago") & (base_ml["date"] == prev_date)
    ].iloc[0]
    row_pert = perturbed_ml[
        (perturbed_ml["city"] == "santiago") & (perturbed_ml["date"] == prev_date)
    ].iloc[0]

    # Ninguna columna de entrada (FEATURE_COLUMNS) del dia t puede cambiar
    for col in FEATURE_COLUMNS:
        v_base, v_pert = row_base[col], row_pert[col]
        if pd.isna(v_base) and pd.isna(v_pert):
            continue
        assert v_base == v_pert, f"Fuga detectada en columna {col}"

    # Pero el target del dia t (que mira a t+1) si debe reflejar el cambio
    assert row_pert[REG_TARGET_COL] == 45.0
    assert row_pert[CLF_TARGET_COL] == 1


def test_extreme_event_rules() -> None:
    flags = is_extreme_event(
        temp_max=pd.Series([33.0, 25.0, 20.0, 22.0]),
        temp_min=pd.Series([15.0, 0.0, 10.0, 12.0]),
        precipitation_sum=pd.Series([0.0, 0.0, 20.0, 5.0]),
    )
    assert flags.tolist() == [1, 1, 1, 0]


def test_run_features_writes_dataset_csv(
    tmp_path: Path,
    daily_payload_factory,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    bundle = {
        "metadata": {"source": "test"},
        "cities": {
            "santiago": daily_payload_factory(n_days=20, base_temp_max=25.0),
            "temuco": daily_payload_factory(n_days=20, base_temp_max=15.0),
        },
    }
    raw_file = raw_dir / "openmeteo_test.json"
    raw_file.write_text(json.dumps(bundle), encoding="utf-8")

    out_csv = tmp_path / "processed" / "dataset_ml.csv"
    res = run_features(raw_path=raw_file, output_path=out_csv)

    assert res.output_path.is_file()
    assert res.ml_rows == 24  # (20 - 7 - 1) * 2 ciudades
    loaded = pd.read_csv(out_csv)
    assert set(FEATURE_COLUMNS).issubset(loaded.columns)
    assert {REG_TARGET_COL, CLF_TARGET_COL}.issubset(loaded.columns)
