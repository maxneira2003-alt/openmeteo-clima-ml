"""Pruebas unitarias offline para inferencia probabilistica, What-If y lanzador."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from clima_ml.config import PROJECT_ROOT
from clima_ml.features import build_feature_frame
from clima_ml.predict import (
    classify_alert_level,
    main,
    predict_next_day,
    simulate_what_if,
)
from clima_ml.train import train_and_evaluate


@pytest.mark.parametrize(
    ("prob", "threshold", "expected"),
    [
        (0.10, 0.50, "Normal"),
        (0.35, 0.50, "Precaución"),
        (0.50, 0.50, "Alerta"),
        (0.85, 0.70, "Alerta"),
    ],
)
def test_classify_alert_level(prob: float, threshold: float, expected: str) -> None:
    assert classify_alert_level(prob, threshold=threshold) == expected


def test_predict_next_day_and_what_if_offline(
    synthetic_daily_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    ml_df = build_feature_frame(synthetic_daily_df, include_targets=True)
    train_res = train_and_evaluate(
        ml_df,
        reg_model_path=tmp_path / "reg_model.joblib",
        reg_q10_model_path=tmp_path / "reg_q10_model.joblib",
        reg_q90_model_path=tmp_path / "reg_q90_model.joblib",
        clf_model_path=tmp_path / "clf_model.joblib",
        hazard_models_path=tmp_path / "hazard_models.joblib",
        metrics_path=tmp_path / "metrics.json",
        diagnostics_path=tmp_path / "diagnostics.json",
    )

    stgo_recent = synthetic_daily_df[synthetic_daily_df["city"] == "santiago"].tail(16)

    pred = predict_next_day(
        city="santiago",
        threshold=0.50,
        reg_model_path=train_res.reg_model_path,
        clf_model_path=train_res.clf_model_path,
        reg_q10_model_path=train_res.reg_q10_model_path,
        reg_q90_model_path=train_res.reg_q90_model_path,
        hazard_models_path=train_res.hazard_models_path,
        recent_df=stgo_recent,
    )

    assert pred["city"] == "santiago"
    assert pred["target_date"] > pred["reference_date"]
    assert pred["predicted_temp_p10_c"] <= pred["predicted_temp_max_c"]
    assert pred["predicted_temp_max_c"] <= pred["predicted_temp_p90_c"]
    assert set(pred["hazard_probabilities"].keys()) == {"heat", "frost", "rain"}
    assert 0.0 <= pred["extreme_probability"] <= 1.0
    assert pred["alert_level"] in {"Normal", "Precaución", "Alerta"}

    sim = simulate_what_if(
        city="santiago",
        recent_series=pred["recent_series"],
        delta_temp_max=6.0,
        precip_today_mm=25.0,
        threshold=0.50,
        reg_model_path=train_res.reg_model_path,
        clf_model_path=train_res.clf_model_path,
    )
    assert sim["predicted_temp_max_c"] >= pred["predicted_temp_max_c"] - 2.0
    assert sim["predicted_temp_p10_c"] <= sim["predicted_temp_p90_c"]


def test_predict_errors_and_cli(
    synthetic_daily_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_response,
    daily_payload_factory,
) -> None:
    with pytest.raises(FileNotFoundError):
        predict_next_day(
            "santiago",
            reg_model_path=tmp_path / "no_reg.joblib",
            clf_model_path=tmp_path / "no_clf.joblib",
            recent_df=synthetic_daily_df,
        )

    with pytest.raises(ValueError, match="Ciudad desconocida"):
        predict_next_day("valdivia", recent_df=synthetic_daily_df)

    ml_df = build_feature_frame(synthetic_daily_df, include_targets=True)
    train_and_evaluate(
        ml_df,
        reg_model_path=tmp_path / "reg_model.joblib",
        reg_q10_model_path=tmp_path / "reg_q10_model.joblib",
        reg_q90_model_path=tmp_path / "reg_q90_model.joblib",
        clf_model_path=tmp_path / "clf_model.joblib",
        hazard_models_path=tmp_path / "hazard_models.joblib",
        metrics_path=tmp_path / "metrics.json",
        diagnostics_path=tmp_path / "diagnostics.json",
    )

    payload = daily_payload_factory(n_days=14, base_temp_max=26.0)
    monkeypatch.setattr(
        "clima_ml.extract.requests.get",
        Mock(return_value=make_response(status_code=200, json_data=payload)),
    )
    assert main(["--city", "santiago", "--models-dir", str(tmp_path)]) == 0


def test_run_app_launcher_command() -> None:
    launcher_path = PROJECT_ROOT / "run_app.py"
    spec = importlib.util.spec_from_file_location("run_app", launcher_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    cmd = module.build_streamlit_command(port=8504)
    assert "streamlit" in cmd
    assert "8504" in cmd
    assert "--server.headless" in cmd
    assert "true" in cmd
