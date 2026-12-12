"""Pruebas unitarias offline del motor iterativo MOS, CQR y diagnosticos."""

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from clima_ml.features import build_feature_frame
from clima_ml.train import chronological_split, train_and_evaluate


def test_chronological_split_strictly_orders_train_before_test(
    synthetic_daily_df: pd.DataFrame,
) -> None:
    ml_df = build_feature_frame(synthetic_daily_df, include_targets=True)
    train_df, test_df = chronological_split(ml_df, test_ratio=0.2)

    assert not train_df.empty
    assert not test_df.empty
    assert str(train_df["date"].max()) < str(test_df["date"].min())
    assert set(train_df["date"]).isdisjoint(set(test_df["date"]))


def test_train_and_evaluate_saves_models_quantiles_and_diagnostics(
    synthetic_daily_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    ml_df = build_feature_frame(synthetic_daily_df, include_targets=True)

    result = train_and_evaluate(
        ml_df,
        test_ratio=0.2,
        reg_model_path=tmp_path / "reg_model.joblib",
        reg_q10_model_path=tmp_path / "reg_q10_model.joblib",
        reg_q90_model_path=tmp_path / "reg_q90_model.joblib",
        clf_model_path=tmp_path / "clf_model.joblib",
        hazard_models_path=tmp_path / "hazard_models.joblib",
        metrics_path=tmp_path / "metrics.json",
        diagnostics_path=tmp_path / "diagnostics.json",
    )

    assert result.reg_model_path.is_file()
    assert result.reg_q10_model_path.is_file()
    assert result.reg_q90_model_path.is_file()
    assert result.clf_model_path.is_file()
    assert result.hazard_models_path.is_file()
    assert result.metrics_path.is_file()
    assert result.diagnostics_path.is_file()

    reg_model = joblib.load(result.reg_model_path)
    clf_model = joblib.load(result.clf_model_path)
    assert hasattr(reg_model, "predict")
    assert hasattr(clf_model, "predict_proba")

    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert metrics["train_date_range"][1] < metrics["test_date_range"][0]
    assert len(metrics["iterations"]) == 4
    assert 0.0 <= metrics["regression"]["interval_80_coverage"] <= 1.0
    assert metrics["regression"]["cqr_margin_c"] >= 0.0
    assert "mae" in metrics["regression"]["baseline_persistence"]
    assert "brier" in metrics["classification"]["baseline_persistence"]

    diagnostics = json.loads(result.diagnostics_path.read_text(encoding="utf-8"))
    assert len(diagnostics["regression"]["test_points"]) == metrics["test_rows"]
    assert len(diagnostics["classification"]["test_points"]) == metrics["test_rows"]
    assert len(diagnostics["regression"]["feature_importance"]) > 0


def test_chronological_split_invalid_ratio(synthetic_daily_df: pd.DataFrame) -> None:
    ml_df = build_feature_frame(synthetic_daily_df, include_targets=True)
    with pytest.raises(ValueError, match="test_ratio"):
        chronological_split(ml_df, test_ratio=0.9)
