"""Pruebas unitarias offline para los graficos interactivos de ambas vistas."""

from pathlib import Path

import pandas as pd

from clima_ml.features import build_feature_frame
from clima_ml.predict import predict_next_day
from clima_ml.train import train_and_evaluate
from clima_ml.ui_charts import (
    build_calibration_chart,
    build_chile_stations_map,
    build_chronological_split_chart,
    build_confusion_matrix_figure,
    build_feature_importance_chart,
    build_hazard_breakdown_chart,
    build_iterations_evolution_chart,
    build_quantile_band_sample_chart,
    build_reg_actual_vs_pred_chart,
    build_reg_residuals_by_city_chart,
    build_risk_gauge,
    build_roc_pr_curves_chart,
    build_synoptic_meteogram,
)


def test_all_weather_and_ml_engine_charts_build_cleanly(
    synthetic_daily_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    ml_df = build_feature_frame(synthetic_daily_df, include_targets=True)
    res = train_and_evaluate(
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
        "santiago",
        threshold=0.40,
        reg_model_path=res.reg_model_path,
        clf_model_path=res.clf_model_path,
        recent_df=stgo_recent,
    )

    assert (
        len(
            build_risk_gauge(
                pred["extreme_probability"], 0.40, pred["alert_level"]
            ).data
        )
        == 1
    )
    assert len(build_hazard_breakdown_chart(pred["hazard_probabilities"]).data) == 1
    assert len(build_chile_stations_map([pred]).data) == 1
    assert (
        len(build_synoptic_meteogram(pd.DataFrame(pred["recent_series"]), pred).data)
        >= 4
    )

    metrics = res.metrics
    diag = res.diagnostics
    assert (
        len(
            build_iterations_evolution_chart(
                metrics["iterations"],
                metrics["regression"]["baseline_persistence"],
                metrics["classification"]["baseline_persistence"],
            ).data
        )
        == 5
    )
    assert (
        len(build_chronological_split_chart(metrics, diag["city_extreme_rates"]).data)
        == 4
    )
    assert (
        len(
            build_feature_importance_chart(
                diag["regression"]["feature_importance"], "Imp"
            ).data
        )
        == 1
    )
    assert (
        len(build_reg_actual_vs_pred_chart(diag["regression"]["test_points"]).data) >= 2
    )
    assert (
        len(build_reg_residuals_by_city_chart(diag["regression"]["test_points"]).data)
        >= 1
    )
    assert (
        len(
            build_quantile_band_sample_chart(
                diag["regression"]["test_points"], "santiago"
            ).data
        )
        == 4
    )

    clf_w = metrics["classification"]["winner"]
    assert (
        len(
            build_roc_pr_curves_chart(
                diag["classification"]["roc_curve"],
                diag["classification"]["pr_curve"],
                metrics["classification"]["models"][clf_w],
                metrics["classification"]["baseline_persistence"],
            ).data
        )
        >= 1
    )
    assert (
        len(build_calibration_chart(diag["classification"]["calibration_curve"]).data)
        >= 1
    )

    cm_fig, cm_stats = build_confusion_matrix_figure(
        diag["classification"]["test_points"],
        threshold=0.30,
    )
    assert len(cm_fig.data) == 1
    assert (
        cm_stats["tp"] + cm_stats["tn"] + cm_stats["fp"] + cm_stats["fn"]
        == metrics["test_rows"]
    )
