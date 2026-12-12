"""Capa de inferencia probabilistica, desglose de amenazas y simulacion What-If."""

import argparse
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from clima_ml.config import (
    CHILE_TZ,
    CITIES,
    CLF_MODEL_PATH,
    DEFAULT_TIMEOUT,
    FEATURE_COLUMNS,
    HAZARD_MODELS_PATH,
    METRICS_PATH,
    RECENT_PAST_DAYS,
    REG_MODEL_PATH,
    REG_Q10_MODEL_PATH,
    REG_Q90_MODEL_PATH,
)
from clima_ml.extract import OpenMeteoError, fetch_city_recent
from clima_ml.features import (
    OPTIONAL_ATMOSPHERIC_COLUMNS,
    build_feature_frame,
    city_daily_payload_to_dataframe,
)

logger = logging.getLogger(__name__)


def classify_alert_level(probability: float, threshold: float = 0.50) -> str:
    """Traduce una probabilidad [0, 1] a Normal, Precaucion o Alerta."""
    if not (0.05 <= threshold <= 0.95):
        raise ValueError("El umbral de alerta debe estar entre 0.05 y 0.95.")
    if probability >= threshold:
        return "Alerta"
    caution_threshold = max(threshold * 0.65, 0.20)
    if probability >= caution_threshold:
        return "Precaución"
    return "Normal"


def get_recommended_threshold(metrics_path: str | Path = METRICS_PATH) -> float:
    """Lee el umbral optimizado en validacion desde metrics.json (o 0.50)."""
    path = Path(metrics_path)
    if not path.is_file():
        return 0.50
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        val = float(data.get("recommended_threshold", 0.50))
        return val if 0.05 <= val <= 0.95 else 0.50
    except (ValueError, TypeError, OSError):
        return 0.50


def get_cqr_margin(metrics_path: str | Path = METRICS_PATH) -> float:
    """Lee el margen conformal CQR (en grados C) desde metrics.json."""
    path = Path(metrics_path)
    if not path.is_file():
        return 0.0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        val = float(data.get("regression", {}).get("cqr_margin_c", 0.0))
        return max(0.0, val)
    except (ValueError, TypeError, OSError):
        return 0.0


def _load_artifact_bundle(
    reg_model_path: str | Path,
    clf_model_path: str | Path,
    reg_q10_model_path: str | Path | None = None,
    reg_q90_model_path: str | Path | None = None,
    hazard_models_path: str | Path | None = None,
) -> dict[str, Any]:
    reg_path = Path(reg_model_path)
    clf_path = Path(clf_model_path)
    if not reg_path.is_file() or not clf_path.is_file():
        raise FileNotFoundError(
            "No se encontraron los modelos entrenados (.joblib). "
            "Ejecuta 'python -m clima_ml.extract', 'python -m clima_ml.features' "
            "y 'python -m clima_ml.train'."
        )

    models_dir = reg_path.parent
    q10_path = (
        Path(reg_q10_model_path)
        if reg_q10_model_path is not None
        else models_dir / "reg_q10_model.joblib"
    )
    q90_path = (
        Path(reg_q90_model_path)
        if reg_q90_model_path is not None
        else models_dir / "reg_q90_model.joblib"
    )
    haz_path = (
        Path(hazard_models_path)
        if hazard_models_path is not None
        else models_dir / "hazard_models.joblib"
    )

    return {
        "reg": joblib.load(reg_path),
        "clf": joblib.load(clf_path),
        "reg_q10": joblib.load(q10_path) if q10_path.is_file() else None,
        "reg_q90": joblib.load(q90_path) if q90_path.is_file() else None,
        "hazards": joblib.load(haz_path) if haz_path.is_file() else {},
    }


def _today_chile() -> date:
    return datetime.now(ZoneInfo(CHILE_TZ)).date()


def _extract_prob_class1(model: Any, x_row: pd.DataFrame) -> float:
    proba = model.predict_proba(x_row)[0]
    classes = list(model.classes_)
    return float(proba[classes.index(1)]) if 1 in classes else 0.0


def _score_feature_row(
    artifacts: dict[str, Any],
    x_row: pd.DataFrame,
    threshold: float,
    cqr_margin_c: float = 0.0,
) -> dict[str, Any]:
    """Ejecuta regresion puntual, banda cuantilic P10-P90 (CQR), alerta y amenazas."""
    pred_temp = float(artifacts["reg"].predict(x_row)[0])

    if artifacts["reg_q10"] is not None and artifacts["reg_q90"] is not None:
        q10 = min(
            float(artifacts["reg_q10"].predict(x_row)[0]) - cqr_margin_c,
            pred_temp,
        )
        q90 = max(
            float(artifacts["reg_q90"].predict(x_row)[0]) + cqr_margin_c,
            pred_temp,
        )
    else:
        q10 = pred_temp - 2.2
        q90 = pred_temp + 2.2

    extreme_prob = round(_extract_prob_class1(artifacts["clf"], x_row), 4)
    alert_level = classify_alert_level(extreme_prob, threshold=threshold)

    hazard_probs: dict[str, float] = {}
    for key in ("heat", "frost", "rain"):
        h_model = artifacts["hazards"].get(key)
        if h_model is not None:
            hazard_probs[key] = round(_extract_prob_class1(h_model, x_row), 4)
        else:
            hazard_probs[key] = 0.0

    dominant_hazard = max(hazard_probs, key=lambda k: hazard_probs[k])
    return {
        "predicted_temp_max_c": round(pred_temp, 2),
        "predicted_temp_p10_c": round(q10, 2),
        "predicted_temp_p90_c": round(q90, 2),
        "uncertainty_spread_c": round(q90 - q10, 2),
        "extreme_probability": extreme_prob,
        "alert_threshold": round(float(threshold), 2),
        "alert_level": alert_level,
        "hazard_probabilities": hazard_probs,
        "dominant_hazard": dominant_hazard,
    }


def _safe_round(value: object, digits: int = 2) -> float | None:
    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    return round(numeric, digits) if np.isfinite(numeric) else None


def predict_next_day(
    city: str,
    *,
    threshold: float | None = None,
    reg_model_path: str | Path = REG_MODEL_PATH,
    clf_model_path: str | Path = CLF_MODEL_PATH,
    reg_q10_model_path: str | Path | None = REG_Q10_MODEL_PATH,
    reg_q90_model_path: str | Path | None = REG_Q90_MODEL_PATH,
    hazard_models_path: str | Path | None = HAZARD_MODELS_PATH,
    recent_df: pd.DataFrame | None = None,
    past_days: int = RECENT_PAST_DAYS,
    timeout: float = DEFAULT_TIMEOUT,
    today: date | None = None,
) -> dict[str, Any]:
    """Calcula las features de hoy y predice temp_max (P10/P50/P90) y alerta D+1."""
    if city not in CITIES:
        valid = ", ".join(CITIES)
        raise ValueError(f"Ciudad desconocida: {city!r}. Validas: {valid}.")

    resolved_threshold = (
        threshold
        if threshold is not None
        else get_recommended_threshold(Path(reg_model_path).parent / "metrics.json")
    )
    if not (0.05 <= resolved_threshold <= 0.95):
        raise ValueError("El umbral de alerta debe estar entre 0.05 y 0.95.")

    artifacts = _load_artifact_bundle(
        reg_model_path=reg_model_path,
        clf_model_path=clf_model_path,
        reg_q10_model_path=reg_q10_model_path,
        reg_q90_model_path=reg_q90_model_path,
        hazard_models_path=hazard_models_path,
    )

    if recent_df is None:
        payload = fetch_city_recent(
            city=city,
            past_days=past_days,
            forecast_days=1,
            timeout=timeout,
        )
        obs_df = city_daily_payload_to_dataframe(city, payload)
        ref_today = today if today is not None else _today_chile()
        obs_df = obs_df.loc[obs_df["date"] <= ref_today.isoformat()].copy()
    else:
        obs_df = recent_df.copy()
        if "city" not in obs_df.columns:
            obs_df["city"] = city
        obs_df = obs_df.loc[obs_df["city"] == city].copy()

    obs_df = obs_df.dropna(
        subset=["temp_max", "temp_min", "precipitation_sum", "wind_speed_max"]
    ).sort_values("date", kind="mergesort")

    feature_df = build_feature_frame(obs_df, include_targets=False)
    if feature_df.empty:
        raise ValueError(
            "No hay suficientes dias recientes completos (minimo 8 dias) para generar features."
        )

    latest_row = feature_df.iloc[[-1]].copy()
    reference_date_str = str(latest_row["date"].iloc[0])
    target_date_str = (
        date.fromisoformat(reference_date_str) + timedelta(days=1)
    ).isoformat()

    x_latest = latest_row[FEATURE_COLUMNS]
    cqr_margin = get_cqr_margin(Path(reg_model_path).parent / "metrics.json")
    scored = _score_feature_row(
        artifacts,
        x_latest,
        threshold=resolved_threshold,
        cqr_margin_c=cqr_margin,
    )

    recent_series: list[dict[str, Any]] = []
    for row in obs_df.itertuples(index=False):
        item: dict[str, Any] = {
            "date": str(row.date),
            "temp_max": _safe_round(row.temp_max),
            "temp_min": _safe_round(row.temp_min),
            "precipitation_sum": _safe_round(row.precipitation_sum),
            "wind_speed_max": _safe_round(row.wind_speed_max),
        }
        for col in OPTIONAL_ATMOSPHERIC_COLUMNS:
            item[col] = _safe_round(getattr(row, col, None))
        recent_series.append(item)

    city_cfg = CITIES[city]
    return {
        "city": city,
        "city_display_name": city_cfg.display_name,
        "climate_label": city_cfg.climate_label,
        "latitude": city_cfg.latitude,
        "longitude": city_cfg.longitude,
        "elevation_m": city_cfg.elevation_m,
        "reference_date": reference_date_str,
        "target_date": target_date_str,
        **scored,
        "latest_observed": recent_series[-1],
        "recent_series": recent_series,
    }


def simulate_what_if(
    city: str,
    recent_series: list[dict[str, Any]],
    *,
    delta_temp_max: float = 0.0,
    delta_pressure_hpa: float = 0.0,
    precip_today_mm: float | None = None,
    cloud_cover_today_pct: float | None = None,
    threshold: float = 0.50,
    reg_model_path: str | Path = REG_MODEL_PATH,
    clf_model_path: str | Path = CLF_MODEL_PATH,
) -> dict[str, Any]:
    """Perturba las condiciones del ultimo dia y recalcula la prediccion D+1 en vivo."""
    obs_df = pd.DataFrame(recent_series)
    obs_df["city"] = city
    last_idx = obs_df.index[-1]

    obs_df.loc[last_idx, "temp_max"] = (
        float(obs_df.loc[last_idx, "temp_max"]) + delta_temp_max
    )
    if "temp_min" in obs_df.columns and pd.notna(obs_df.loc[last_idx, "temp_min"]):
        obs_df.loc[last_idx, "temp_min"] = min(
            float(obs_df.loc[last_idx, "temp_max"]) - 1.0,
            float(obs_df.loc[last_idx, "temp_min"]) + delta_temp_max * 0.6,
        )
    if "surface_pressure_hpa" in obs_df.columns and pd.notna(
        obs_df.loc[last_idx, "surface_pressure_hpa"]
    ):
        obs_df.loc[last_idx, "surface_pressure_hpa"] = (
            float(obs_df.loc[last_idx, "surface_pressure_hpa"]) + delta_pressure_hpa
        )
    if precip_today_mm is not None:
        obs_df.loc[last_idx, "precipitation_sum"] = float(precip_today_mm)
    if cloud_cover_today_pct is not None and "cloud_cover_pct" in obs_df.columns:
        obs_df.loc[last_idx, "cloud_cover_pct"] = float(cloud_cover_today_pct)

    return predict_next_day(
        city=city,
        threshold=threshold,
        reg_model_path=reg_model_path,
        clf_model_path=clf_model_path,
        recent_df=obs_df,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI para inferencia por ciudad."""
    parser = argparse.ArgumentParser(
        prog="python -m clima_ml.predict",
        description="Predice la temperatura maxima (P10/P50/P90) y alerta extrema D+1.",
    )
    parser.add_argument(
        "--city",
        choices=list(CITIES),
        default="santiago",
        help="Ciudad chilena a predecir (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Umbral de probabilidad para estado Alerta (por defecto: optimo de metrics.json).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REG_MODEL_PATH.parent,
        help="Carpeta con modelos .joblib (por defecto: models).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime el resultado completo en formato JSON.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Activa logs detallados (nivel DEBUG).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI para inferencia."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        prediction = predict_next_day(
            city=args.city,
            threshold=args.threshold,
            reg_model_path=args.models_dir / "reg_model.joblib",
            clf_model_path=args.models_dir / "clf_model.joblib",
            reg_q10_model_path=args.models_dir / "reg_q10_model.joblib",
            reg_q90_model_path=args.models_dir / "reg_q90_model.joblib",
            hazard_models_path=args.models_dir / "hazard_models.joblib",
        )
    except (FileNotFoundError, ValueError, OpenMeteoError, OSError) as exc:
        logger.error("Error en la prediccion: %s", exc)
        return 1

    if args.json:
        print(json.dumps(prediction, indent=2, ensure_ascii=False))
    else:
        print(
            f"Ciudad: {prediction['city_display_name']} | "
            f"Referencia: {prediction['reference_date']} -> Objetivo: {prediction['target_date']}"
        )
        print(
            f"Temp. maxima predicha (D+1): {prediction['predicted_temp_max_c']:.1f} C "
            f"[P10-P90: {prediction['predicted_temp_p10_c']:.1f} a "
            f"{prediction['predicted_temp_p90_c']:.1f} C] | "
            f"Prob. evento extremo: {prediction['extreme_probability']:.1%} | "
            f"Estado: {prediction['alert_level']} (umbral {prediction['alert_threshold']:.0%})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
