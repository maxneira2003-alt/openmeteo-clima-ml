"""Capa de inferencia para predecir temperatura maxima y alerta extrema de manana."""

import argparse
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from clima_ml.config import (
    CHILE_TZ,
    CITIES,
    CLF_MODEL_PATH,
    DEFAULT_TIMEOUT,
    FEATURE_COLUMNS,
    RECENT_PAST_DAYS,
    REG_MODEL_PATH,
)
from clima_ml.extract import OpenMeteoError, fetch_city_recent
from clima_ml.features import build_feature_frame, city_daily_payload_to_dataframe

logger = logging.getLogger(__name__)


def classify_alert_level(probability: float, threshold: float = 0.50) -> str:
    """Traduce una probabilidad [0, 1] a Normal, Precaucion o Alerta."""
    if not (0.05 <= threshold <= 0.95):
        raise ValueError("El umbral de alerta debe estar entre 0.05 y 0.95.")
    if probability >= threshold:
        return "Alerta"
    caution_threshold = max(threshold * 0.65, 0.25)
    if probability >= caution_threshold:
        return "Precaución"
    return "Normal"


def _load_models(
    reg_model_path: str | Path,
    clf_model_path: str | Path,
) -> tuple[Any, Any]:
    reg_path = Path(reg_model_path)
    clf_path = Path(clf_model_path)
    if not reg_path.is_file() or not clf_path.is_file():
        raise FileNotFoundError(
            "No se encontraron los modelos entrenados (.joblib). "
            "Ejecuta 'python -m clima_ml.extract', 'python -m clima_ml.features' "
            "y 'python -m clima_ml.train'."
        )
    return joblib.load(reg_path), joblib.load(clf_path)


def _today_chile() -> date:
    return datetime.now(ZoneInfo(CHILE_TZ)).date()


def predict_next_day(
    city: str,
    *,
    threshold: float = 0.50,
    reg_model_path: str | Path = REG_MODEL_PATH,
    clf_model_path: str | Path = CLF_MODEL_PATH,
    recent_df: pd.DataFrame | None = None,
    past_days: int = RECENT_PAST_DAYS,
    timeout: float = DEFAULT_TIMEOUT,
    today: date | None = None,
) -> dict[str, Any]:
    """Calcula las features de hoy y predice temp_max y alerta para manana (D+1)."""
    if city not in CITIES:
        valid = ", ".join(CITIES)
        raise ValueError(f"Ciudad desconocida: {city!r}. Validas: {valid}.")
    if not (0.05 <= threshold <= 0.95):
        raise ValueError("El umbral de alerta debe estar entre 0.05 y 0.95.")

    reg_model, clf_model = _load_models(reg_model_path, clf_model_path)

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
    predicted_temp = round(float(reg_model.predict(x_latest)[0]), 2)

    proba = clf_model.predict_proba(x_latest)[0]
    classes = list(clf_model.classes_)
    extreme_prob = round(
        float(proba[classes.index(1)]) if 1 in classes else 0.0,
        4,
    )
    alert_level = classify_alert_level(extreme_prob, threshold=threshold)

    recent_series = [
        {
            "date": str(row.date),
            "temp_max": round(float(row.temp_max), 2),
            "temp_min": round(float(row.temp_min), 2),
            "precipitation_sum": round(float(row.precipitation_sum), 2),
            "wind_speed_max": round(float(row.wind_speed_max), 2),
        }
        for row in obs_df.itertuples(index=False)
    ]

    city_cfg = CITIES[city]
    return {
        "city": city,
        "city_display_name": city_cfg.display_name,
        "climate_label": city_cfg.climate_label,
        "reference_date": reference_date_str,
        "target_date": target_date_str,
        "predicted_temp_max_c": predicted_temp,
        "extreme_probability": extreme_prob,
        "alert_threshold": round(float(threshold), 2),
        "alert_level": alert_level,
        "latest_observed": recent_series[-1],
        "recent_series": recent_series,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI para inferencia por ciudad."""
    parser = argparse.ArgumentParser(
        prog="python -m clima_ml.predict",
        description="Predice la temperatura maxima y alerta extrema para manana.",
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
        default=0.50,
        help="Umbral de probabilidad para estado Alerta (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REG_MODEL_PATH.parent,
        help="Carpeta con reg_model.joblib y clf_model.joblib (por defecto: models).",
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
            f"Temp. maxima predicha (D+1): {prediction['predicted_temp_max_c']:.1f} C | "
            f"Prob. evento extremo: {prediction['extreme_probability']:.1%} | "
            f"Estado: {prediction['alert_level']} (umbral {prediction['alert_threshold']:.0%})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
