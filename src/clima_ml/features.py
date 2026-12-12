"""Ingenieria de variables temporales sin fuga de datos (data leakage)."""

import argparse
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from clima_ml.config import (
    CLF_TARGET_COL,
    DATASET_ML_PATH,
    FEATURE_COLUMNS,
    FROST_THRESHOLD_C,
    HEAT_THRESHOLD_C,
    HEAVY_RAIN_MM,
    LAG_DAYS,
    LAG_SOURCE_COLUMNS,
    RAW_DATA_DIR,
    REG_TARGET_COL,
    ROLLING_SOURCE_COLUMNS,
    ROLLING_WINDOWS,
)
from clima_ml.extract import OpenMeteoError, validate_daily_payload

logger = logging.getLogger(__name__)

BASE_DAILY_COLUMNS = [
    "city",
    "date",
    "temp_max",
    "temp_min",
    "precipitation_sum",
    "wind_speed_max",
]


@dataclass(frozen=True)
class FeaturesResult:
    """Resumen de la construccion del dataset de Machine Learning."""

    dataframe: pd.DataFrame
    source_path: Path
    output_path: Path
    raw_rows: int
    ml_rows: int
    extreme_rate: float


def find_latest_raw_file(raw_dir: str | Path = RAW_DATA_DIR) -> Path:
    """Encuentra el archivo JSON crudo mas reciente en data/raw/."""
    target_dir = Path(raw_dir)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"La carpeta de crudos no existe: {target_dir}")

    candidates = [path for path in target_dir.glob("*.json") if path.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No se encontraron archivos JSON en {target_dir}")

    return max(candidates, key=lambda path: path.stat().st_mtime)


def city_daily_payload_to_dataframe(
    city: str,
    payload: dict[str, Any],
) -> pd.DataFrame:
    """Convierte un payload diario de Open-Meteo para una ciudad a DataFrame."""
    validated = validate_daily_payload(payload)
    daily = validated["daily"]
    df = pd.DataFrame(
        {
            "city": city,
            "date": daily["time"],
            "temp_max": pd.to_numeric(daily["temperature_2m_max"], errors="coerce"),
            "temp_min": pd.to_numeric(daily["temperature_2m_min"], errors="coerce"),
            "precipitation_sum": pd.to_numeric(
                daily["precipitation_sum"], errors="coerce"
            ),
            "wind_speed_max": pd.to_numeric(
                daily["wind_speed_10m_max"], errors="coerce"
            ),
        }
    )
    return df[BASE_DAILY_COLUMNS]


def raw_bundle_to_dataframe(bundle: dict[str, Any]) -> pd.DataFrame:
    """Convierte el JSON multi-ciudad de extract.py en un DataFrame ordenado."""
    cities_block = bundle.get("cities")
    if not isinstance(cities_block, dict) or not cities_block:
        raise ValueError("El archivo crudo no contiene el bloque 'cities'.")

    frames = [
        city_daily_payload_to_dataframe(city_key, city_payload)
        for city_key, city_payload in cities_block.items()
    ]
    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    combined = (
        combined.dropna(subset=["city", "date"])
        .sort_values(["city", "date"], kind="mergesort")
        .drop_duplicates(subset=["city", "date"], keep="last")
        .reset_index(drop=True)
    )
    return combined[BASE_DAILY_COLUMNS]


def is_extreme_event(
    temp_max: pd.Series,
    temp_min: pd.Series,
    precipitation_sum: pd.Series,
    *,
    heat_threshold_c: float = HEAT_THRESHOLD_C,
    frost_threshold_c: float = FROST_THRESHOLD_C,
    heavy_rain_mm: float = HEAVY_RAIN_MM,
) -> pd.Series:
    """Evalua si cada fila cumple alguna regla de evento climatico extremo."""
    cond_heat = temp_max >= heat_threshold_c
    cond_frost = temp_min <= frost_threshold_c
    cond_rain = precipitation_sum >= heavy_rain_mm
    return (cond_heat | cond_frost | cond_rain).astype(int)


def build_feature_frame(
    df: pd.DataFrame,
    *,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Genera variables temporales por ciudad sin fuga de datos del futuro.

    Si `include_targets=True`, agrega los objetivos del dia siguiente (`t+1`)
    y descarta filas con nulos en features o targets.
    Si `include_targets=False` (inferencia), conserva hasta el ultimo dia `t`.
    """
    missing = [col for col in BASE_DAILY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas base para features: {missing}")

    if df.empty:
        cols = ["date", *FEATURE_COLUMNS]
        if include_targets:
            cols.extend([REG_TARGET_COL, CLF_TARGET_COL])
        return pd.DataFrame(columns=cols)

    working = df[BASE_DAILY_COLUMNS].copy()
    working["date_dt"] = pd.to_datetime(working["date"], errors="coerce")
    for num_col in ("temp_max", "temp_min", "precipitation_sum", "wind_speed_max"):
        working[num_col] = pd.to_numeric(working[num_col], errors="coerce")

    working = (
        working.dropna(subset=["city", "date_dt"])
        .sort_values(["city", "date_dt"], kind="mergesort")
        .drop_duplicates(subset=["city", "date_dt"], keep="last")
        .reset_index(drop=True)
    )

    working["date"] = working["date_dt"].dt.strftime("%Y-%m-%d")
    working["temp_range"] = working["temp_max"] - working["temp_min"]

    grouped = working.groupby("city", sort=False)

    # Rezagos estrictamente pasados (t-1, t-2, t-3, t-7) por ciudad
    for col in LAG_SOURCE_COLUMNS:
        for lag in LAG_DAYS:
            working[f"{col}_lag_{lag}"] = grouped[col].shift(lag)

    # Promedios moviles usando solo informacion hasta el dia t por ciudad
    for col in ROLLING_SOURCE_COLUMNS:
        for window in ROLLING_WINDOWS:
            working[f"{col}_roll_mean_{window}"] = grouped[col].transform(
                lambda series, w=window: series.rolling(window=w, min_periods=w).mean()
            )

    # Estacionalidad ciclica basada en el dia del ano
    day_of_year = working["date_dt"].dt.day_of_year.astype(float)
    angle = 2.0 * math.pi * day_of_year / 365.25
    working["day_of_year_sin"] = np.sin(angle)
    working["day_of_year_cos"] = np.cos(angle)

    output_cols = ["date", *FEATURE_COLUMNS]
    required_cols = [*FEATURE_COLUMNS]

    if include_targets:
        next_temp_max = grouped["temp_max"].shift(-1)
        next_temp_min = grouped["temp_min"].shift(-1)
        next_precip = grouped["precipitation_sum"].shift(-1)
        next_date = grouped["date_dt"].shift(-1)

        # Garantiza que t+1 sea exactamente el dia calendario siguiente (sin saltos)
        is_consecutive = (next_date - working["date_dt"]).dt.days == 1
        valid_next = (
            is_consecutive
            & next_temp_max.notna()
            & next_temp_min.notna()
            & next_precip.notna()
        )

        working[REG_TARGET_COL] = next_temp_max.where(valid_next)
        extreme_flags = is_extreme_event(next_temp_max, next_temp_min, next_precip)
        working[CLF_TARGET_COL] = extreme_flags.where(valid_next)

        output_cols.extend([REG_TARGET_COL, CLF_TARGET_COL])
        required_cols.extend([REG_TARGET_COL, CLF_TARGET_COL])

    cleaned = working.dropna(subset=required_cols).copy()
    if include_targets and not cleaned.empty:
        cleaned[CLF_TARGET_COL] = cleaned[CLF_TARGET_COL].astype(int)

    return (
        cleaned[output_cols]
        .sort_values(["date", "city"], kind="mergesort")
        .reset_index(drop=True)
    )


def run_features(
    raw_path: str | Path | None = None,
    raw_dir: str | Path = RAW_DATA_DIR,
    output_path: str | Path = DATASET_ML_PATH,
) -> FeaturesResult:
    """Construye y guarda dataset_ml.csv a partir del JSON crudo de Open-Meteo."""
    source = Path(raw_path) if raw_path is not None else find_latest_raw_file(raw_dir)
    if not source.is_file():
        raise FileNotFoundError(f"No se encontro el archivo crudo: {source}")

    try:
        bundle = json.loads(source.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"El archivo crudo no es JSON valido: {source}") from exc

    raw_df = raw_bundle_to_dataframe(bundle)
    ml_df = build_feature_frame(raw_df, include_targets=True)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ml_df.to_csv(dest, index=False, encoding="utf-8")

    extreme_rate = float(ml_df[CLF_TARGET_COL].mean()) if not ml_df.empty else 0.0
    logger.info(
        "Dataset ML generado (%s): filas_crudas=%d, filas_ml=%d, tasa_extremos=%.2f%% -> %s",
        source.name,
        len(raw_df),
        len(ml_df),
        extreme_rate * 100.0,
        dest,
    )
    return FeaturesResult(
        dataframe=ml_df,
        source_path=source,
        output_path=dest,
        raw_rows=len(raw_df),
        ml_rows=len(ml_df),
        extreme_rate=extreme_rate,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI para generacion de variables y targets."""
    parser = argparse.ArgumentParser(
        prog="python -m clima_ml.features",
        description="Construye dataset_ml.csv con variables temporales sin fuga de datos.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Ruta a un JSON crudo (por defecto: el mas reciente en data/raw).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Carpeta donde buscar crudos (por defecto: data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATASET_ML_PATH,
        help="Ruta destino para dataset_ml.csv (por defecto: data/processed/dataset_ml.csv).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Activa logs detallados (nivel DEBUG).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI para la capa de features."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        result = run_features(
            raw_path=args.input,
            raw_dir=args.raw_dir,
            output_path=args.output,
        )
    except (FileNotFoundError, ValueError, OpenMeteoError, OSError) as exc:
        logger.error("Error al construir features: %s", exc)
        return 1

    print(
        f"Filas crudas: {result.raw_rows} | Filas ML: {result.ml_rows} | "
        f"Tasa extremos: {result.extreme_rate:.2%}"
    )
    print(result.output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
