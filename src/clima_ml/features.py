"""Ingenieria de variables atmosfericas y temporales sin fuga de datos."""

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
    API_TO_INTERNAL_COLUMN,
    BASIC_NUMERIC_FEATURE_COLUMNS,
    CITIES,
    CLF_TARGET_COL,
    DATASET_ML_PATH,
    FEATURE_COLUMNS,
    FROST_TARGET_COL,
    FROST_THRESHOLD_C,
    HEAT_TARGET_COL,
    HEAT_THRESHOLD_C,
    HEAVY_RAIN_MM,
    LAG_DAYS,
    LAG_SOURCE_COLUMNS,
    RAIN_TARGET_COL,
    RAW_DATA_DIR,
    REG_TARGET_COL,
    ROLLING_SOURCE_COLUMNS,
    ROLLING_WINDOWS,
    SYNOPTIC_LAG_COLUMNS,
    SYNOPTIC_LAG_DAYS,
)
from clima_ml.extract import OpenMeteoError, validate_daily_payload

logger = logging.getLogger(__name__)

CORE_DAILY_COLUMNS = [
    "city",
    "date",
    "temp_max",
    "temp_min",
    "precipitation_sum",
    "wind_speed_max",
]

OPTIONAL_ATMOSPHERIC_COLUMNS = [
    "temp_mean",
    "apparent_temp_max",
    "precipitation_hours",
    "wind_gusts_max",
    "wind_direction_deg",
    "solar_radiation_mj",
    "et0_mm",
    "humidity_mean",
    "dew_point_mean",
    "surface_pressure_hpa",
    "cloud_cover_pct",
]

ALL_DAILY_COLUMNS = [*CORE_DAILY_COLUMNS, *OPTIONAL_ATMOSPHERIC_COLUMNS]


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
    n_rows = len(daily["time"])

    data: dict[str, Any] = {
        "city": [city] * n_rows,
        "date": daily["time"],
    }
    for api_name, internal_name in API_TO_INTERNAL_COLUMN.items():
        if api_name in daily:
            data[internal_name] = pd.to_numeric(daily[api_name], errors="coerce")
        else:
            data[internal_name] = np.full(n_rows, np.nan, dtype=float)

    df = pd.DataFrame(data)
    return df[ALL_DAILY_COLUMNS]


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
    return combined[ALL_DAILY_COLUMNS]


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
    """Genera variables atmosfericas, sinopticas y temporales sin fuga de datos.

    Todas las variables del dia `t` dependen exclusivamente de `<= t` por ciudad.
    Los objetivos (`t+1`) se calculan validando dias calendario consecutivos.
    """
    missing = [col for col in CORE_DAILY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas base para features: {missing}")

    target_cols = [
        REG_TARGET_COL,
        CLF_TARGET_COL,
        HEAT_TARGET_COL,
        FROST_TARGET_COL,
        RAIN_TARGET_COL,
    ]
    if df.empty:
        cols = ["date", *FEATURE_COLUMNS]
        if include_targets:
            cols.extend(target_cols)
        return pd.DataFrame(columns=cols)

    working = df.copy()
    for opt_col in OPTIONAL_ATMOSPHERIC_COLUMNS:
        if opt_col not in working.columns:
            working[opt_col] = np.nan

    working = working[ALL_DAILY_COLUMNS].copy()
    working["date_dt"] = pd.to_datetime(working["date"], errors="coerce")
    for num_col in [*CORE_DAILY_COLUMNS[2:], *OPTIONAL_ATMOSPHERIC_COLUMNS]:
        working[num_col] = pd.to_numeric(working[num_col], errors="coerce")

    working = (
        working.dropna(subset=["city", "date_dt"])
        .sort_values(["city", "date_dt"], kind="mergesort")
        .drop_duplicates(subset=["city", "date_dt"], keep="last")
        .reset_index(drop=True)
    )

    working["date"] = working["date_dt"].dt.strftime("%Y-%m-%d")

    # Respaldo fisico si temp_mean no venia en un dataset sintetico minimo
    working["temp_mean"] = working["temp_mean"].fillna(
        (working["temp_max"] + working["temp_min"]) / 2.0
    )
    working["temp_range"] = working["temp_max"] - working["temp_min"]
    working["dewpoint_depression"] = working["temp_mean"] - working["dew_point_mean"]
    working["gust_factor"] = working["wind_gusts_max"] - working["wind_speed_max"]

    wind_rad = np.deg2rad(working["wind_direction_deg"])
    working["wind_dir_sin"] = np.sin(wind_rad)
    working["wind_dir_cos"] = np.cos(wind_rad)

    # Metadatos estaticos de estacion (topografia y latitud)
    working["latitude"] = working["city"].map(
        lambda key: CITIES[key].latitude if key in CITIES else np.nan
    )
    working["elevation_m"] = working["city"].map(
        lambda key: CITIES[key].elevation_m if key in CITIES else np.nan
    )

    grouped = working.groupby("city", sort=False)

    # Rezagos estrictamente pasados (t-1, t-2, t-3, t-7) por ciudad
    for col in LAG_SOURCE_COLUMNS:
        for lag in LAG_DAYS:
            working[f"{col}_lag_{lag}"] = grouped[col].shift(lag)

    for col in SYNOPTIC_LAG_COLUMNS:
        for lag in SYNOPTIC_LAG_DAYS:
            working[f"{col}_lag_{lag}"] = grouped[col].shift(lag)

    # Tendencias barometricas y termicas (deltas estrictamente pasados)
    working["pressure_diff_1d"] = grouped["surface_pressure_hpa"].diff(1)
    working["pressure_diff_3d"] = grouped["surface_pressure_hpa"].diff(3)
    working["temp_max_diff_1d"] = grouped["temp_max"].diff(1)
    working["temp_min_diff_1d"] = grouped["temp_min"].diff(1)
    working["humidity_diff_1d"] = grouped["humidity_mean"].diff(1)

    # Promedios moviles, volatilidad y acumulados usando solo informacion <= t
    for col in ROLLING_SOURCE_COLUMNS:
        for window in ROLLING_WINDOWS:
            working[f"{col}_roll_mean_{window}"] = grouped[col].transform(
                lambda series, w=window: series.rolling(window=w, min_periods=w).mean()
            )

    working["pressure_roll_mean_7"] = grouped["surface_pressure_hpa"].transform(
        lambda series: series.rolling(window=7, min_periods=3).mean()
    )
    working["temp_max_roll_std_7"] = grouped["temp_max"].transform(
        lambda series: series.rolling(window=7, min_periods=4).std()
    )
    roll_mean_14 = grouped["temp_max"].transform(
        lambda series: series.rolling(window=14, min_periods=7).mean()
    )
    working["temp_max_anomaly_14d"] = working["temp_max"] - roll_mean_14
    working["precip_sum_3d"] = grouped["precipitation_sum"].transform(
        lambda series: series.rolling(window=3, min_periods=3).sum()
    )
    working["precip_sum_7d"] = grouped["precipitation_sum"].transform(
        lambda series: series.rolling(window=7, min_periods=7).sum()
    )

    # Armonicos estacionales (primer y segundo orden)
    day_of_year = working["date_dt"].dt.day_of_year.astype(float)
    angle = 2.0 * math.pi * day_of_year / 365.25
    working["day_of_year_sin"] = np.sin(angle)
    working["day_of_year_cos"] = np.cos(angle)
    working["day_of_year_sin2"] = np.sin(2.0 * angle)
    working["day_of_year_cos2"] = np.cos(2.0 * angle)

    output_cols = ["date", *FEATURE_COLUMNS]
    # Exige no-nulos en variables basicas/lags; columnas atmosfericas opcionales
    # pueden imputarse en el Pipeline si vienen vacias en tests sinteticos minimos.
    required_cols = ["city", *BASIC_NUMERIC_FEATURE_COLUMNS]

    if include_targets:
        next_temp_max = grouped["temp_max"].shift(-1)
        next_temp_min = grouped["temp_min"].shift(-1)
        next_precip = grouped["precipitation_sum"].shift(-1)
        next_date = grouped["date_dt"].shift(-1)

        is_consecutive = (next_date - working["date_dt"]).dt.days == 1
        valid_next = (
            is_consecutive
            & next_temp_max.notna()
            & next_temp_min.notna()
            & next_precip.notna()
        )

        working[REG_TARGET_COL] = next_temp_max.where(valid_next)
        working[HEAT_TARGET_COL] = (
            (next_temp_max >= HEAT_THRESHOLD_C).astype(int).where(valid_next)
        )
        working[FROST_TARGET_COL] = (
            (next_temp_min <= FROST_THRESHOLD_C).astype(int).where(valid_next)
        )
        working[RAIN_TARGET_COL] = (
            (next_precip >= HEAVY_RAIN_MM).astype(int).where(valid_next)
        )
        extreme_flags = is_extreme_event(next_temp_max, next_temp_min, next_precip)
        working[CLF_TARGET_COL] = extreme_flags.where(valid_next)

        output_cols.extend(target_cols)
        required_cols.extend(target_cols)

    cleaned = working.dropna(subset=required_cols).copy()
    if include_targets and not cleaned.empty:
        for int_target in (
            CLF_TARGET_COL,
            HEAT_TARGET_COL,
            FROST_TARGET_COL,
            RAIN_TARGET_COL,
        ):
            cleaned[int_target] = cleaned[int_target].astype(int)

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
        "Dataset ML generado (%s): filas_crudas=%d, filas_ml=%d, features=%d, "
        "tasa_extremos=%.2f%% -> %s",
        source.name,
        len(raw_df),
        len(ml_df),
        len(FEATURE_COLUMNS),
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
    """Parser CLI para generacion de variables atmosfericas y targets."""
    parser = argparse.ArgumentParser(
        prog="python -m clima_ml.features",
        description="Construye dataset_ml.csv con variables atmosfericas sin fuga.",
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
        f"Features: {len(FEATURE_COLUMNS)} | Tasa extremos: {result.extreme_rate:.2%}"
    )
    print(result.output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
