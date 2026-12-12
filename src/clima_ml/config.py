"""Configuracion central, ciudades de Chile y reglas de eventos extremos."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

DATASET_ML_PATH = PROCESSED_DATA_DIR / "dataset_ml.csv"
REG_MODEL_PATH = MODELS_DIR / "reg_model.joblib"
CLF_MODEL_PATH = MODELS_DIR / "clf_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_TIMEOUT = 30
DEFAULT_HISTORY_YEARS = 3
ARCHIVE_LAG_DAYS = 2
RECENT_PAST_DAYS = 14
CHILE_TZ = "America/Santiago"


@dataclass(frozen=True)
class CityConfig:
    """Metadatos geograficos y climaticos de una ciudad monitoreada."""

    key: str
    display_name: str
    latitude: float
    longitude: float
    climate_label: str


CITIES: dict[str, CityConfig] = {
    "antofagasta": CityConfig(
        key="antofagasta",
        display_name="Antofagasta",
        latitude=-23.6509,
        longitude=-70.3975,
        climate_label="Desértico costero",
    ),
    "santiago": CityConfig(
        key="santiago",
        display_name="Santiago",
        latitude=-33.4489,
        longitude=-70.6693,
        climate_label="Mediterráneo semicontinental",
    ),
    "temuco": CityConfig(
        key="temuco",
        display_name="Temuco",
        latitude=-38.7359,
        longitude=-72.5904,
        climate_label="Templado lluvioso",
    ),
    "punta_arenas": CityConfig(
        key="punta_arenas",
        display_name="Punta Arenas",
        latitude=-53.1638,
        longitude=-70.9171,
        climate_label="Subpolar oceánico",
    ),
}

DAILY_API_VARIABLES: list[str] = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

# Umbrales configurables de eventos climaticos extremos (dia t+1)
HEAT_THRESHOLD_C = 33.0
FROST_THRESHOLD_C = 0.0
HEAVY_RAIN_MM = 20.0

LAG_DAYS: list[int] = [1, 2, 3, 7]
LAG_SOURCE_COLUMNS: list[str] = ["temp_max", "temp_min", "precipitation_sum"]
ROLLING_WINDOWS: list[int] = [3, 7]
ROLLING_SOURCE_COLUMNS: list[str] = ["temp_max", "precipitation_sum"]

NUMERIC_FEATURE_COLUMNS: list[str] = [
    "temp_max",
    "temp_min",
    "temp_range",
    "precipitation_sum",
    "wind_speed_max",
    *[f"{col}_lag_{lag}" for col in LAG_SOURCE_COLUMNS for lag in LAG_DAYS],
    *[
        f"{col}_roll_mean_{window}"
        for col in ROLLING_SOURCE_COLUMNS
        for window in ROLLING_WINDOWS
    ],
    "day_of_year_sin",
    "day_of_year_cos",
]
CATEGORICAL_FEATURE_COLUMNS: list[str] = ["city"]
FEATURE_COLUMNS: list[str] = [*CATEGORICAL_FEATURE_COLUMNS, *NUMERIC_FEATURE_COLUMNS]

REG_TARGET_COL = "target_temp_max_next_day"
CLF_TARGET_COL = "target_extreme_next_day"
