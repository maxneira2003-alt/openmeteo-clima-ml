"""Configuracion central, estaciones de Sudamerica y reglas de eventos extremos."""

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
REG_Q10_MODEL_PATH = MODELS_DIR / "reg_q10_model.joblib"
REG_Q90_MODEL_PATH = MODELS_DIR / "reg_q90_model.joblib"
CLF_MODEL_PATH = MODELS_DIR / "clf_model.joblib"
HAZARD_MODELS_PATH = MODELS_DIR / "hazard_models.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
DIAGNOSTICS_PATH = MODELS_DIR / "diagnostics.json"

OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_TIMEOUT = 30
DEFAULT_HISTORY_YEARS = 3
ARCHIVE_LAG_DAYS = 2
RECENT_PAST_DAYS = 21
DEFAULT_TZ = "America/Santiago"


@dataclass(frozen=True)
class CityConfig:
    """Metadatos geograficos, topograficos y climaticos de una estacion."""

    key: str
    display_name: str
    country: str
    latitude: float
    longitude: float
    elevation_m: float
    timezone: str
    climate_label: str


CITIES: dict[str, CityConfig] = {
    "caracas": CityConfig(
        key="caracas",
        display_name="Caracas",
        country="Venezuela",
        latitude=10.4806,
        longitude=-66.9036,
        elevation_m=900.0,
        timezone="America/Caracas",
        climate_label="Tropical de sabana",
    ),
    "bogota": CityConfig(
        key="bogota",
        display_name="Bogotá",
        country="Colombia",
        latitude=4.7110,
        longitude=-74.0721,
        elevation_m=2640.0,
        timezone="America/Bogota",
        climate_label="Andino subtropical de altura",
    ),
    "quito": CityConfig(
        key="quito",
        display_name="Quito",
        country="Ecuador",
        latitude=-0.1807,
        longitude=-78.4678,
        elevation_m=2850.0,
        timezone="America/Guayaquil",
        climate_label="Ecuatorial de montaña",
    ),
    "lima": CityConfig(
        key="lima",
        display_name="Lima",
        country="Perú",
        latitude=-12.0464,
        longitude=-77.0428,
        elevation_m=154.0,
        timezone="America/Lima",
        climate_label="Árido costero",
    ),
    "la_paz": CityConfig(
        key="la_paz",
        display_name="La Paz",
        country="Bolivia",
        latitude=-16.4897,
        longitude=-68.1193,
        elevation_m=3640.0,
        timezone="America/La_Paz",
        climate_label="Altiplánico frío",
    ),
    "brasilia": CityConfig(
        key="brasilia",
        display_name="Brasilia",
        country="Brasil",
        latitude=-15.7975,
        longitude=-47.8919,
        elevation_m=1172.0,
        timezone="America/Sao_Paulo",
        climate_label="Tropical de sabana",
    ),
    "sao_paulo": CityConfig(
        key="sao_paulo",
        display_name="São Paulo",
        country="Brasil",
        latitude=-23.5505,
        longitude=-46.6333,
        elevation_m=760.0,
        timezone="America/Sao_Paulo",
        climate_label="Subtropical húmedo",
    ),
    "asuncion": CityConfig(
        key="asuncion",
        display_name="Asunción",
        country="Paraguay",
        latitude=-25.2637,
        longitude=-57.5759,
        elevation_m=43.0,
        timezone="America/Asuncion",
        climate_label="Subtropical cálido",
    ),
    "antofagasta": CityConfig(
        key="antofagasta",
        display_name="Antofagasta",
        country="Chile",
        latitude=-23.6509,
        longitude=-70.3975,
        elevation_m=40.0,
        timezone="America/Santiago",
        climate_label="Desértico costero",
    ),
    "santiago": CityConfig(
        key="santiago",
        display_name="Santiago",
        country="Chile",
        latitude=-33.4489,
        longitude=-70.6693,
        elevation_m=570.0,
        timezone="America/Santiago",
        climate_label="Mediterráneo semicontinental",
    ),
    "buenos_aires": CityConfig(
        key="buenos_aires",
        display_name="Buenos Aires",
        country="Argentina",
        latitude=-34.6037,
        longitude=-58.3816,
        elevation_m=25.0,
        timezone="America/Argentina/Buenos_Aires",
        climate_label="Templado pampeano",
    ),
    "montevideo": CityConfig(
        key="montevideo",
        display_name="Montevideo",
        country="Uruguay",
        latitude=-34.9011,
        longitude=-56.1645,
        elevation_m=43.0,
        timezone="America/Montevideo",
        climate_label="Templado oceánico",
    ),
    "temuco": CityConfig(
        key="temuco",
        display_name="Temuco",
        country="Chile",
        latitude=-38.7359,
        longitude=-72.5904,
        elevation_m=114.0,
        timezone="America/Santiago",
        climate_label="Templado lluvioso",
    ),
    "punta_arenas": CityConfig(
        key="punta_arenas",
        display_name="Punta Arenas",
        country="Chile",
        latitude=-53.1638,
        longitude=-70.9171,
        elevation_m=37.0,
        timezone="America/Santiago",
        climate_label="Subpolar oceánico",
    ),
}

CORE_DAILY_API_VARIABLES: list[str] = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

ATMOSPHERIC_DAILY_API_VARIABLES: list[str] = [
    "temperature_2m_mean",
    "apparent_temperature_max",
    "precipitation_hours",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "surface_pressure_mean",
    "cloud_cover_mean",
]

DAILY_API_VARIABLES: list[str] = [
    *CORE_DAILY_API_VARIABLES,
    *ATMOSPHERIC_DAILY_API_VARIABLES,
]

API_TO_INTERNAL_COLUMN: dict[str, str] = {
    "temperature_2m_max": "temp_max",
    "temperature_2m_min": "temp_min",
    "temperature_2m_mean": "temp_mean",
    "apparent_temperature_max": "apparent_temp_max",
    "precipitation_sum": "precipitation_sum",
    "precipitation_hours": "precipitation_hours",
    "wind_speed_10m_max": "wind_speed_max",
    "wind_gusts_10m_max": "wind_gusts_max",
    "wind_direction_10m_dominant": "wind_direction_deg",
    "shortwave_radiation_sum": "solar_radiation_mj",
    "et0_fao_evapotranspiration": "et0_mm",
    "relative_humidity_2m_mean": "humidity_mean",
    "dew_point_2m_mean": "dew_point_mean",
    "surface_pressure_mean": "surface_pressure_hpa",
    "cloud_cover_mean": "cloud_cover_pct",
}

# Umbrales configurables de eventos climaticos extremos (dia t+1)
HEAT_THRESHOLD_C = 33.0
FROST_THRESHOLD_C = 0.0
HEAVY_RAIN_MM = 20.0

LAG_DAYS: list[int] = [1, 2, 3, 7]
LAG_SOURCE_COLUMNS: list[str] = ["temp_max", "temp_min", "precipitation_sum"]
SYNOPTIC_LAG_DAYS: list[int] = [1, 2]
SYNOPTIC_LAG_COLUMNS: list[str] = [
    "surface_pressure_hpa",
    "dew_point_mean",
    "solar_radiation_mj",
]
ROLLING_WINDOWS: list[int] = [3, 7]
ROLLING_SOURCE_COLUMNS: list[str] = ["temp_max", "precipitation_sum"]

# Conjunto basico (Iteracion 1) para comparativa experimental en Motor ML
BASIC_NUMERIC_FEATURE_COLUMNS: list[str] = [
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

# Conjunto completo con fisica atmosferica, tendencias sinopticas y anomalias
NUMERIC_FEATURE_COLUMNS: list[str] = [
    *BASIC_NUMERIC_FEATURE_COLUMNS,
    "temp_mean",
    "apparent_temp_max",
    "precipitation_hours",
    "wind_gusts_max",
    "gust_factor",
    "wind_dir_sin",
    "wind_dir_cos",
    "solar_radiation_mj",
    "et0_mm",
    "humidity_mean",
    "dew_point_mean",
    "dewpoint_depression",
    "surface_pressure_hpa",
    "cloud_cover_pct",
    "pressure_diff_1d",
    "pressure_diff_3d",
    "pressure_roll_mean_7",
    "temp_max_diff_1d",
    "temp_min_diff_1d",
    "humidity_diff_1d",
    "temp_max_roll_std_7",
    "temp_max_anomaly_14d",
    "precip_sum_3d",
    "precip_sum_7d",
    *[f"{col}_lag_{lag}" for col in SYNOPTIC_LAG_COLUMNS for lag in SYNOPTIC_LAG_DAYS],
    "day_of_year_sin2",
    "day_of_year_cos2",
    "latitude",
    "elevation_m",
]

CATEGORICAL_FEATURE_COLUMNS: list[str] = ["city"]
BASIC_FEATURE_COLUMNS: list[str] = [
    *CATEGORICAL_FEATURE_COLUMNS,
    *BASIC_NUMERIC_FEATURE_COLUMNS,
]
FEATURE_COLUMNS: list[str] = [
    *CATEGORICAL_FEATURE_COLUMNS,
    *NUMERIC_FEATURE_COLUMNS,
]

REG_TARGET_COL = "target_temp_max_next_day"
CLF_TARGET_COL = "target_extreme_next_day"
HEAT_TARGET_COL = "target_heat_next_day"
FROST_TARGET_COL = "target_frost_next_day"
RAIN_TARGET_COL = "target_rain_next_day"
HAZARD_TARGET_COLS: dict[str, str] = {
    "heat": HEAT_TARGET_COL,
    "frost": FROST_TARGET_COL,
    "rain": RAIN_TARGET_COL,
}
