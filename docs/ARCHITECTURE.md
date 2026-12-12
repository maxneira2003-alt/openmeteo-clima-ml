# Arquitectura ML (`openmeteo-clima-ml`)

## 1. Diseño por capas

El proyecto desacopla ingesta, ingeniería de variables, entrenamiento, inferencia y capa web para garantizar reproducibilidad y cero *training-serving skew* (la inferencia en vivo usa exactamente la misma función `build_feature_frame(..., include_targets=False)` que el entrenamiento):

1. **`config.py`:** rutas centrales, coordenadas de 4 ciudades chilenas (`antofagasta`, `santiago`, `temuco`, `punta_arenas`), zona horaria `America/Santiago`, URLs de Open-Meteo, umbrales de eventos extremos y definición canónica de `FEATURE_COLUMNS`.
2. **`extract.py`:** descarga 3 años de historia diaria desde `archive-api.open-meteo.com` en un JSON trazable en `data/raw/`, y expone `fetch_city_recent` contra `api.open-meteo.com/v1/forecast` (`past_days=14`, `forecast_days=1`) para inferencia.
3. **`features.py`:** construye `data/processed/dataset_ml.csv` ordenando estrictamente por `(city, date)` y calculando todas las transformaciones por ciudad.
4. **`train.py`:** realiza una división cronológica estricta por fecha única (80 % pasado / 20 % futuro), compara baselines de persistencia contra `Pipeline` + `ColumnTransformer` de `scikit-learn` y serializa los ganadores en `models/`.
5. **`predict.py`:** carga `reg_model.joblib` y `clf_model.joblib`, obtiene los últimos días reales de la ciudad seleccionada, construye el vector de features del día de referencia `t` y entrega predicción `D+1` y nivel de alerta (`Normal`, `Precaución`, `Alerta`).
6. **`app.py` + `run_app.py`:** interfaz interactiva en Streamlit con gráfico de los últimos 30 días + punto predicho para mañana y panel de transparencia con `models/metrics.json`.

## 2. Ingeniería de variables sin fuga de datos

Todas las variables de entrada del día `t` utilizan **exclusivamente** información disponible hasta el día `t` dentro de la misma ciudad:

- **Variables del día `t`:** `temp_max`, `temp_min`, `temp_range` (`temp_max - temp_min`), `precipitation_sum`, `wind_speed_max`.
- **Rezagos (`shift(k)` por ciudad, `k ∈ {1, 2, 3, 7}`):** `temp_max_lag_*`, `temp_min_lag_*`, `precipitation_sum_lag_*`.
- **Promedios móviles (`rolling(w)` por ciudad, `w ∈ {3, 7}`):** `temp_max_roll_mean_*`, `precipitation_sum_roll_mean_*`.
- **Estacionalidad cíclica:** `day_of_year_sin`, `day_of_year_cos`.
- **Categórica:** `city` (codificada con `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` dentro del `Pipeline`).

## 3. Definición de objetivos (`t+1`) y reglas de alerta

- **`target_temp_max_next_day`:** `temp_max` del día calendario `t+1` (validando que `(next_date - date) == 1 día` para evitar saltos por días faltantes).
- **`target_extreme_next_day`:** `1` si el día `t+1` cumple al menos una condición:
  - Ola de calor: `temp_max >= 33.0 °C`
  - Helada: `temp_min <= 0.0 °C`
  - Lluvia fuerte: `precipitation_sum >= 20.0 mm`
- **Semáforo en inferencia (`classify_alert_level`):**
  - `Alerta`: `prob >= threshold` (por defecto `0.50`).
  - `Precaución`: `prob >= max(threshold * 0.65, 0.25)`.
  - `Normal`: por debajo del nivel de precaución.

## 4. Validación cronológica y preprocesamiento

- `chronological_split` divide sobre el listado ordenado de fechas únicas (`max(train_date) < min(test_date)`), impidiendo mezclar ciudades del mismo día entre entrenamiento y prueba.
- Todo el preprocesamiento (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) vive dentro del `Pipeline` de `scikit-learn` ajustado únicamente sobre `train`, evitando fuga de estadísticas desde `test`.
