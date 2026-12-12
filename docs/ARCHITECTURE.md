# Arquitectura ML (`openmeteo-clima-ml`)

## 1. Diseño por capas (inspirado en MOS operativo)

1. **`config.py`:** centraliza rutas, estaciones chilenas (`antofagasta`, `santiago`, `temuco`, `punta_arenas`, incluyendo latitud, longitud y elevación), 15 variables diarias de Open-Meteo, 58 variables predictoras (`FEATURE_COLUMNS`) y umbrales de eventos extremos.
2. **`extract.py`:** consulta `archive-api.open-meteo.com` (3 años) y `api.open-meteo.com/v1/forecast` (`past_days=21`, `forecast_days=1`) validando estructura y alineación de series.
3. **`features.py`:** construye `dataset_ml.csv` por ciudad sin fuga de datos, reutilizando la misma función `build_feature_frame(..., include_targets=False)` en inferencia en vivo.
4. **`train.py`:** ejecuta **4 iteraciones** con división estrictamente cronológica (`Train-Fit` → `Validación estacional` → `Holdout Test`), entrena modelos de regresión, intervalos cuantílicos `P10–P90` con calibración conformal **CQR**, clasificador principal optimizado con `TimeSeriesSplit` OOF y clasificadores individuales por amenaza (`heat`, `frost`, `rain`), generando `models/*.joblib`, `models/metrics.json` y `models/diagnostics.json`.
5. **`predict.py`:** carga los artefactos entrenados, entrega predicción puntual + banda `P10–P90` + desglose por amenaza y expone `simulate_what_if` para análisis de sensibilidad interactivo.
6. **`ui_charts.py` + `app.py` + `run_app.py`:** interfaz web **ClimaLab Chile** con tema luminoso atmosférico y 2 pestañas especializadas (`Clima y Pronóstico` y `Motor ML y Diagnóstico`).

## 2. Variables físicas y temporales (58 features, cero fuga)

- **Condiciones del día `t`:** `temp_max`, `temp_min`, `temp_mean`, `apparent_temp_max`, `temp_range`, `precipitation_sum`, `precipitation_hours`, `wind_speed_max`, `wind_gusts_max`, `gust_factor`, `wind_dir_sin`, `wind_dir_cos`, `solar_radiation_mj`, `et0_mm`, `humidity_mean`, `dew_point_mean`, `dewpoint_depression` ($T_{mean} - T_{dew}$), `surface_pressure_hpa`, `cloud_cover_pct`.
- **Tendencias barométricas y térmicas (pasado `<= t`):** `pressure_diff_1d`, `pressure_diff_3d`, `temp_max_diff_1d`, `temp_min_diff_1d`, `humidity_diff_1d`.
- **Rezagos por ciudad:** lags `1, 2, 3, 7` de `temp_max`, `temp_min`, `precipitation_sum` y lags `1, 2` de `surface_pressure_hpa`, `dew_point_mean`, `solar_radiation_mj`.
- **Ventanas móviles y anomalía climática:** promedios `3d/7d`, volatilidad `temp_max_roll_std_7`, presión media `7d`, lluvias acumuladas `3d/7d` y `temp_max_anomaly_14d`.
- **Estacionalidad y topografía:** armónicos de 1.º y 2.º orden (`sin`, `cos`, `sin2`, `cos2`), `latitude`, `elevation_m` y `city`.

## 3. Reglas de eventos extremos (`D+1`)

Con validación explícita de días calendario consecutivos (`next_date - date == 1 día`):
- `target_heat_next_day`: `temp_max >= 33.0 °C`
- `target_frost_next_day`: `temp_min <= 0.0 °C`
- `target_rain_next_day`: `precipitation_sum >= 20.0 mm`
- `target_extreme_next_day`: `1` si se cumple cualquiera de las anteriores.
