# Bitácora del proyecto (`BITACORA.md`)

## 2026-12-12 – Construcción inicial del Proyecto Nivel 2 (`openmeteo-clima-ml`)

### Lo implementado
1. **Entorno y repositorio:** creación de `maxneira2003-alt/openmeteo-clima-ml` en GitHub, entorno `.venv` con Python 3.14 y dependencias congeladas en `requirements.txt`, más `.venv/Lib/site-packages/clima_ml.pth`.
2. **Ingesta inicial (`src/clima_ml/config.py`, `extract.py`):** soporte para 4 ciudades chilenas (`antofagasta`, `santiago`, `temuco`, `punta_arenas`) sobre Open-Meteo Archive API (3 años) y Forecast API.
3. **Ingeniería de variables (`src/clima_ml/features.py`):** rezagos (`1, 2, 3, 7`), promedios móviles (`3, 7`), estacionalidad `sin/cos`, validación de días calendario consecutivos y targets `D+1` sin fuga de datos.
4. **Entrenamiento y evaluación (`src/clima_ml/train.py`):** split cronológico 80/20, comparación contra baseline de persistencia y exportación de `.joblib` y `models/metrics.json`.
5. **Pruebas offline (`tests/`):** 18 pruebas unitarias 100 % offline cubriendo extracción, ausencia de fuga de datos, split cronológico estricto e inferencia.

### Resultados iniciales (4 ciudades · 24 features)
- **Dataset:** `4.352` filas ML (`7.12 %` extremos) · Regresión `ridge` (`RMSE = 2.2383 °C`) · Clasificación `hist_gradient_boosting` (`F1 = 0.4016`, `ROC-AUC = 0.8531`).

---

## 2026-12-12 – Mejora mayor: Motor ML MOS (4 iteraciones + CQR) y rediseño visual

### Iteraciones y mejoras aplicadas
1. **Variables atmosféricas (15 variables Open-Meteo → 58 features sin fuga):** presión superficial, tendencias barométricas (`1d/3d`), punto de rocío, depresión del punto de rocío, humedad, nubosidad, radiación solar, ET0, ráfagas, dirección de viento (`sin/cos`), anomalía térmica `14d`, volatilidad `7d` y armónicos estacionales.
2. **4 iteraciones documentadas + CQR (`P10–P90`) + OOF `TimeSeriesSplit`:** incorporación de modelos de cuantiles calibrados con CQR, clasificadores individuales por amenaza (`heat`, `frost`, `rain`) y diagnósticos en `models/diagnostics.json`.
3. **Nueva interfaz luminosa atmosférica con Plotly (`.streamlit/config.toml`):** separación en dos pestañas claras (`🌤️ Clima y Pronóstico` y `⚙️ Motor ML y Diagnóstico`).

---

## 2026-12-12 – Expansión continental a 14 ciudades de Sudamérica (`ClimaLab Sudamérica`)

### Cambios finales
1. **Cobertura de Sudamérica (14 estaciones en 10 países):** Caracas, Bogotá, Quito, Lima, La Paz, Brasilia, São Paulo, Asunción, Antofagasta, Santiago, Buenos Aires, Montevideo, Temuco y Punta Arenas, cada una con país, elevación y zona horaria local.
2. **Consultas batch nativas a Open-Meteo + reintento `HTTP 429`:** extracción histórica en 2 lotes HTTP (`batch_size=7`) e inferencia en vivo de las 14 estaciones en **1 sola llamada HTTP** (`fetch_cities_recent_batch` + `predict_all_cities`).
3. **Simplificación de Pestaña 1:** retiro del simulador interactivo *What-If* del código y la interfaz, priorizando mapa continental de Sudamérica, tabla de 14 estaciones, gauge de riesgo por amenaza y meteograma multivariable.

### Resultados reales consolidados (14 ciudades · 15.232 filas ML)
- **Split cronológico:** `Train-Fit` = `7.910` (`2023-12-18` a `2025-07-04`) | `Validación` = `4.270` (`2025-07-05` a `2026-05-05`) | `Holdout Test` = `3.052` (`2026-05-06` a `2026-12-09`).
- **Regresión ganador (`hist_gradient_boosting`):** `MAE = 1.4678 °C`, `RMSE = 2.0110 °C`, `R² = 0.9024` (vs Baseline `RMSE = 2.3302 °C`, `R² = 0.8690`).
- **Banda `P10–P90` (CQR):** cobertura empírica **`80.28 %`** en Test (objetivo `80 %`), ancho medio `4.81 °C`, margen conformal `±0.257 °C`.
- **Clasificación ganador (`extra_trees_optimizado`, umbral OOF `0.22`):** `F1 = 0.4515`, `Precision = 0.4246`, `Recall = 0.4820`, `ROC-AUC = 0.8869`, `PR-AUC = 0.4448`, `Brier = 0.0520` (superando al baseline en todas las métricas).
- **Calidad y publicación:** `ruff check .`, `ruff format --check .` y `pytest -v` (`19 passed`, 0 advertencias), verificación visual en navegador y publicación final en GitHub (`main` vía PR).
