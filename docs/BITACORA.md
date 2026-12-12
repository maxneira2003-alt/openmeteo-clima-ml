# Bitácora del proyecto (`BITACORA.md`)

## 2026-12-12 – Construcción completa del Proyecto Nivel 2 (`openmeteo-clima-ml`)

### Lo implementado
1. **Entorno y repositorio:** creación de `maxneira2003-alt/openmeteo-clima-ml` en GitHub, entorno `.venv` con Python 3.14 y dependencias congeladas en `requirements.txt`, más `.venv/Lib/site-packages/clima_ml.pth`.
2. **Ingesta (`src/clima_ml/config.py`, `extract.py`):** soporte para 4 ciudades chilenas (`antofagasta`, `santiago`, `temuco`, `punta_arenas`) sobre Open-Meteo Archive API (3 años) y Forecast API (últimos 14 días para inferencia).
3. **Ingeniería de variables (`src/clima_ml/features.py`):** rezagos (`1, 2, 3, 7`), promedios móviles (`3, 7`), estacionalidad `sin/cos`, validación de días calendario consecutivos y targets `D+1` sin fuga de datos.
4. **Entrenamiento y evaluación (`src/clima_ml/train.py`):** split cronológico 80/20, comparación contra baseline de persistencia para regresión (`Ridge`, `HistGradientBoostingRegressor`) y clasificación (`LogisticRegression`, `HistGradientBoostingClassifier`), exportación de `.joblib` y `models/metrics.json`.
5. **Inferencia y App Web (`src/clima_ml/predict.py`, `app.py`, `run_app.py`):** predicción en vivo por CLI y dashboard interactivo en Streamlit con gráfico de 30 días + mañana y sección de transparencia del modelo.
6. **Pruebas offline (`tests/`):** 18 pruebas unitarias 100 % offline cubriendo extracción, ausencia de fuga de datos, split cronológico estricto e inferencia.

### Resultados reales obtenidos
- **Datos descargados:** 4.384 registros diarios (`2023-12-11` a `2026-12-10`) -> **4.352** filas ML (`7.12 %` eventos extremos).
- **Split cronológico:** Train `3.480` filas (`2023-12-18` a `2026-05-05`) | Test `872` filas (`2026-05-06` a `2026-12-09`).
- **Regresión ganador:** `ridge` (`MAE = 1.6722 °C`, `RMSE = 2.2383 °C` vs Baseline `RMSE = 2.4869 °C`).
- **Clasificación ganador:** `hist_gradient_boosting` (`F1 = 0.4016`, `Recall = 0.6125`, `ROC-AUC = 0.8531` vs Baseline `ROC-AUC = 0.7448`).
- **Predicciones reales (`2026-12-12 -> 2026-12-13`):**
  - **Santiago:** `24.5 °C` · Prob. extremo `2.4 %` · Estado `Normal`.
  - **Temuco:** `19.8 °C` · Prob. extremo `4.2 %` · Estado `Normal`.
- **Calidad:** `ruff check .` limpio, `pytest -v` con `18 passed` (0 advertencias) y verificación visual en vivo de `app.py` sin errores.

---

## 2026-12-12 – Mejora mayor: Motor ML MOS (4 iteraciones + CQR) y rediseño `ClimaLab Chile`

### Iteraciones y mejoras aplicadas
1. **Variables atmosféricas (15 variables Open-Meteo → 58 features sin fuga):** presión superficial, tendencias barométricas (`1d/3d`), punto de rocío, depresión del punto de rocío, humedad, nubosidad, radiación solar, ET0, ráfagas, dirección de viento (`sin/cos`), anomalía térmica `14d`, volatilidad `7d` y armónicos estacionales.
2. **Regresión Ensemble MOS + CQR (`P10–P90`):** `ensemble_mos` bajó `RMSE` de `2.487 °C` (baseline) y `2.238 °C` (v1) a **`2.136 °C`** (`MAE = 1.595 °C`, `R² = 0.892`). La calibración conformal CQR corrigió la cobertura `P10–P90` de `71.4 %` a **`78.7 %`**.
3. **Clasificación + Umbral OOF (`TimeSeriesSplit`) + Amenazas individuales:** `extra_trees_optimizado` (umbral `0.22` vía OOF sin tocar Test) alcanzó **`F1 = 0.543`**, **`ROC-AUC = 0.9009`**, **`PR-AUC = 0.5825`** y **`Brier = 0.0578`**, superando al baseline en todas las métricas.
4. **Nueva interfaz `ClimaLab Chile` (tema luminoso atmosférico + Plotly):**
   - Pestaña **Clima y Pronóstico:** hero atmosférico con banda `P10–P90`, 5 tarjetas sinópticas, gauge de riesgo + desglose por amenaza, mapa nacional de las 4 estaciones, meteograma multivariable (14/30/60d) y simulador *What-If* en vivo.
   - Pestaña **Motor ML y Diagnóstico:** evolución de las 4 iteraciones, split cronológico, *Permutation Importance*, residuales, validación de bandas `P10–P90`, curvas ROC/PR/calibración y matriz de confusión interactiva por umbral.
5. **Verificación final:** `ruff check .` limpio, `19 passed` en `pytest -v` (0 advertencias) y verificación visual interactiva en vivo de ambas pestañas sin errores.
