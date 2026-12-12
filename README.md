# openmeteo-clima-ml — ClimaLab Chile (MOS + ML)

Sistema reproducible de **Machine Learning meteorológico en Python** inspirado en prácticas operativas de **post-procesamiento MOS (Model Output Statistics)**, **regresión cuantílica conformalizada (CQR)** y **calibración probabilística**. Consume 15 variables atmosféricas diarias desde **Open-Meteo** para 4 estaciones chilenas (**Antofagasta**, **Santiago**, **Temuco** y **Punta Arenas**), construye **58 variables físicas sin fuga de datos**, entrena y calibra modelos en **4 iteraciones documentadas** con división estrictamente cronológica y expone resultados y diagnósticos en una aplicación web interactiva (**ClimaLab Chile** en Streamlit + Plotly).

> **Stack principal:** Python 3 · Requests · Pandas · NumPy · scikit-learn · Joblib · Plotly · Streamlit · Matplotlib · Pytest · Ruff

---

## Qué predice el sistema (D+1)

1. **Pronóstico probabilístico de temperatura máxima (`target_temp_max_next_day`):**
   - Estimación puntual mediante **Ensemble MOS** (`VotingRegressor`: `Ridge` + `HistGradientBoostingRegressor` + `ExtraTreesRegressor`).
   - **Intervalo de confianza 80 % (`P10–P90`)** entrenado con pérdida cuantílica (`loss="quantile"`) y calibrado con **Conformalized Quantile Regression (CQR)** sobre validación cronológica.
2. **Probabilidad calibrada de evento climático extremo (`target_extreme_next_day`) + desglose por amenaza:**
   - **Ola de calor:** `temp_max >= 33.0 °C`
   - **Helada:** `temp_min <= 0.0 °C`
   - **Lluvia fuerte:** `precipitation_sum >= 20.0 mm`

---

## Arquitectura por capas

```mermaid
flowchart LR
    A["Open-Meteo Archive API (15 variables)"] --> B["extract.py"]
    B --> C["data/raw/*.json"]
    C --> D["features.py (58 variables físicas sin fuga)"]
    D --> E["data/processed/dataset_ml.csv"]
    E --> F["train.py (4 iteraciones MOS + CQR + OOF)"]
    F --> G["models/*.joblib + metrics.json + diagnostics.json"]
    G --> H["predict.py + Open-Meteo Forecast API"]
    H --> I["app.py / run_app.py (ClimaLab Chile — 2 vistas interactivas)"]
```

| Módulo | Responsabilidad principal | Salida |
| --- | --- | --- |
| `src/clima_ml/config.py` | Rutas, estaciones chilenas (coordenadas y elevación), 15 variables Open-Meteo, 58 features y umbrales extremos. | Configuración global |
| `src/clima_ml/extract.py` | Descarga histórica (3 años, Archive API) y últimos 21 días reales (Forecast API) con manejo de errores/timeouts. | `data/raw/*.json` |
| `src/clima_ml/features.py` | Tendencias barométricas ($\Delta P$), depresión del punto de rocío, vectores de viento (`sin/cos`), anomalía térmica 14d, volatilidad 7d, armónicos estacionales y targets `D+1` sin fuga. | `data/processed/dataset_ml.csv` |
| `src/clima_ml/train.py` | Split cronológico estricto (`Train-Fit` / `Validación` / `Holdout Test`), 4 iteraciones comparadas contra baseline, CQR `P10–P90`, `TimeSeriesSplit` OOF y diagnósticos completos. | `models/*.joblib`, `metrics.json`, `diagnostics.json` |
| `src/clima_ml/predict.py` | Inferencia `D+1` con banda `P10–P90`, probabilidades por amenaza y simulador *What-If* en vivo. | Diccionario estructurado |
| `src/clima_ml/ui_charts.py` | 13 gráficos interactivos Plotly con paleta atmosférica diurna para ambas pestañas. | Figuras Plotly testeables |
| `app.py` / `run_app.py` | **ClimaLab Chile** (tema luminoso atmosférico): Pestaña 1 **Clima y Pronóstico** y Pestaña 2 **Motor ML y Diagnóstico**. | App web (`http://localhost:8501`) |

---

## Evolución de las 4 iteraciones de modelado (Holdout Test futuro)

Dataset: **4.352** días (`2023-12-18` a `2026-12-09`) · **Train-Fit:** 2.260 filas · **Validación estacional:** 1.220 filas · **Holdout Test futuro:** 872 filas (`2026-05-06` a `2026-12-09`).

| Etapa / Iteración | Features | MAE (°C) | RMSE (°C) | R² | F1 | ROC-AUC | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (persistencia: mañana = hoy) | — | 1.825 | 2.487 | 0.854 | 0.534 | 0.7448 | 0.3278 | 0.0860 |
| Iter. 1 — Base inicial (`Ridge` + `LogReg balanced`) | 24 | 1.672 | 2.238 | 0.882 | 0.286 | 0.7843 | 0.2327 | 0.2434 |
| Iter. 2 — Física atmosférica (presión, rocío, radiación) | 58 | 1.637 | 2.177 | 0.888 | 0.482 | 0.8665 | 0.5480 | 0.0808 |
| Iter. 3 — Ensemble MOS + Tuning + Cuantiles `P10–P90` | 58 | **1.595** | **2.136** | **0.892** | 0.330 | **0.9009** | **0.5825** | **0.0578** |
| **Iter. 4 — OOF `TimeSeriesSplit` + CQR + Umbral (`0.22`)** | **58** | **1.595** | **2.136** | **0.892** | **0.543** | **0.9009** | **0.5825** | **0.0578** |

- **Cobertura empírica del intervalo 80 % CQR (`P10–P90`) en Test:** **`78.7 %`** (ancho promedio `5.2 °C`, corregido desde `71.4 %` inicial mediante margen conformal CQR en validación).

---

## Interfaz web interactiva (`ClimaLab Chile`)

La aplicación cuenta con diseño temático atmosférico (paleta diurna celeste/pizarra configurada en `.streamlit/config.toml`) dividido en **2 vistas especializadas**:

1. **`🌤️ Clima y Pronóstico`:**
   - Banner meteorológico con temperatura predicha `D+1`, banda `P10–P90`, estado de alerta y 5 tarjetas sinópticas observadas (presión, humedad/rocío, radiación/nubes, lluvia/ráfagas).
   - **Gauge interactivo de riesgo** + **desglose por amenaza** (Ola de calor, Helada, Lluvia fuerte).
   - **Mapa nacional interactivo** comparando en vivo las 4 estaciones chilenas.
   - **Meteograma sinóptico multivariable** (14/30/60 días) con cono `P10–P90` y selector de variable atmosférica secundaria.
   - **Simulador interactivo *What-If*:** modifica temperatura, presión, lluvia y nubosidad de hoy para observar en vivo el impacto en `D+1`.
2. **`⚙️ Motor ML y Diagnóstico`:**
   - Evolución visual de las 4 iteraciones y benchmark completo de candidatos.
   - Línea de tiempo del split cronológico (`Train-Fit` / `Validación` / `Test`) y prevalencia por ciudad.
   - **Permutation Importance** (Regresión y Clasificación).
   - Diagnóstico de regresión (*Real vs Predicho*, *Residuales por estación* y validación visual de bandas `P10–P90` en los últimos 90 días de Test).
   - Curvas **ROC**, **Precision-Recall**, **Calibración** y **Simulador interactivo de umbral** con Matriz de Confusión recalculada en vivo sobre Test.

---

## Instalación y ejecución

### Windows (PowerShell)

```powershell
git clone https://github.com/maxneira2003-alt/openmeteo-clima-ml.git
cd openmeteo-clima-ml

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/maxneira2003-alt/openmeteo-clima-ml.git
cd openmeteo-clima-ml

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Entrenar y ejecutar

```powershell
python -m clima_ml.extract
python -m clima_ml.features
python -m clima_ml.train
python -m clima_ml.predict --city santiago
```

### Abrir la aplicación web (`ClimaLab Chile`)

- **Desde terminal o con F5 en Spyder:**
  ```powershell
  python run_app.py
  ```
- **O directamente con Streamlit:**
  ```powershell
  streamlit run app.py
  ```

### Calidad de código y pruebas offline

```powershell
ruff check .
ruff format --check .
pytest -v
```

---

## Fuente de datos y referencias metodológicas

- **Datos meteorológicos:** [Open-Meteo Historical Weather & Forecast APIs](https://open-meteo.com/).
- **Enfoque metodológico:** post-procesamiento estadístico **MOS** (ECMWF/NOAA), **Conformalized Quantile Regression (CQR)** para intervalos calibrados y validación temporal estricta sin fugas.
