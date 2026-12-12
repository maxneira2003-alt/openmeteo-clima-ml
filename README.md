# openmeteo-clima-ml — ClimaLab Sudamérica (MOS + ML)

Sistema reproducible de **Machine Learning meteorológico en Python** inspirado en prácticas operativas de **post-procesamiento MOS (*Model Output Statistics*)**, **regresión cuantílica conformalizada (CQR)** y **calibración probabilística**. Consume **15 variables atmosféricas diarias** desde la API pública de **Open-Meteo** para una red de **14 estaciones meteorológicas en 10 países de Sudamérica** (desde el trópico andino hasta el clima subpolar magallánico), construye **58 variables físicas sin fuga de datos**, entrena y calibra modelos en **4 iteraciones documentadas** con división estrictamente cronológica y expone pronósticos y diagnósticos en una aplicación web interactiva (**ClimaLab Sudamérica** en Streamlit + Plotly).

> **Stack principal:** Python 3 · Requests · Pandas · NumPy · scikit-learn · Joblib · Plotly · Streamlit · Matplotlib · Pytest · Ruff

---

## Qué predice el sistema (`D+1`)

1. **Pronóstico probabilístico de temperatura máxima (`target_temp_max_next_day`):**
   - Estimación puntual seleccionada en validación cronológica (`HistGradientBoostingRegressor`, comparada contra `Ridge`, `ExtraTreesRegressor`, `Ensemble MOS` y baseline de persistencia).
   - **Intervalo de confianza 80 % (`P10–P90`)** entrenado con pérdida cuantílica (`loss="quantile"`) y calibrado con **Conformalized Quantile Regression (CQR)** sobre validación estacional (`80.28 %` de cobertura empírica en Test futuro).
2. **Probabilidad calibrada de evento climático extremo (`target_extreme_next_day`) + desglose por amenaza:**
   - **Ola de calor:** `temp_max >= 33.0 °C`
   - **Helada:** `temp_min <= 0.0 °C`
   - **Lluvia fuerte:** `precipitation_sum >= 20.0 mm`
   - Clasificador principal (`ExtraTreesClassifier` con umbral óptimo `0.22` vía `TimeSeriesSplit` out-of-fold) + 3 clasificadores binarios independientes por amenaza.

---

## Red de estaciones meteorológicas (14 ciudades de Sudamérica)

Cobertura continental de **10 países** y **63° de latitud** (`10.5° N` a `53.2° S`), abarcando desde costas áridas hasta ciudades de alta montaña a más de `3.600 m s. n. m.`:

| Estación | País | Clave CLI | Latitud | Longitud | Elevación | Régimen climático |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Caracas** | Venezuela | `caracas` | `10.48°` | `-66.90°` | `900 m` | Tropical de sabana |
| **Bogotá** | Colombia | `bogota` | `4.71°` | `-74.07°` | `2.640 m` | Andino subtropical de altura |
| **Quito** | Ecuador | `quito` | `-0.18°` | `-78.47°` | `2.850 m` | Ecuatorial de montaña |
| **Lima** | Perú | `lima` | `-12.05°` | `-77.04°` | `154 m` | Árido costero |
| **La Paz** | Bolivia | `la_paz` | `-16.49°` | `-68.12°` | `3.640 m` | Altiplánico frío |
| **Brasilia** | Brasil | `brasilia` | `-15.80°` | `-47.89°` | `1.172 m` | Tropical de sabana |
| **São Paulo** | Brasil | `sao_paulo` | `-23.55°` | `-46.63°` | `760 m` | Subtropical húmedo |
| **Asunción** | Paraguay | `asuncion` | `-25.26°` | `-57.58°` | `43 m` | Subtropical cálido |
| **Antofagasta** | Chile | `antofagasta` | `-23.65°` | `-70.40°` | `40 m` | Desértico costero |
| **Santiago** | Chile | `santiago` | `-33.45°` | `-70.67°` | `570 m` | Mediterráneo semicontinental |
| **Buenos Aires** | Argentina | `buenos_aires` | `-34.60°` | `-58.38°` | `25 m` | Templado pampeano |
| **Montevideo** | Uruguay | `montevideo` | `-34.90°` | `-56.16°` | `43 m` | Templado oceánico |
| **Temuco** | Chile | `temuco` | `-38.74°` | `-72.59°` | `114 m` | Templado lluvioso |
| **Punta Arenas** | Chile | `punta_arenas` | `-53.16°` | `-70.92°` | `37 m` | Subpolar oceánico |

---

## Arquitectura por capas

```mermaid
flowchart LR
    A["Open-Meteo Archive API (14 estaciones · 15 variables)"] --> B["extract.py (batch multi-coordenada)"]
    B --> C["data/raw/*.json"]
    C --> D["features.py (58 variables físicas sin fuga)"]
    D --> E["data/processed/dataset_ml.csv"]
    E --> F["train.py (4 iteraciones MOS + CQR + OOF)"]
    F --> G["models/*.joblib + metrics.json + diagnostics.json"]
    G --> H["predict.py + Open-Meteo Forecast API (1 llamada batch)"]
    H --> I["app.py / run_app.py (ClimaLab Sudamérica — 2 vistas)"]
```

| Módulo | Responsabilidad principal | Salida |
| --- | --- | --- |
| `src/clima_ml/config.py` | Rutas centrales, catálogo de 14 estaciones sudamericanas (país, coordenadas, elevación, zona horaria), 15 variables Open-Meteo, 58 features y umbrales extremos. | Configuración global |
| `src/clima_ml/extract.py` | Descarga histórica de 3 años por lotes (Archive API) con reintento automático ante `HTTP 429` y consulta batch de últimos 21 días en 1 sola llamada (Forecast API). | `data/raw/*.json` |
| `src/clima_ml/features.py` | Ingeniería física sin fuga por ciudad: tendencias barométricas (`1d/3d`), depresión del punto de rocío, viento vectorial (`sin/cos`), radiación solar, ET0, anomalía 14d, volatilidad 7d, armónicos estacionales y targets `D+1` consecutivos. | `data/processed/dataset_ml.csv` |
| `src/clima_ml/train.py` | División cronológica estricta (`Train-Fit` → `Validación` → `Holdout Test`), 4 iteraciones comparadas contra baseline, CQR `P10–P90`, `TimeSeriesSplit` OOF, modelos por amenaza y diagnósticos. | `models/*.joblib`, `metrics.json`, `diagnostics.json` |
| `src/clima_ml/predict.py` | Inferencia `D+1` individual (`predict_city`) y continental en lote (`predict_all_cities`) con banda `P10–P90` y probabilidad por amenaza. | Diccionarios de pronóstico |
| `src/clima_ml/ui_charts.py` | 13 visualizaciones interactivas en Plotly (mapa de Sudamérica, gauge de riesgo, meteograma multivariable, curvas ROC/PR/Calibración, residuales y matriz de confusión). | Figuras Plotly testeables |
| `app.py` / `run_app.py` | **ClimaLab Sudamérica** (tema diurno atmosférico): Pestaña 1 **Clima y Pronóstico** y Pestaña 2 **Motor ML y Diagnóstico**. | App web (`http://localhost:8501`) |

---

## Evolución de las 4 iteraciones y resultados reales (Holdout Test futuro)

Dataset continental: **15.232** filas válidas (`14 ciudades × 3 años`, `2023-12-18` a `2026-12-09`) · Tasa de eventos extremos: `8.25 %` en entrenamiento y `7.27 %` en evaluación futura.

- **Train-Fit:** `7.910` filas (`2023-12-18` a `2025-07-04`)
- **Validación estacional (selección de modelo y calibración CQR):** `4.270` filas (`2025-07-05` a `2026-05-05`)
- **Holdout Test futuro (evaluación final ciega):** `3.052` filas (`2026-05-06` a `2026-12-09`)

| Etapa / Iteración | Features | MAE (°C) | RMSE (°C) | R² | F1 | ROC-AUC | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (persistencia: mañana = hoy) | — | 1.659 | 2.330 | 0.869 | 0.383 | 0.6672 | 0.1915 | 0.0898 |
| Iter. 1 — Base inicial (`Ridge` + `LogReg balanced`) | 24 | 1.538 | 2.103 | 0.893 | 0.250 | 0.7813 | 0.1732 | 0.2045 |
| Iter. 2 — Física atmosférica (presión, rocío, radiación) | 58 | 1.489 | 2.017 | 0.902 | 0.397 | 0.8814 | 0.4069 | 0.1041 |
| Iter. 3 — Selección MOS + Tuning + Cuantiles `P10–P90` | 58 | **1.468** | **2.011** | **0.902** | 0.175 | **0.8869** | **0.4448** | **0.0520** |
| **Iter. 4 — OOF `TimeSeriesSplit` + CQR + Umbral (`0.22`)** | **58** | **1.468** | **2.011** | **0.902** | **0.452** | **0.8869** | **0.4448** | **0.0520** |

### Hallazgos clave de la evaluación

- **Regresión (`HistGradientBoostingRegressor`):** reduce el error cuadrático (`RMSE`) en **13.7 %** respecto a persistencia (`2.011 °C` vs `2.330 °C`) y supera `R² = 0.902` sobre 14 regímenes climáticos distintos.
- **Incertidumbre calibrada (`P10–P90` con CQR):** alcanza **`80.28 %`** de cobertura empírica en Test futuro (objetivo teórico `80.0 %`), con un ancho medio de `4.81 °C` y margen conformal de `±0.257 °C` calculado exclusivamente sobre Validación.
- **Clasificación de eventos extremos (`ExtraTreesClassifier` + umbral OOF `0.22`):** supera al baseline en todas las métricas relevantes: **`F1 = 0.4515`** (+17.9 %), **`ROC-AUC = 0.8869`** (vs `0.6672`), **`PR-AUC = 0.4448`** (+132 % sobre baseline `0.1915`) y **`Brier Score = 0.0520`** (mejor calibración probabilística).

---

## Interfaz web interactiva (`ClimaLab Sudamérica`)

Diseño temático atmosférico (paleta diurna celeste/pizarra configurada en `.streamlit/config.toml`) con caché inteligente y actualización en vivo de las 14 estaciones en una única consulta batch a Open-Meteo, organizado en **2 pestañas especializadas**:

### 1. `🌤️ Clima y Pronóstico`
- **Banner sinóptico del pronóstico `D+1`:** temperatura máxima esperada, banda probabilística `P10–P90` (CQR), cambio esperado respecto a hoy y estado de alerta semántico (`Normal` / `Precaución` / `Alerta`).
- **Tarjetas meteorológicas observadas:** presión superficial y tendencia barométrica, humedad y punto de rocío, radiación solar y nubosidad, lluvia y ráfagas máximas.
- **Gauge interactivo de riesgo + desglose por amenaza:** compara la probabilidad global de evento extremo frente al umbral elegido y descompone el riesgo en *Ola de calor*, *Helada* y *Lluvia fuerte*.
- **Mapa interactivo de Sudamérica + tabla comparativa:** visualiza simultáneamente las 14 estaciones coloreadas por temperatura o nivel de alerta.
- **Meteograma sinóptico multivariable (14 / 30 / 60 días):** serie térmica `Tmax`/`Tmin` con cono `P10–P90` para mañana y selector de variable atmosférica secundaria (precipitación, presión, radiación, humedad o ráfagas).

### 2. `⚙️ Motor ML y Diagnóstico`
- **Resumen de calibración y desempeño en Test:** MAE, RMSE, cobertura CQR `P10–P90`, F1, ROC-AUC y Brier Score.
- **Evolución de las 4 iteraciones y benchmark de candidatos:** comparación visual de cómo cada iteración de ingeniería física, tuning y calibración OOF mejoró las métricas frente al baseline.
- **Arquitectura de datos y split cronológico:** línea de tiempo `Train-Fit / Validación / Test` verificando ausencia de fuga temporal y prevalencia de extremos por estación.
- **Importancia de variables (*Permutation Importance*):** top 15 predictores con mayor impacto en regresión y clasificación.
- **Diagnóstico de regresión:** gráfico *Real vs Predicho*, distribución de residuales por ciudad y verificación visual de cobertura `P10–P90` en los últimos 90 días de Test por estación.
- **Diagnóstico de clasificación e interacción por umbral:** curvas **ROC**, **Precision-Recall**, **Calibración probabilística** y control deslizante para recalcular en vivo la **Matriz de Confusión**, `F1`, `Precision` y `Recall` sobre Test.

---

## Instalación y ejecución rápida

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

### Ejecutar el pipeline completo de punta a punta

```powershell
# 1. Descargar 3 años de 15 variables diarias para las 14 estaciones (2 lotes HTTP)
python -m clima_ml.extract

# 2. Construir las 58 variables físicas y targets D+1 sin fuga de datos
python -m clima_ml.features

# 3. Entrenar las 4 iteraciones MOS + CQR + OOF y generar artefactos en models/
python -m clima_ml.train

# 4. Consultar predicción D+1 por consola para cualquier estación configurada
python -m clima_ml.predict --city santiago
python -m clima_ml.predict --city buenos_aires
python -m clima_ml.predict --city bogota
```

### Abrir la aplicación web (`ClimaLab Sudamérica`)

- **Desde terminal o presionando `F5` en Spyder:**
  ```powershell
  python run_app.py
  ```
- **O directamente con Streamlit:**
  ```powershell
  streamlit run app.py
  ```

### Inspección rápida en Spyder

Configura el intérprete de Spyder apuntando a `.venv/Scripts/python.exe` (Windows) o `.venv/bin/python` (Linux) y ejecuta:

```python
import json
import pandas as pd

df_ml = pd.read_csv("data/processed/dataset_ml.csv")
with open("models/metrics.json", encoding="utf-8") as f:
    metricas = json.load(f)

print(df_ml.shape)
print(
    df_ml.groupby("city")["target_extreme_next_day"].mean().sort_values(ascending=False)
)
print(metricas["regression"]["winner"], metricas["classification"]["winner"])
```

---

## Calidad de código y pruebas 100 % offline

La suite en `tests/` bloquea automáticamente todo tráfico de red real (`block_real_network`) y valida extracción batch, ausencia de cruce entre estaciones, ausencia de fuga de datos del futuro hacia el pasado, split estrictamente cronológico, inferencia sin internet y generación de los 13 gráficos Plotly:

```powershell
ruff check .
ruff format --check .
pytest -v
```

---

## Estructura del repositorio

```text
openmeteo-clima-ml/
├── .streamlit/config.toml        # Tema visual diurno atmosférico
├── app.py                        # Aplicación interactiva Streamlit (ClimaLab Sudamérica)
├── run_app.py                    # Lanzador directo (terminal y Spyder F5)
├── requirements.txt              # Dependencias reproducibles
├── pytest.ini                    # Configuración de rutas de prueba
├── AGENTS.md                     # Convenciones del proyecto
├── docs/
│   ├── ARCHITECTURE.md           # Arquitectura MOS, 58 features y reglas extremas
│   ├── DECISIONS.md              # Registro de decisiones técnicas (D-001 a D-008)
│   └── BITACORA.md               # Historial cronológico de iteraciones y métricas
├── models/
│   ├── metrics.json              # Métricas reproducibles de las 4 iteraciones (versionado)
│   └── diagnostics.json          # Diagnósticos de Test para la Pestaña 2 (versionado)
├── src/clima_ml/
│   ├── config.py
│   ├── extract.py
│   ├── features.py
│   ├── train.py
│   ├── predict.py
│   └── ui_charts.py
└── tests/
    ├── conftest.py
    ├── test_extract.py
    ├── test_features.py
    ├── test_train.py
    ├── test_predict.py
    └── test_ui_charts.py
```

---

## Fuente de datos y referencias metodológicas

- **Datos meteorológicos:** [Open-Meteo Historical Weather & Forecast APIs](https://open-meteo.com/) (acceso público sin llave de API).
- **Enfoque metodológico:** post-procesamiento estadístico **MOS** (*Model Output Statistics*, ECMWF/NOAA), **Conformalized Quantile Regression (CQR)** para calibración de intervalos `P10–P90`, validación cronológica estricta y optimización de umbral *out-of-fold* con `TimeSeriesSplit`.
