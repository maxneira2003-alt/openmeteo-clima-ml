# openmeteo-clima-ml

Proyecto de **Machine Learning reproducible en Python** que consume datos climáticos diarios desde la API pública de **Open-Meteo** para 4 ciudades chilenas con climas contrastantes (**Antofagasta**, **Santiago**, **Temuco** y **Punta Arenas**), construye variables temporales sin fuga de datos (*data leakage*), entrena y evalúa modelos con validación estrictamente cronológica y expone predicciones en vivo en una aplicación web con **Streamlit**.

> **Stack principal:** Python 3 · Requests · Pandas · NumPy · scikit-learn · Joblib · Matplotlib (`Agg`) · Streamlit · Pytest · Ruff

---

## Problema que resuelve

A partir del historial climático disponible hasta el día `t` en una ciudad de Chile, el sistema predice dos objetivos para el día siguiente (`D+1`):

1. **Regresión (`target_temp_max_next_day`):** temperatura máxima esperada mañana (°C).
2. **Clasificación (`target_extreme_next_day`):** probabilidad de que mañana ocurra un **evento climático extremo**, definido por al menos una de estas reglas:
   - **Ola de calor:** `temp_max >= 33.0 °C`
   - **Helada:** `temp_min <= 0.0 °C`
   - **Lluvia fuerte:** `precipitation_sum >= 20.0 mm`

---

## Arquitectura del flujo ML

```mermaid
flowchart LR
    A["Open-Meteo Archive API"] --> B["extract.py"]
    B --> C["data/raw/*.json"]
    C --> D["features.py (lags + rolling sin fuga)"]
    D --> E["data/processed/dataset_ml.csv"]
    E --> F["train.py (split cronológico 80/20)"]
    F --> G["models/reg_model.joblib + clf_model.joblib + metrics.json"]
    G --> H["predict.py + Open-Meteo Forecast API"]
    H --> I["app.py / run_app.py (Streamlit)"]
```

| Módulo | Responsabilidad principal | Salida |
| --- | --- | --- |
| `src/clima_ml/config.py` | Rutas, coordenadas de las 4 ciudades, URLs de Open-Meteo, lista de features y umbrales extremos. | Configuración global |
| `src/clima_ml/extract.py` | Descarga histórica de 3 años (`archive`) y últimos 14 días reales (`forecast`) con manejo de errores/timeouts. | `data/raw/*.json` |
| `src/clima_ml/features.py` | Rezagos (`1, 2, 3, 7` días), medias móviles (`3, 7` días), estacionalidad `sin/cos` y targets `D+1` por ciudad sin fuga. | `data/processed/dataset_ml.csv` |
| `src/clima_ml/train.py` | División cronológica estricta (80 % pasado / 20 % futuro), comparación baseline vs `Pipeline` de `scikit-learn`. | `models/*.joblib` + `models/metrics.json` |
| `src/clima_ml/predict.py` | Inferencia D+1 combinando modelos entrenados y los últimos días reales de Open-Meteo. | Predicción + estado de alerta |
| `app.py` / `run_app.py` | Interfaz web interactiva en Streamlit (predicción, gráfico 30 días + mañana y transparencia de métricas). | App local (`http://localhost:8501`) |

---

## Estructura del proyecto

```text
openmeteo-clima-ml/
├── AGENTS.md
├── README.md
├── pytest.ini
├── requirements.txt
├── app.py
├── run_app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DECISIONS.md
│   └── BITACORA.md
├── models/
│   └── metrics.json
├── src/
│   └── clima_ml/
│       ├── __init__.py
│       ├── config.py
│       ├── extract.py
│       ├── features.py
│       ├── train.py
│       └── predict.py
└── tests/
    ├── conftest.py
    ├── test_extract.py
    ├── test_features.py
    ├── test_train.py
    └── test_predict.py
```

---

## Instalación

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

### Configuración en Spyder

1. Ve a **Herramientas > Preferencias > Intérprete de Python** (*Tools > Preferences > Python interpreter*).
2. Elige el intérprete de tu entorno virtual (`.venv\Scripts\python.exe` en Windows o `.venv/bin/python` en Linux/macOS).
3. Agrega la carpeta `src` en **Herramientas > Administrador de PYTHONPATH** (o crea `.venv/Lib/site-packages/clima_ml.pth` apuntando a `src`).
4. Abre una nueva consola IPython.

---

## Ejecución paso a paso

Con el entorno virtual activo (y `$env:PYTHONPATH = "src"` si no usas `.pth`):

```powershell
# 1. Descargar 3 años de historia diaria desde Open-Meteo (4 ciudades)
python -m clima_ml.extract

# 2. Construir dataset_ml.csv con variables temporales sin fuga de datos
python -m clima_ml.features

# 3. Entrenar y evaluar modelos con split cronológico 80/20
python -m clima_ml.train

# 4. Probar predicción en consola
python -m clima_ml.predict --city santiago
python -m clima_ml.predict --city temuco
```

### Levantar la aplicación interactiva en Streamlit

- **Recomendado (terminal o F5 en Spyder):**
  ```powershell
  python run_app.py
  ```
- **O directamente con Streamlit:**
  ```powershell
  streamlit run app.py
  ```

---

## Resultados de evaluación (split cronológico real)

Dataset: **4.352** registros diarios (`2023-12-18` a `2026-12-09`) · Train: **3.480** filas (`2023-12-18` a `2026-05-05`) · Test: **872** filas (`2026-05-06` a `2026-12-09`).

### Regresión — Temperatura máxima D+1 (`target_temp_max_next_day`)

| Modelo | MAE (°C) | RMSE (°C) | Estado |
| --- | ---: | ---: | --- |
| Baseline (persistencia: mañana = hoy) | 1.8250 | 2.4869 | Referencia |
| **`ridge`** | **1.6722** | **2.2383** | **Ganador (`reg_model.joblib`)** |
| `hist_gradient_boosting` | 1.7180 | 2.2604 | Candidato |

### Clasificación — Evento climático extremo D+1 (`target_extreme_next_day`)

| Modelo | F1 | Precision | Recall | ROC-AUC | Estado |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline (persistencia de hoy) | 0.5342 | 0.5309 | 0.5375 | 0.7448 | Referencia |
| `logistic_regression` (`balanced`) | 0.2857 | 0.1689 | 0.9250 | 0.7843 | Candidato |
| **`hist_gradient_boosting`** (`balanced`) | **0.4016** | **0.2988** | **0.6125** | **0.8531** | **Ganador (`clf_model.joblib`)** |

*Nota sobre desbalanceo:* solo el `6.6 %` de los días de entrenamiento y el `9.2 %` de prueba son extremos. `hist_gradient_boosting` logra un `ROC-AUC = 0.8531` muy superior al baseline (`0.7448`) y mayor `Recall` (`61.3 %`), mientras que el umbral de alerta puede calibrarse en vivo en `app.py` (slider `0.30`–`0.80`) según la tolerancia a falsas alarmas.

---

## Calidad de código y pruebas offline

Todas las pruebas bloquean el tráfico HTTP real en `tests/conftest.py` y verifican extracción con mocks, ausencia de fuga de datos temporal y entre ciudades, split cronológico estricto (`max(train_date) < min(test_date)`) e inferencia offline.

```powershell
ruff check .
ruff format --check .
pytest -v
```

### Exploración rápida en Spyder

```python
import json
import pandas as pd

df_ml = pd.read_csv("data/processed/dataset_ml.csv")
with open("models/metrics.json", encoding="utf-8") as f:
    metricas = json.load(f)

print(df_ml.shape)
print(df_ml["target_extreme_next_day"].value_counts(normalize=True))
```

---

## Fuente de datos

- [Open-Meteo Historical Weather & Forecast APIs](https://open-meteo.com/) (uso gratuito sin clave API).
