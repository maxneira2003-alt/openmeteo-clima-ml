# AGENTS.md

## 1. Contexto del proyecto
Proyecto de Machine Learning reproducible en Python (`openmeteo-clima-ml` / **ClimaLab Sudamérica**) que consume 15 variables climáticas diarias desde la API pública de Open-Meteo para 14 ciudades principales de Sudamérica, construye 58 variables físicas y temporales sin fuga de datos (*data leakage*), entrena y calibra modelos en 4 iteraciones con división estrictamente cronológica para predecir la temperatura máxima del día siguiente (`D+1`, con banda `P10–P90` vía CQR) y la probabilidad de evento climático extremo, y expone la inferencia y diagnósticos en una app interactiva en Streamlit + Plotly.

## 2. Convenciones de idioma y estilo
- Documentación, bitácora, interfaz de Streamlit, commits y Pull Requests en **español** (se permiten términos técnicos estándar en inglés).
- Código Python, nombres de archivos y columnas sin tildes ni `ñ`, manteniendo consistencia en todos los módulos.
- Linting y formato obligatorios con `ruff` (`ruff check .` y `ruff format --check .`).

## 3. Entorno y dependencias
- Python 3 en entorno virtual local (`.venv`).
- Dependencias declaradas en `requirements.txt` (`requests`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `plotly`, `streamlit`, `pytest`, `ruff`, `spyder-kernels`).
- Sin servicios pagos ni llaves de API.

## 4. Rol del agente
- **Antigravity (Agente único, bajo autorización del usuario):**
  - Diseña la arquitectura, mantiene `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`, `docs/BITACORA.md` y `README.md`.
  - Implementa código modular en `src/clima_ml/`, `app.py` y `run_app.py`.
  - Escribe pruebas 100 % offline en `tests/` verificando ausencia de fuga de datos y split cronológico estricto.
  - Valida con `ruff check .`, `ruff format --check .` y `pytest -v` antes de subir cambios a GitHub.

## 5. Flujo de Git y definición de terminado
- No subir `.venv/`, `data/raw/*`, `data/processed/*` ni binarios `models/*.joblib` (se versionan `models/metrics.json` y `models/diagnostics.json` como trazabilidad liviana de evaluación).
- Mensajes de commit claros en español con prefijo convencional (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Respetar la protección de `main` mediante ramas y Pull Requests tras el commit inicial.
- Una tarea se considera terminada cuando `ruff check .`, `ruff format --check .` y `pytest -v` pasan sin errores ni advertencias.
