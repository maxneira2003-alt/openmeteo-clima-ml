# Decisiones técnicas (`DECISIONS.md`)

## D-001: División estrictamente cronológica (prohibido split aleatorio)
- **Fecha:** 2026-12-12
- **Decisión:** Separar entrenamiento y evaluación por fecha de corte única (`80 %` pasado para train, `20 %` más reciente para test), garantizando `max(train_date) < min(test_date)`.
- **Motivo:** En series temporales climáticas, un `train_test_split` aleatorio filtra patrones meteorológicos del día siguiente y produce métricas artificialmente optimistas.
- **Consecuencias:** La evaluación refleja el desempeño real al predecir meses futuros no vistos durante el entrenamiento.

## D-002: Baseline de persistencia en regresión y clasificación
- **Fecha:** 2026-12-12
- **Decisión:** Comparar todos los modelos contra un baseline simple de persistencia (`temp_max` de mañana = `temp_max` de hoy; evento extremo mañana = evento extremo hoy).
- **Motivo:** En meteorología a 24 horas la persistencia es una referencia fuerte y exigente; un modelo solo aporta valor si la supera en métricas relevantes.
- **Consecuencias:** En regresión `Ridge` mejora claramente al baseline (`RMSE 2.238` vs `2.487`). En clasificación, el baseline tiene un `F1` competitivo (`0.534`), mientras `HistGradientBoostingClassifier` logra un `ROC-AUC` mucho mayor (`0.853` vs `0.745`), permitiendo ajustar el umbral de alerta según el riesgo deseado.

## D-003: Manejo del desbalance de clases en eventos extremos
- **Fecha:** 2026-12-12
- **Decisión:** Utilizar `class_weight="balanced"` en `LogisticRegression` y `HistGradientBoostingClassifier`, reportar `F1`, `Precision`, `Recall` y `ROC-AUC`, y exponer el umbral de alerta como slider interactivo (`0.30`–`0.80`) en `app.py`.
- **Motivo:** Los eventos extremos representan solo ~7 % de los días; la exactitud (*accuracy*) engañaría y el balanceo aumenta la sensibilidad (`Recall`) para no omitir alertas.
- **Consecuencias:** Con umbral fijo `0.50` la precisión es más baja que el baseline, pero el modelo ordena probabilidades con `ROC-AUC = 0.8531` y el usuario puede elevar o bajar el umbral según su caso de uso.

## D-004: Reutilización exacta de `build_feature_frame` entre entrenamiento e inferencia
- **Fecha:** 2026-12-12
- **Decisión:** Usar la misma función `build_feature_frame(..., include_targets=True/False)` para generar `dataset_ml.csv` y para construir la fila de inferencia en vivo desde Open-Meteo Forecast API.
- **Motivo:** Eliminar discrepancias de cálculo (*training-serving skew*) en lags, medias móviles o estacionalidad.
- **Consecuencias:** Cualquier mejora futura en features se refleja automáticamente en entrenamiento e inferencia.

## D-005: Empaquetado completo en `Pipeline` + `ColumnTransformer` (`joblib`)
- **Fecha:** 2026-12-12
- **Decisión:** Serializar preprocesamiento + estimador como un único `Pipeline` en `models/reg_model.joblib` y `models/clf_model.joblib`, usando `OneHotEncoder(sparse_output=False)`.
- **Motivo:** Evitar errores de columnas faltantes o escalado desalineado en inferencia y compatibilizar el mismo preprocesador con modelos lineales y `HistGradientBoosting`.
- **Consecuencias:** Inferencia robusta en una sola llamada `model.predict(X)` sin pasos manuales externos.

## D-006: Lanzador Python `run_app.py` junto con `app.py`
- **Fecha:** 2026-12-12
- **Decisión:** Mantener `streamlit run app.py` en la raíz y añadir `run_app.py` en modo `--server.headless true` con apertura automática del navegador y detección del `.venv`.
- **Motivo:** Evitar que Streamlit se bloquee en Windows/Spyder pidiendo correo de onboarding en la primera ejecución y facilitar el arranque con `F5` en Spyder.
- **Consecuencias:** Experiencia de arranque inmediata tanto desde terminal como desde Spyder.

## D-007: Enriquecimiento con 15 variables atmosféricas, Ensemble MOS y CQR (`P10–P90`)
- **Fecha:** 2026-12-12
- **Decisión:** Incorporar presión superficial, tendencia barométrica, punto de rocío, humedad, nubosidad, radiación solar, ET0 y ráfagas; usar `VotingRegressor` (`ensemble_mos`) para regresión, **Conformalized Quantile Regression (CQR)** sobre validación para calibrar la banda `P10–P90` y `TimeSeriesSplit` out-of-fold para optimizar el umbral de clasificación re-entrenando en 100 % de `train_full`.
- **Motivo:** En la primera iteración (24 features), `F1` quedó debajo del baseline y la cobertura `P10–P90` inicial (`71.4 %`) resultó sub-dispersa. Al replicar post-procesamiento MOS y CQR sin tocar Test, se superó al baseline en `RMSE` (`2.136` vs `2.487`), `F1` (`0.543` vs `0.534`), `ROC-AUC` (`0.9009` vs `0.7448`), `PR-AUC` (`0.5825` vs `0.3278`), `Brier` (`0.0578` vs `0.0860`) y cobertura `P10–P90` (`78.7 %`).
- **Consecuencias:** Se añade `plotly` a `requirements.txt` para ofrecer visualizaciones interactivas en `ClimaLab Chile` (tema luminoso atmosférico en `.streamlit/config.toml`) y `models/diagnostics.json` para alimentar la pestaña de diagnóstico del motor ML.
