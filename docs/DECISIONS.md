# Decisiones técnicas (`DECISIONS.md`)

## D-001: División estrictamente cronológica (prohibido split aleatorio)
- **Fecha:** 2026-12-12
- **Decisión:** Separar entrenamiento y evaluación por fecha de corte única (`Train-Fit` → `Validación estacional` → `Holdout Test` del 20 % más reciente), garantizando `max(train_date) < min(test_date)`.
- **Motivo:** En series temporales climáticas, un `train_test_split` aleatorio filtra patrones meteorológicos del día siguiente y produce métricas artificialmente optimistas.
- **Consecuencias:** La evaluación refleja el desempeño real al predecir meses futuros no vistos durante el entrenamiento.

## D-002: Baseline de persistencia en regresión y clasificación
- **Fecha:** 2026-12-12
- **Decisión:** Comparar todos los modelos contra un baseline simple de persistencia (`temp_max` de mañana = `temp_max` de hoy; evento extremo mañana = evento extremo hoy).
- **Motivo:** En meteorología a 24 horas la persistencia es una referencia fuerte y exigente; un modelo solo aporta valor si la supera en métricas relevantes.
- **Consecuencias:** Con 14 estaciones sudamericanas, `HistGradientBoostingRegressor` supera claramente al baseline (`RMSE 2.011 °C` vs `2.330 °C`) y `ExtraTreesClassifier` calibrado supera en `F1` (`0.452` vs `0.383`), `ROC-AUC` (`0.8869` vs `0.6672`), `PR-AUC` (`0.4448` vs `0.1915`) y `Brier` (`0.0520` vs `0.0898`).

## D-003: Manejo del desbalance de clases en eventos extremos y umbral OOF
- **Fecha:** 2026-12-12
- **Decisión:** Comparar probabilidades nativas de ensambles de árboles frente a `class_weight="balanced"`, optimizar el umbral de decisión (`0.22`) mediante validación `TimeSeriesSplit` out-of-fold sobre `train_full` (sin tocar Test) y exponer el umbral como control interactivo en `app.py`.
- **Motivo:** Los eventos extremos representan solo ~7–8 % de los días; usar umbral fijo `0.50` sacrifica `Recall` y usar `balanced` en regresión logística deteriora el `Brier Score`.
- **Consecuencias:** Se conserva excelente calibración probabilística (`Brier = 0.0520`) logrando a la vez un salto notable en `F1` (`0.4515`).

## D-004: Reutilización exacta de `build_feature_frame` entre entrenamiento e inferencia
- **Fecha:** 2026-12-12
- **Decisión:** Usar la misma función `build_feature_frame(..., include_targets=True/False)` para generar `dataset_ml.csv` y para construir la fila de inferencia en vivo desde Open-Meteo Forecast API.
- **Motivo:** Eliminar discrepancias de cálculo (*training-serving skew*) en lags, medias móviles o estacionalidad.
- **Consecuencias:** Cualquier mejora en features se refleja automáticamente en entrenamiento e inferencia.

## D-005: Empaquetado completo en `Pipeline` + `ColumnTransformer` (`joblib`)
- **Fecha:** 2026-12-12
- **Decisión:** Serializar preprocesamiento + estimador como un único `Pipeline` en `models/reg_model.joblib`, `models/clf_model.joblib`, cuantiles `P10/P90` y modelos por amenaza, usando `OneHotEncoder(sparse_output=False)`.
- **Motivo:** Evitar errores de columnas faltantes o escalado desalineado en inferencia y compatibilizar el mismo preprocesador con modelos lineales y árboles.
- **Consecuencias:** Inferencia robusta en una sola llamada `model.predict(X)` sin pasos manuales externos.

## D-006: Lanzador Python `run_app.py` junto con `app.py`
- **Fecha:** 2026-12-12
- **Decisión:** Mantener `streamlit run app.py` en la raíz y añadir `run_app.py` en modo `--server.headless true` con apertura automática del navegador y detección del `.venv`.
- **Motivo:** Evitar que Streamlit se bloquee en Windows/Spyder pidiendo correo de onboarding en la primera ejecución y facilitar el arranque con `F5` en Spyder.
- **Consecuencias:** Experiencia de arranque inmediata tanto desde terminal como desde Spyder.

## D-007: Enriquecimiento con 15 variables atmosféricas, selección MOS y CQR (`P10–P90`)
- **Fecha:** 2026-12-12
- **Decisión:** Incorporar presión superficial, tendencia barométrica, punto de rocío, humedad, nubosidad, radiación solar, ET0 y ráfagas; seleccionar el mejor modelo en validación cronológica y aplicar **Conformalized Quantile Regression (CQR)** para calibrar la banda `P10–P90`.
- **Motivo:** Los cuantiles sin calibrar tienden a quedar sub-dispersos fuera de muestra; CQR garantiza cobertura cercana al 80 % sin tocar el conjunto de prueba.
- **Consecuencias:** Cobertura empírica `80.28 %` en Test futuro y visualizaciones diagnósticas completas con `plotly` en `ClimaLab Sudamérica`.

## D-008: Red continental de 14 ciudades sudamericanas con consultas batch a Open-Meteo
- **Fecha:** 2026-12-12
- **Decisión:** Ampliar la red de estaciones a 14 capitales y polos climáticos de Sudamérica (10 países), pasar listas separadas por comas (`latitude`, `longitude`, `timezone`) para descarga batch con backoff ante `HTTP 429` y simplificar la Pestaña 1 retirando el simulador *What-If*.
- **Motivo:** 14 peticiones secuenciales disparaban límites de frecuencia (`HTTP 429`) y latencia elevada en la app; además, el análisis de la Pestaña 1 queda más limpio y enfocado en pronóstico real, riesgo y monitoreo continental.
- **Consecuencias:** Inferencia en vivo de las 14 estaciones en 1 sola llamada HTTP, 3.5× más datos históricos (`15.232` filas ML) y mejora global en `RMSE` (`2.011 °C`) y `R²` (`0.9024`).
