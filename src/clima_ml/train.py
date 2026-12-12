"""Motor de entrenamiento iterativo, calibracion probabilistica y diagnostico ML."""

import argparse
import json
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clima_ml.config import (
    BASIC_FEATURE_COLUMNS,
    BASIC_NUMERIC_FEATURE_COLUMNS,
    CATEGORICAL_FEATURE_COLUMNS,
    CLF_MODEL_PATH,
    CLF_TARGET_COL,
    DATASET_ML_PATH,
    DIAGNOSTICS_PATH,
    FEATURE_COLUMNS,
    FROST_THRESHOLD_C,
    HAZARD_MODELS_PATH,
    HAZARD_TARGET_COLS,
    HEAT_THRESHOLD_C,
    HEAVY_RAIN_MM,
    METRICS_PATH,
    NUMERIC_FEATURE_COLUMNS,
    REG_MODEL_PATH,
    REG_Q10_MODEL_PATH,
    REG_Q90_MODEL_PATH,
    REG_TARGET_COL,
)
from clima_ml.features import is_extreme_event

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    """Resumen completo de modelos entrenados, metricas y diagnosticos."""

    reg_model_path: Path
    reg_q10_model_path: Path
    reg_q90_model_path: Path
    clf_model_path: Path
    hazard_models_path: Path
    metrics_path: Path
    diagnostics_path: Path
    metrics: dict[str, Any]
    diagnostics: dict[str, Any]


def chronological_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide el dataset de forma estrictamente cronologica (pasado vs futuro)."""
    if not (0.05 <= test_ratio <= 0.5):
        raise ValueError("test_ratio debe estar entre 0.05 y 0.50.")
    if "date" not in df.columns:
        raise ValueError("El dataset debe contener la columna 'date'.")

    ordered = df.sort_values(["date", "city"], kind="mergesort").reset_index(drop=True)
    unique_dates = sorted(ordered["date"].dropna().unique())
    if len(unique_dates) < 5:
        raise ValueError(
            "Se necesitan al menos 5 fechas distintas para realizar un split cronologico."
        )

    split_idx = int(len(unique_dates) * (1.0 - test_ratio))
    split_idx = max(1, min(split_idx, len(unique_dates) - 1))
    cutoff_date = unique_dates[split_idx]

    train_df = ordered.loc[ordered["date"] < cutoff_date].reset_index(drop=True)
    test_df = ordered.loc[ordered["date"] >= cutoff_date].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError("La division cronologica produjo un conjunto vacio.")
    if str(train_df["date"].max()) >= str(test_df["date"].min()):
        raise AssertionError("Fuga temporal detectada entre train y test.")

    return train_df, test_df


def build_preprocessor(
    numeric_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Construye el preprocesador compartido para numericas y ciudad."""
    selected_num = numeric_cols if numeric_cols is not None else NUMERIC_FEATURE_COLUMNS
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, selected_num),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURE_COLUMNS),
        ],
        remainder="drop",
    )


def _evaluate_regression(
    y_true: pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _evaluate_classification(
    y_true: pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series | None = None,
) -> dict[str, float | None]:
    roc_auc: float | None = None
    pr_auc: float | None = None
    brier: float | None = None

    if y_prob is not None:
        probs_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
        brier = round(float(brier_score_loss(y_true, probs_arr)), 4)
        if len(np.unique(y_true)) == 2:
            score_roc = float(roc_auc_score(y_true, probs_arr))
            score_pr = float(average_precision_score(y_true, probs_arr))
            if math.isfinite(score_roc):
                roc_auc = round(score_roc, 4)
            if math.isfinite(score_pr):
                pr_auc = round(score_pr, 4)

    return {
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
    }


def _extract_positive_proba(model: Any, x_data: pd.DataFrame) -> np.ndarray:
    """Extrae la probabilidad de la clase positiva (1) de forma segura."""
    proba = model.predict_proba(x_data)
    classes = list(model.classes_)
    if 1 in classes:
        return np.asarray(proba[:, classes.index(1)], dtype=float)
    return np.zeros(len(x_data), dtype=float)


def _optimize_threshold_on_val(
    y_val: pd.Series,
    probs_val: np.ndarray,
) -> float:
    """Optimiza el umbral maximizando F1 exclusivamente sobre validacion."""
    if len(np.unique(y_val)) < 2:
        return 0.50

    best_threshold = 0.50
    best_f1 = -1.0
    for threshold in np.arange(0.16, 0.76, 0.02):
        preds = (probs_val >= threshold).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(threshold, 2))
    return best_threshold


def _build_reg_candidates() -> dict[str, Any]:
    """Construye los candidatos de regresion (MOS lineal, GBDT, ExtraTrees y Ensemble)."""
    ridge = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", Ridge(alpha=25.0)),
        ]
    )
    hgbr = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_depth=4,
                    learning_rate=0.04,
                    max_iter=300,
                    min_samples_leaf=25,
                    l2_regularization=2.0,
                    random_state=42,
                ),
            ),
        ]
    )
    extra_trees = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=120,
                    max_depth=12,
                    min_samples_leaf=6,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    ensemble_mos = VotingRegressor(
        estimators=[
            (
                "ridge",
                Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        ("model", Ridge(alpha=25.0)),
                    ]
                ),
            ),
            (
                "hgbr",
                Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "model",
                            HistGradientBoostingRegressor(
                                max_depth=4,
                                learning_rate=0.04,
                                max_iter=300,
                                min_samples_leaf=25,
                                l2_regularization=2.0,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "et",
                Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "model",
                            ExtraTreesRegressor(
                                n_estimators=120,
                                max_depth=12,
                                min_samples_leaf=6,
                                random_state=42,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        weights=[0.45, 0.35, 0.20],
    )
    return {
        "ridge": ridge,
        "hist_gradient_boosting": hgbr,
        "extra_trees": extra_trees,
        "ensemble_mos": ensemble_mos,
    }


def _build_clf_candidates() -> dict[str, Any]:
    """Construye los candidatos de clasificacion (lineal, GBDT, ExtraTrees y Ensemble)."""
    logreg = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    hgbc = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.04,
                    max_iter=250,
                    min_samples_leaf=20,
                    l2_regularization=2.0,
                    random_state=42,
                ),
            ),
        ]
    )
    extra_trees = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=150,
                    max_depth=12,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    ensemble_mos = VotingClassifier(
        estimators=[
            (
                "logreg",
                Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "model",
                            LogisticRegression(
                                max_iter=1000,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "hgbc",
                Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "model",
                            HistGradientBoostingClassifier(
                                max_depth=4,
                                learning_rate=0.04,
                                max_iter=250,
                                min_samples_leaf=20,
                                l2_regularization=2.0,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "et",
                Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "model",
                            ExtraTreesClassifier(
                                n_estimators=150,
                                max_depth=12,
                                min_samples_leaf=5,
                                random_state=42,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        voting="soft",
        weights=[0.30, 0.45, 0.25],
    )
    return {
        "logistic_regression": logreg,
        "hist_gradient_boosting": hgbc,
        "extra_trees": extra_trees,
        "ensemble_mos": ensemble_mos,
    }


def _train_quantile_model(
    quantile: float,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=quantile,
                    max_depth=4,
                    learning_rate=0.04,
                    max_iter=250,
                    min_samples_leaf=25,
                    l2_regularization=2.0,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def _train_hazard_models(
    train_df: pd.DataFrame,
    x_train: pd.DataFrame,
) -> dict[str, Any]:
    """Entrena clasificadores especificos por amenaza (calor, helada, lluvia)."""
    models: dict[str, Any] = {}
    for hazard_key, col_name in HAZARD_TARGET_COLS.items():
        if col_name not in train_df.columns:
            continue
        y_hazard = train_df[col_name].astype(int)
        if len(np.unique(y_hazard)) < 2:
            continue
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        learning_rate=0.05,
                        max_iter=150,
                        min_samples_leaf=20,
                        l2_regularization=2.0,
                        random_state=42,
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_hazard)
        models[hazard_key] = pipe
    return models


def _compute_feature_importance(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    scoring: str,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Calcula Permutation Importance en test para explicabilidad transparente."""
    if len(x_test) < 10:
        return []
    if scoring == "roc_auc" and len(np.unique(y_test)) < 2:
        return []
    result = permutation_importance(
        model,
        x_test,
        y_test,
        scoring=scoring,
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    rows = [
        {
            "feature": col,
            "importance_mean": round(float(mean_val), 5),
            "importance_std": round(float(std_val), 5),
        }
        for col, mean_val, std_val in zip(
            x_test.columns,
            result.importances_mean,
            result.importances_std,
            strict=True,
        )
    ]
    rows.sort(key=lambda item: item["importance_mean"], reverse=True)
    return rows[:top_n]


def _downsample_curve(
    xs: np.ndarray, ys: np.ndarray, max_points: int = 80
) -> tuple[list[float], list[float]]:
    if len(xs) <= max_points:
        return [round(float(v), 4) for v in xs], [round(float(v), 4) for v in ys]
    idx = np.linspace(0, len(xs) - 1, max_points, dtype=int)
    return [round(float(xs[i]), 4) for i in idx], [round(float(ys[i]), 4) for i in idx]


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    test_ratio: float = 0.2,
    reg_model_path: str | Path = REG_MODEL_PATH,
    reg_q10_model_path: str | Path = REG_Q10_MODEL_PATH,
    reg_q90_model_path: str | Path = REG_Q90_MODEL_PATH,
    clf_model_path: str | Path = CLF_MODEL_PATH,
    hazard_models_path: str | Path = HAZARD_MODELS_PATH,
    metrics_path: str | Path = METRICS_PATH,
    diagnostics_path: str | Path = DIAGNOSTICS_PATH,
) -> TrainResult:
    """Ejecuta las 4 iteraciones de modelado MOS, calibra y guarda artefactos."""
    required = ["date", *FEATURE_COLUMNS, REG_TARGET_COL, CLF_TARGET_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el dataset ML: {missing}")

    train_full_df, test_df = chronological_split(df, test_ratio=test_ratio)
    # Validacion interna amplia (~35% de train_full) para cubrir ciclo estacional completo
    val_ratio = 0.35 if len(train_full_df["date"].unique()) >= 30 else 0.25
    train_fit_df, val_df = chronological_split(train_full_df, test_ratio=val_ratio)

    x_train_full = train_full_df[FEATURE_COLUMNS]
    y_train_full_reg = train_full_df[REG_TARGET_COL].astype(float)
    y_train_full_clf = train_full_df[CLF_TARGET_COL].astype(int)

    x_train_fit = train_fit_df[FEATURE_COLUMNS]
    y_train_fit_reg = train_fit_df[REG_TARGET_COL].astype(float)
    y_train_fit_clf = train_fit_df[CLF_TARGET_COL].astype(int)

    x_val = val_df[FEATURE_COLUMNS]
    y_val_reg = val_df[REG_TARGET_COL].astype(float)
    y_val_clf = val_df[CLF_TARGET_COL].astype(int)

    x_test = test_df[FEATURE_COLUMNS]
    y_test_reg = test_df[REG_TARGET_COL].astype(float)
    y_test_clf = test_df[CLF_TARGET_COL].astype(int)

    if len(np.unique(y_train_fit_clf)) < 2 or len(np.unique(y_train_full_clf)) < 2:
        raise ValueError(
            "El conjunto de entrenamiento necesita ambas clases (0 y 1) en target_extreme_next_day."
        )

    # --- Baselines de persistencia sobre Test ---
    reg_baseline_preds = x_test["temp_max"].to_numpy(dtype=float)
    reg_baseline_metrics = _evaluate_regression(y_test_reg, reg_baseline_preds)

    clf_baseline_pred = is_extreme_event(
        x_test["temp_max"],
        x_test["temp_min"],
        x_test["precipitation_sum"],
    )
    clf_baseline_metrics = _evaluate_classification(
        y_test_clf,
        clf_baseline_pred,
        y_prob=clf_baseline_pred.astype(float),
    )

    iterations_log: list[dict[str, Any]] = []

    # =========================================================================
    # ITERACION 1: Modelo base inicial (solo 24 variables basicas, umbral 0.50)
    # =========================================================================
    it1_reg = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(BASIC_NUMERIC_FEATURE_COLUMNS)),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    it1_reg.fit(train_full_df[BASIC_FEATURE_COLUMNS], y_train_full_reg)
    it1_reg_metrics = _evaluate_regression(
        y_test_reg, it1_reg.predict(test_df[BASIC_FEATURE_COLUMNS])
    )

    it1_clf = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(BASIC_NUMERIC_FEATURE_COLUMNS)),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    it1_clf.fit(train_full_df[BASIC_FEATURE_COLUMNS], y_train_full_clf)
    it1_clf_probs = _extract_positive_proba(it1_clf, test_df[BASIC_FEATURE_COLUMNS])
    it1_clf_metrics = _evaluate_classification(
        y_test_clf,
        (it1_clf_probs >= 0.50).astype(int),
        y_prob=it1_clf_probs,
    )
    iterations_log.append(
        {
            "iteration": 1,
            "name": "Iteración 1 — Base inicial (24 features)",
            "description": (
                "Variables básicas de temperatura, lluvia y viento con lags; "
                "Ridge + LogisticRegression balanceada (umbral fijo 0.50)."
            ),
            "feature_count": len(BASIC_FEATURE_COLUMNS),
            "regression": it1_reg_metrics,
            "classification": it1_clf_metrics,
        }
    )

    # =========================================================================
    # ITERACION 2: Fisica atmosferica (57 features sinopticas y termodinamicas)
    # =========================================================================
    it2_reg = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", Ridge(alpha=10.0)),
        ]
    )
    it2_reg.fit(x_train_full, y_train_full_reg)
    it2_reg_metrics = _evaluate_regression(y_test_reg, it2_reg.predict(x_test))

    it2_clf = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=5,
                    learning_rate=0.05,
                    max_iter=200,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    it2_clf.fit(x_train_full, y_train_full_clf)
    it2_clf_probs = _extract_positive_proba(it2_clf, x_test)
    it2_clf_metrics = _evaluate_classification(
        y_test_clf,
        (it2_clf_probs >= 0.50).astype(int),
        y_prob=it2_clf_probs,
    )
    iterations_log.append(
        {
            "iteration": 2,
            "name": f"Iteración 2 — Física atmosférica ({len(FEATURE_COLUMNS)} features)",
            "description": (
                "Incorpora presión superficial, tendencia barométrica, punto de rocío, "
                "humedad, nubosidad, radiación solar, ET0, ráfagas y anomalía 14d."
            ),
            "feature_count": len(FEATURE_COLUMNS),
            "regression": it2_reg_metrics,
            "classification": it2_clf_metrics,
        }
    )

    # =========================================================================
    # ITERACION 3: Seleccion y tuning MOS + Ensemble + Intervalos P10/P90
    # =========================================================================
    reg_candidates = _build_reg_candidates()
    reg_val_scores: dict[str, dict[str, float]] = {}
    reg_test_results: dict[str, dict[str, float]] = {}
    fitted_reg_full: dict[str, Any] = {}

    for name, candidate in reg_candidates.items():
        candidate.fit(x_train_fit, y_train_fit_reg)
        reg_val_scores[name] = _evaluate_regression(y_val_reg, candidate.predict(x_val))

    reg_winner = min(
        reg_val_scores,
        key=lambda name: (reg_val_scores[name]["rmse"], reg_val_scores[name]["mae"]),
    )

    # Re-entrena candidatos en train_full para comparativa justa en Test
    for name, candidate in _build_reg_candidates().items():
        candidate.fit(x_train_full, y_train_full_reg)
        reg_test_results[name] = _evaluate_regression(
            y_test_reg, candidate.predict(x_test)
        )
        fitted_reg_full[name] = candidate

    best_reg_model = fitted_reg_full[reg_winner]

    # Calibracion Conformal de Cuantiles (CQR) sobre validacion cronologica (sin tocar Test)
    val_q10_model = _train_quantile_model(0.10, x_train_fit, y_train_fit_reg)
    val_q90_model = _train_quantile_model(0.90, x_train_fit, y_train_fit_reg)
    val_q10_pred = val_q10_model.predict(x_val)
    val_q90_pred = val_q90_model.predict(x_val)
    conformity_scores = np.maximum(
        val_q10_pred - y_val_reg.to_numpy(dtype=float),
        y_val_reg.to_numpy(dtype=float) - val_q90_pred,
    )
    cqr_margin_c = round(max(0.0, float(np.quantile(conformity_scores, 0.80))), 3)

    reg_q10_model = _train_quantile_model(0.10, x_train_full, y_train_full_reg)
    reg_q90_model = _train_quantile_model(0.90, x_train_full, y_train_full_reg)

    y_pred_reg_test = best_reg_model.predict(x_test)
    y_q10_test = reg_q10_model.predict(x_test) - cqr_margin_c
    y_q90_test = reg_q90_model.predict(x_test) + cqr_margin_c
    # Garantiza orden monotono q10 <= pred <= q90
    y_q10_clean = np.minimum(y_q10_test, y_pred_reg_test)
    y_q90_clean = np.maximum(y_q90_test, y_pred_reg_test)
    interval_coverage = float(
        ((y_test_reg >= y_q10_clean) & (y_test_reg <= y_q90_clean)).mean()
    )
    interval_avg_width = float(np.mean(y_q90_clean - y_q10_clean))

    # Seleccion de clasificador por PR-AUC / ROC-AUC en validacion (sin tocar Test)
    clf_candidates_val = _build_clf_candidates()
    clf_val_scores: dict[str, dict[str, float | None]] = {}
    fitted_clf_val: dict[str, Any] = {}

    for name, candidate in clf_candidates_val.items():
        candidate.fit(x_train_fit, y_train_fit_clf)
        val_probs = _extract_positive_proba(candidate, x_val)
        clf_val_scores[name] = _evaluate_classification(
            y_val_clf,
            (val_probs >= 0.50).astype(int),
            y_prob=val_probs,
        )
        fitted_clf_val[name] = candidate

    clf_winner = max(
        clf_val_scores,
        key=lambda name: (
            clf_val_scores[name]["pr_auc"] or 0.0,
            clf_val_scores[name]["roc_auc"] or 0.0,
        ),
    )

    clf_test_results: dict[str, dict[str, float | None]] = {}
    for name, candidate in _build_clf_candidates().items():
        candidate.fit(x_train_full, y_train_full_clf)
        test_probs = _extract_positive_proba(candidate, x_test)
        clf_test_results[name] = _evaluate_classification(
            y_test_clf,
            (test_probs >= 0.50).astype(int),
            y_prob=test_probs,
        )

    iterations_log.append(
        {
            "iteration": 3,
            "name": "Iteración 3 — Ensemble MOS + Tuning + Cuantiles P10/P90",
            "description": (
                f"Selección en validación cronológica: regresión={reg_winner}, "
                f"clasificación={clf_winner} (probabilidades nativas, umbral 0.50) "
                "e intervalos cuantílicos P10–P90."
            ),
            "feature_count": len(FEATURE_COLUMNS),
            "regression": reg_test_results[reg_winner],
            "classification": clf_test_results[clf_winner],
        }
    )

    # =========================================================================
    # ITERACION 4: Re-entrenamiento en 100% train_full + Calibracion temporal OOF
    # =========================================================================
    final_base_clf = _build_clf_candidates()[clf_winner]
    final_base_clf.fit(x_train_full, y_train_full_clf)

    # Genera probabilidades out-of-fold cronologicas (sin fuga) para umbral y calibracion
    n_splits = 4 if len(train_full_df) >= 200 else 2
    tscv = TimeSeriesSplit(n_splits=n_splits)
    oof_probs: list[float] = []
    oof_targets: list[int] = []
    for fold_tr, fold_va in tscv.split(x_train_full):
        y_fold_tr = y_train_full_clf.iloc[fold_tr]
        if len(np.unique(y_fold_tr)) < 2:
            continue
        fold_model = _build_clf_candidates()[clf_winner]
        fold_model.fit(x_train_full.iloc[fold_tr], y_fold_tr)
        fold_p = _extract_positive_proba(fold_model, x_train_full.iloc[fold_va])
        oof_probs.extend(fold_p.tolist())
        oof_targets.extend(y_train_full_clf.iloc[fold_va].tolist())

    if len(oof_targets) >= 20 and len(np.unique(oof_targets)) == 2:
        oof_y_series = pd.Series(oof_targets, dtype=int)
        oof_p_arr = np.asarray(oof_probs, dtype=float)
        recommended_threshold = _optimize_threshold_on_val(oof_y_series, oof_p_arr)
        calibrated_clf: Any = final_base_clf
        # Compara calibracion Platt sobre val_df solo si mejora Brier en validacion
        if len(np.unique(y_val_clf)) == 2 and int(y_val_clf.sum()) >= 3:
            platt_candidate = CalibratedClassifierCV(
                FrozenEstimator(fitted_clf_val[clf_winner]),
                method="sigmoid",
            )
            platt_candidate.fit(x_val, y_val_clf)
            raw_brier = brier_score_loss(
                y_val_clf, _extract_positive_proba(fitted_clf_val[clf_winner], x_val)
            )
            cal_brier = brier_score_loss(
                y_val_clf, _extract_positive_proba(platt_candidate, x_val)
            )
            if cal_brier + 0.003 < raw_brier:
                calibrated_clf = platt_candidate
                recommended_threshold = _optimize_threshold_on_val(
                    y_val_clf, _extract_positive_proba(platt_candidate, x_val)
                )
    else:
        calibrated_clf = final_base_clf
        recommended_threshold = 0.50

    final_test_probs = _extract_positive_proba(calibrated_clf, x_test)
    final_test_preds = (final_test_probs >= recommended_threshold).astype(int)
    final_clf_metrics = _evaluate_classification(
        y_test_clf,
        final_test_preds,
        y_prob=final_test_probs,
    )
    calibrated_winner_name = f"{clf_winner}_optimizado"
    clf_test_results[calibrated_winner_name] = final_clf_metrics

    iterations_log.append(
        {
            "iteration": 4,
            "name": "Iteración 4 — Calibración OOF (TimeSeriesSplit) + CQR + Umbral óptimo",
            "description": (
                f"Re-entrenamiento en 100% train_full ({len(train_full_df)} filas), "
                f"margen conformal CQR (+-{cqr_margin_c:.2f} °C) y umbral óptimo "
                f"({recommended_threshold:.2f}) vía TimeSeriesSplit OOF sin tocar Test."
            ),
            "feature_count": len(FEATURE_COLUMNS),
            "regression": reg_test_results[reg_winner],
            "classification": final_clf_metrics,
        }
    )

    hazard_models = _train_hazard_models(train_full_df, x_train_full)

    # --- Guardado de artefactos .joblib ---
    paths = [
        Path(reg_model_path),
        Path(reg_q10_model_path),
        Path(reg_q90_model_path),
        Path(clf_model_path),
        Path(hazard_models_path),
        Path(metrics_path),
        Path(diagnostics_path),
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_reg_model, paths[0])
    joblib.dump(reg_q10_model, paths[1])
    joblib.dump(reg_q90_model, paths[2])
    joblib.dump(calibrated_clf, paths[3])
    joblib.dump(hazard_models, paths[4])

    # --- Diagnosticos detallados para la pestana Motor ML ---
    roc_data: dict[str, Any] = {}
    pr_data: dict[str, Any] = {}
    cal_data: dict[str, Any] = {}
    if len(np.unique(y_test_clf)) == 2:
        fpr_m, tpr_m, _ = roc_curve(y_test_clf, final_test_probs)
        fpr_b, tpr_b, _ = roc_curve(y_test_clf, clf_baseline_pred.astype(float))
        m_fpr, m_tpr = _downsample_curve(fpr_m, tpr_m)
        b_fpr, b_tpr = _downsample_curve(fpr_b, tpr_b)
        roc_data = {
            "model": {"fpr": m_fpr, "tpr": m_tpr},
            "baseline": {"fpr": b_fpr, "tpr": b_tpr},
        }

        prec_m, rec_m, _ = precision_recall_curve(y_test_clf, final_test_probs)
        prec_b, rec_b, _ = precision_recall_curve(
            y_test_clf, clf_baseline_pred.astype(float)
        )
        m_rec, m_prec = _downsample_curve(rec_m, prec_m)
        b_rec, b_prec = _downsample_curve(rec_b, prec_b)
        pr_data = {
            "model": {"recall": m_rec, "precision": m_prec},
            "baseline": {"recall": b_rec, "precision": b_prec},
        }

        n_bins = min(8, max(3, int(y_test_clf.sum())))
        frac_pos, mean_pred = calibration_curve(
            y_test_clf,
            final_test_probs,
            n_bins=n_bins,
            strategy="quantile",
        )
        cal_data = {
            "mean_predicted": [round(float(v), 4) for v in mean_pred],
            "fraction_positive": [round(float(v), 4) for v in frac_pos],
        }

    reg_importance = _compute_feature_importance(
        best_reg_model,
        x_test,
        y_test_reg,
        scoring="neg_root_mean_squared_error",
    )
    clf_importance = _compute_feature_importance(
        calibrated_clf,
        x_test,
        y_test_clf,
        scoring="roc_auc",
    )

    city_extreme_rates = {
        str(city): round(float(grp[CLF_TARGET_COL].mean()), 4)
        for city, grp in df.groupby("city")
    }

    test_reg_points = [
        {
            "date": str(test_df["date"].iloc[i]),
            "city": str(test_df["city"].iloc[i]),
            "y_true": round(float(y_test_reg.iloc[i]), 2),
            "y_pred": round(float(y_pred_reg_test[i]), 2),
            "y_q10": round(float(y_q10_clean[i]), 2),
            "y_q90": round(float(y_q90_clean[i]), 2),
            "baseline_pred": round(float(reg_baseline_preds[i]), 2),
            "residual": round(float(y_pred_reg_test[i] - y_test_reg.iloc[i]), 2),
        }
        for i in range(len(test_df))
    ]

    test_clf_points = [
        {
            "date": str(test_df["date"].iloc[i]),
            "city": str(test_df["city"].iloc[i]),
            "y_true": int(y_test_clf.iloc[i]),
            "y_prob": round(float(final_test_probs[i]), 4),
            "baseline_pred": int(clf_baseline_pred.iloc[i]),
        }
        for i in range(len(test_df))
    ]

    trained_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    metrics: dict[str, Any] = {
        "trained_at_utc": trained_at,
        "dataset_rows": len(df),
        "feature_count": len(FEATURE_COLUMNS),
        "train_rows": len(train_full_df),
        "train_fit_rows": len(train_fit_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "test_ratio": test_ratio,
        "train_date_range": [
            str(train_full_df["date"].min()),
            str(train_full_df["date"].max()),
        ],
        "train_fit_date_range": [
            str(train_fit_df["date"].min()),
            str(train_fit_df["date"].max()),
        ],
        "val_date_range": [str(val_df["date"].min()), str(val_df["date"].max())],
        "test_date_range": [str(test_df["date"].min()), str(test_df["date"].max())],
        "cities": sorted(df["city"].dropna().unique().tolist()),
        "extreme_rules": {
            "heat_threshold_c": HEAT_THRESHOLD_C,
            "frost_threshold_c": FROST_THRESHOLD_C,
            "heavy_rain_mm": HEAVY_RAIN_MM,
        },
        "extreme_rate_train": round(float(y_train_full_clf.mean()), 4),
        "extreme_rate_test": round(float(y_test_clf.mean()), 4),
        "recommended_threshold": recommended_threshold,
        "regression": {
            "target": REG_TARGET_COL,
            "baseline_persistence": reg_baseline_metrics,
            "models": reg_test_results,
            "winner": reg_winner,
            "interval_80_coverage": round(interval_coverage, 4),
            "interval_80_avg_width_c": round(interval_avg_width, 2),
            "cqr_margin_c": cqr_margin_c,
        },
        "classification": {
            "target": CLF_TARGET_COL,
            "baseline_persistence": clf_baseline_metrics,
            "models": clf_test_results,
            "winner": calibrated_winner_name,
            "base_winner": clf_winner,
            "recommended_threshold": recommended_threshold,
        },
        "iterations": iterations_log,
    }

    diagnostics: dict[str, Any] = {
        "trained_at_utc": trained_at,
        "iterations": iterations_log,
        "city_extreme_rates": city_extreme_rates,
        "recommended_threshold": recommended_threshold,
        "regression": {
            "interval_80_coverage": round(interval_coverage, 4),
            "interval_80_avg_width_c": round(interval_avg_width, 2),
            "feature_importance": reg_importance,
            "test_points": test_reg_points,
        },
        "classification": {
            "roc_curve": roc_data,
            "pr_curve": pr_data,
            "calibration_curve": cal_data,
            "feature_importance": clf_importance,
            "test_points": test_clf_points,
        },
    }

    paths[5].write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    paths[6].write_text(
        json.dumps(diagnostics, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "Entrenamiento MOS completado: reg=%s (RMSE=%.3f, cov80=%.1f%%), "
        "clf=%s (F1=%.3f, ROC-AUC=%s, Brier=%s, umbral=%.2f)",
        reg_winner,
        reg_test_results[reg_winner]["rmse"],
        interval_coverage * 100.0,
        calibrated_winner_name,
        final_clf_metrics["f1"] or 0.0,
        final_clf_metrics["roc_auc"],
        final_clf_metrics["brier"],
        recommended_threshold,
    )
    return TrainResult(
        reg_model_path=paths[0],
        reg_q10_model_path=paths[1],
        reg_q90_model_path=paths[2],
        clf_model_path=paths[3],
        hazard_models_path=paths[4],
        metrics_path=paths[5],
        diagnostics_path=paths[6],
        metrics=metrics,
        diagnostics=diagnostics,
    )


def run_train(
    dataset_path: str | Path = DATASET_ML_PATH,
    *,
    test_ratio: float = 0.2,
    models_dir: str | Path | None = None,
) -> TrainResult:
    """Carga dataset_ml.csv desde disco y ejecuta las 4 iteraciones de entrenamiento."""
    src = Path(dataset_path)
    if not src.is_file():
        raise FileNotFoundError(
            f"No se encontro el dataset ML en {src}. Ejecuta antes 'python -m clima_ml.features'."
        )
    df = pd.read_csv(src, encoding="utf-8")
    target_dir = Path(models_dir) if models_dir is not None else REG_MODEL_PATH.parent
    return train_and_evaluate(
        df,
        test_ratio=test_ratio,
        reg_model_path=target_dir / "reg_model.joblib",
        reg_q10_model_path=target_dir / "reg_q10_model.joblib",
        reg_q90_model_path=target_dir / "reg_q90_model.joblib",
        clf_model_path=target_dir / "clf_model.joblib",
        hazard_models_path=target_dir / "hazard_models.joblib",
        metrics_path=target_dir / "metrics.json",
        diagnostics_path=target_dir / "diagnostics.json",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI para el entrenamiento iterativo de modelos."""
    parser = argparse.ArgumentParser(
        prog="python -m clima_ml.train",
        description="Entrena y calibra modelos MOS de temperatura y alertas extremas.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_ML_PATH,
        help="Ruta a dataset_ml.csv (por defecto: data/processed/dataset_ml.csv).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Proporcion final de fechas reservadas para test (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REG_MODEL_PATH.parent,
        help="Carpeta destino para artefactos (por defecto: models).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Activa logs detallados (nivel DEBUG).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI para el entrenamiento."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        result = run_train(
            dataset_path=args.dataset,
            test_ratio=args.test_ratio,
            models_dir=args.models_dir,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.error("Error en entrenamiento: %s", exc)
        return 1

    reg = result.metrics["regression"]
    clf = result.metrics["classification"]
    reg_w = reg["winner"]
    clf_w = clf["winner"]
    print(
        f"Regresion ganador: {reg_w} "
        f"(MAE={reg['models'][reg_w]['mae']:.3f}, RMSE={reg['models'][reg_w]['rmse']:.3f}, "
        f"R2={reg['models'][reg_w]['r2']:.3f}, Cobertura P10-P90={reg['interval_80_coverage']:.1%} "
        f"vs Baseline RMSE={reg['baseline_persistence']['rmse']:.3f})"
    )
    print(
        f"Clasificacion ganador: {clf_w} (umbral={clf['recommended_threshold']:.2f}, "
        f"F1={clf['models'][clf_w]['f1']:.3f}, ROC-AUC={clf['models'][clf_w]['roc_auc']}, "
        f"PR-AUC={clf['models'][clf_w]['pr_auc']}, Brier={clf['models'][clf_w]['brier']} "
        f"vs Baseline F1={clf['baseline_persistence']['f1']:.3f})"
    )
    print(f"Metricas: {result.metrics_path}")
    print(f"Diagnosticos: {result.diagnostics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
