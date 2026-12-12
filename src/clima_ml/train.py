"""Entrenamiento y evaluacion cronologica de modelos de regresion y clasificacion."""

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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clima_ml.config import (
    CATEGORICAL_FEATURE_COLUMNS,
    CLF_MODEL_PATH,
    CLF_TARGET_COL,
    DATASET_ML_PATH,
    FEATURE_COLUMNS,
    FROST_THRESHOLD_C,
    HEAT_THRESHOLD_C,
    HEAVY_RAIN_MM,
    METRICS_PATH,
    NUMERIC_FEATURE_COLUMNS,
    REG_MODEL_PATH,
    REG_TARGET_COL,
)
from clima_ml.features import is_extreme_event

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    """Resumen del entrenamiento, ganadores y rutas de artefactos guardados."""

    reg_model_path: Path
    clf_model_path: Path
    metrics_path: Path
    metrics: dict[str, Any]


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


def build_preprocessor() -> ColumnTransformer:
    """Construye el preprocesador compartido para numericas y ciudad."""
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
            ("num", numeric_pipeline, NUMERIC_FEATURE_COLUMNS),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURE_COLUMNS),
        ],
        remainder="drop",
    )


def _evaluate_regression(
    y_true: pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
    }


def _evaluate_classification(
    y_true: pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series | None = None,
) -> dict[str, float | None]:
    roc_auc: float | None = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        score = float(roc_auc_score(y_true, y_prob))
        if math.isfinite(score):
            roc_auc = round(score, 4)

    return {
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": roc_auc,
    }


def _extract_positive_proba(model: Pipeline, x_data: pd.DataFrame) -> np.ndarray:
    """Extrae la probabilidad de la clase positiva (1) de forma segura."""
    proba = model.predict_proba(x_data)
    classes = list(model.classes_)
    if 1 in classes:
        return proba[:, classes.index(1)]
    return np.zeros(len(x_data), dtype=float)


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    test_ratio: float = 0.2,
    reg_model_path: str | Path = REG_MODEL_PATH,
    clf_model_path: str | Path = CLF_MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> TrainResult:
    """Entrena modelos de regresion y clasificacion, compara contra baselines y guarda."""
    required = ["date", *FEATURE_COLUMNS, REG_TARGET_COL, CLF_TARGET_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el dataset ML: {missing}")

    train_df, test_df = chronological_split(df, test_ratio=test_ratio)

    x_train = train_df[FEATURE_COLUMNS]
    x_test = test_df[FEATURE_COLUMNS]
    y_train_reg = train_df[REG_TARGET_COL].astype(float)
    y_test_reg = test_df[REG_TARGET_COL].astype(float)
    y_train_clf = train_df[CLF_TARGET_COL].astype(int)
    y_test_clf = test_df[CLF_TARGET_COL].astype(int)

    if len(np.unique(y_train_clf)) < 2:
        raise ValueError(
            "El conjunto de entrenamiento necesita ambas clases (0 y 1) en target_extreme_next_day."
        )

    # --- Regresion ---
    reg_baseline_metrics = _evaluate_regression(y_test_reg, x_test["temp_max"])
    reg_candidates: dict[str, Pipeline] = {
        "ridge": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_depth=6,
                        learning_rate=0.05,
                        max_iter=250,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    reg_results: dict[str, dict[str, float]] = {}
    fitted_reg_models: dict[str, Pipeline] = {}
    for name, pipeline in reg_candidates.items():
        pipeline.fit(x_train, y_train_reg)
        preds = pipeline.predict(x_test)
        reg_results[name] = _evaluate_regression(y_test_reg, preds)
        fitted_reg_models[name] = pipeline

    reg_winner = min(
        reg_results,
        key=lambda name: (reg_results[name]["rmse"], reg_results[name]["mae"]),
    )

    # --- Clasificacion ---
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

    clf_candidates: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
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
        ),
        "hist_gradient_boosting": Pipeline(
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
        ),
    }

    clf_results: dict[str, dict[str, float | None]] = {}
    fitted_clf_models: dict[str, Pipeline] = {}
    for name, pipeline in clf_candidates.items():
        pipeline.fit(x_train, y_train_clf)
        probs = _extract_positive_proba(pipeline, x_test)
        preds = (probs >= 0.5).astype(int)
        clf_results[name] = _evaluate_classification(y_test_clf, preds, y_prob=probs)
        fitted_clf_models[name] = pipeline

    clf_winner = max(
        clf_results,
        key=lambda name: (
            clf_results[name]["f1"] or 0.0,
            clf_results[name]["roc_auc"] or 0.0,
        ),
    )

    reg_dest = Path(reg_model_path)
    clf_dest = Path(clf_model_path)
    metrics_dest = Path(metrics_path)
    for path in (reg_dest, clf_dest, metrics_dest):
        path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(fitted_reg_models[reg_winner], reg_dest)
    joblib.dump(fitted_clf_models[clf_winner], clf_dest)

    metrics: dict[str, Any] = {
        "trained_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "dataset_rows": len(df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "test_ratio": test_ratio,
        "train_date_range": [str(train_df["date"].min()), str(train_df["date"].max())],
        "test_date_range": [str(test_df["date"].min()), str(test_df["date"].max())],
        "cities": sorted(df["city"].dropna().unique().tolist()),
        "extreme_rules": {
            "heat_threshold_c": HEAT_THRESHOLD_C,
            "frost_threshold_c": FROST_THRESHOLD_C,
            "heavy_rain_mm": HEAVY_RAIN_MM,
        },
        "extreme_rate_train": round(float(y_train_clf.mean()), 4),
        "extreme_rate_test": round(float(y_test_clf.mean()), 4),
        "regression": {
            "target": REG_TARGET_COL,
            "baseline_persistence": reg_baseline_metrics,
            "models": reg_results,
            "winner": reg_winner,
        },
        "classification": {
            "target": CLF_TARGET_COL,
            "baseline_persistence": clf_baseline_metrics,
            "models": clf_results,
            "winner": clf_winner,
        },
    }
    metrics_dest.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "Entrenamiento completado: reg_winner=%s (RMSE=%.3f), clf_winner=%s (F1=%.3f)",
        reg_winner,
        reg_results[reg_winner]["rmse"],
        clf_winner,
        clf_results[clf_winner]["f1"] or 0.0,
    )
    return TrainResult(
        reg_model_path=reg_dest,
        clf_model_path=clf_dest,
        metrics_path=metrics_dest,
        metrics=metrics,
    )


def run_train(
    dataset_path: str | Path = DATASET_ML_PATH,
    *,
    test_ratio: float = 0.2,
    reg_model_path: str | Path = REG_MODEL_PATH,
    clf_model_path: str | Path = CLF_MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> TrainResult:
    """Carga dataset_ml.csv desde disco y ejecuta el entrenamiento completo."""
    src = Path(dataset_path)
    if not src.is_file():
        raise FileNotFoundError(
            f"No se encontro el dataset ML en {src}. Ejecuta antes 'python -m clima_ml.features'."
        )
    df = pd.read_csv(src, encoding="utf-8")
    return train_and_evaluate(
        df,
        test_ratio=test_ratio,
        reg_model_path=reg_model_path,
        clf_model_path=clf_model_path,
        metrics_path=metrics_path,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI para el entrenamiento de modelos."""
    parser = argparse.ArgumentParser(
        prog="python -m clima_ml.train",
        description="Entrena y evalua modelos de temperatura maxima y alertas extremas.",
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
        help="Carpeta destino para .joblib y metrics.json (por defecto: models).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Activa logs detallados (nivel DEBUG).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI para el modulo de entrenamiento."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        result = run_train(
            dataset_path=args.dataset,
            test_ratio=args.test_ratio,
            reg_model_path=args.models_dir / "reg_model.joblib",
            clf_model_path=args.models_dir / "clf_model.joblib",
            metrics_path=args.models_dir / "metrics.json",
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.error("Error en entrenamiento: %s", exc)
        return 1

    reg = result.metrics["regression"]
    clf = result.metrics["classification"]
    print(
        f"Regresion ganador: {reg['winner']} "
        f"(MAE={reg['models'][reg['winner']]['mae']:.3f}, "
        f"RMSE={reg['models'][reg['winner']]['rmse']:.3f} vs "
        f"Baseline RMSE={reg['baseline_persistence']['rmse']:.3f})"
    )
    print(
        f"Clasificacion ganador: {clf['winner']} "
        f"(F1={clf['models'][clf['winner']]['f1']:.3f}, "
        f"ROC-AUC={clf['models'][clf['winner']]['roc_auc']} vs "
        f"Baseline F1={clf['baseline_persistence']['f1']:.3f})"
    )
    print(f"Metricas: {result.metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
