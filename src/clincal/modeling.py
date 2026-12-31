"""Model pipeline definitions, prediction scoring, and training orchestration."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import compute_ece


def build_model_pipelines(
    random_state: int = 42,
    include_xgboost: bool = True,
) -> dict[str, Pipeline]:
    """Construct the four baseline scikit-learn/XGBoost pipelines from notebook 02."""
    models: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=16,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_depth=8,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    if include_xgboost:
        from xgboost import XGBClassifier

        models["xgboost"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=6,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        tree_method="hist",
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    return models


def evaluate_predictions(
    y_true: np.ndarray | pd.Series | Sequence[int],
    y_prob: np.ndarray | pd.Series | Sequence[float],
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute discrimination, thresholded classification, and calibration metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 5),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 5),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 5),
        "precision": round(
            float(precision_score(y_true_arr, y_pred, zero_division=0)), 5
        ),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 5),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 5),
        "ece": round(compute_ece(y_true_arr, y_prob_arr, n_bins=n_bins), 5),
    }


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_val: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    models: Mapping[str, Pipeline] | None = None,
    threshold: float = 0.5,
    n_bins: int = 10,
    save_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Pipeline]]:
    """Fit model pipelines on training data and evaluate probabilities on validation data."""
    pipelines = dict(models) if models is not None else build_model_pipelines()
    results: list[dict[str, float | str]] = []
    val_probs: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Pipeline] = {}

    if save_dir is not None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
    else:
        save_path = None

    for name, pipe in pipelines.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_sec = round(time.time() - t0, 2)

        probs = pipe.predict_proba(X_val)[:, 1]
        val_probs[name] = probs
        fitted_models[name] = pipe

        metrics: dict[str, float | str] = evaluate_predictions(
            y_val, probs, threshold=threshold, n_bins=n_bins
        )
        metrics["model"] = name
        metrics["train_time_sec"] = train_sec
        results.append(metrics)

        if save_path is not None:
            joblib.dump(pipe, save_path / f"{name}.joblib")

    cols_order = [
        "model",
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "brier_score",
        "ece",
        "train_time_sec",
    ]
    results_df = (
        pd.DataFrame(results)[cols_order]
        .sort_values(by="roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    return results_df, val_probs, fitted_models
