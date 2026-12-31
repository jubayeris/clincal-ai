"""Synthetic missing-data (MCAR) injection and imputation robustness evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline


def inject_mcar(df: pd.DataFrame, rate: float, seed: int = 42) -> pd.DataFrame:
    """Inject Missing Completely At Random (MCAR) NaNs into a float copy of ``df``."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be between 0.0 and 1.0 inclusive, got {rate}.")

    corrupted = df.astype(float).copy()
    if rate == 0.0:
        return corrupted

    rng = np.random.default_rng(seed)
    mask = rng.random(corrupted.shape) < rate
    corrupted = corrupted.mask(mask)
    return corrupted


def fit_imputers(X_train: pd.DataFrame) -> dict[str, SimpleImputer]:
    """Fit median, mean, and constant-zero imputers strictly on training features."""
    X_train_float = X_train.astype(float)
    return {
        "median": SimpleImputer(strategy="median").fit(X_train_float),
        "mean": SimpleImputer(strategy="mean").fit(X_train_float),
        "constant_zero": SimpleImputer(strategy="constant", fill_value=0.0).fit(
            X_train_float
        ),
    }


def evaluate_missingness_robustness(
    estimator: object,
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray | pd.Series | Sequence[int],
    missing_rates: Sequence[float] = (0.0, 0.05, 0.10, 0.20),
    seed: int = 42,
) -> pd.DataFrame:
    """Stress-test a fitted classifier across MCAR missingness rates and imputers."""
    imputers = fit_imputers(X_train)
    clf = (
        estimator.named_steps["clf"]
        if isinstance(estimator, Pipeline) and "clf" in estimator.named_steps
        else estimator
    )
    y_arr = np.asarray(y_eval, dtype=int)

    rows: list[dict[str, float | int | str]] = []
    for rate in missing_rates:
        X_miss = inject_mcar(X_eval, rate=rate, seed=seed)
        for strat_name, imp in imputers.items():
            X_imp = imp.transform(X_miss.astype(float))
            probs = clf.predict_proba(X_imp)[:, 1]
            rows.append(
                {
                    "missingness_pct": int(round(rate * 100)),
                    "imputation": strat_name,
                    "roc_auc": round(float(roc_auc_score(y_arr, probs)), 5),
                    "pr_auc": round(float(average_precision_score(y_arr, probs)), 5),
                    "brier_score": round(float(brier_score_loss(y_arr, probs)), 5),
                }
            )

    return pd.DataFrame(rows)
