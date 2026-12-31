"""SHAP TreeExplainer global and individual explanation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def prepare_shap_sample(
    X_eval: pd.DataFrame,
    y_eval: pd.Series | np.ndarray,
    sample_size: int = 1000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Draw a stratified subsample for fast CPU SHAP computation."""
    y_series = (
        y_eval.copy()
        if isinstance(y_eval, pd.Series)
        else pd.Series(np.asarray(y_eval), index=X_eval.index)
    )
    if sample_size >= len(X_eval):
        return X_eval.copy(), y_series

    X_sample, _, y_sample, _ = train_test_split(
        X_eval,
        y_series,
        train_size=sample_size,
        stratify=y_series,
        random_state=random_state,
    )
    return X_sample, y_sample


def _extract_model_and_features(
    estimator: Any, X_sample: pd.DataFrame
) -> tuple[Any, pd.DataFrame]:
    """Run upstream pipeline preprocessing steps if present and extract final estimator."""
    if isinstance(estimator, Pipeline):
        clf = estimator.steps[-1][1]
        if len(estimator.steps) > 1:
            transformed = estimator[:-1].transform(X_sample)
            X_transformed = pd.DataFrame(
                transformed, columns=X_sample.columns, index=X_sample.index
            )
        else:
            X_transformed = X_sample.copy()
        return clf, X_transformed
    return estimator, X_sample.copy()


def compute_tree_shap(
    estimator: Any,
    X_sample: pd.DataFrame,
) -> tuple[Any, pd.DataFrame]:
    """Compute SHAP values and ranked mean ``|SHAP|`` feature importance table."""
    import shap

    clf, X_transformed = _extract_model_and_features(estimator, X_sample)
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer(X_transformed)

    vals = np.asarray(shap_values.values)
    if vals.ndim == 3:
        vals = vals[:, :, 1]

    mean_abs_shap = np.abs(vals).mean(axis=0)
    shap_imp_df = (
        pd.DataFrame({"feature": list(X_sample.columns), "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return shap_values, shap_imp_df


def select_highest_risk_case(
    estimator: Any,
    X_sample: pd.DataFrame,
    y_sample: pd.Series | np.ndarray | None = None,
) -> dict[str, int | float | None]:
    """Identify the highest predicted-risk row inside ``X_sample`` for case explanation."""
    probs = estimator.predict_proba(X_sample)[:, 1]
    high_risk_idx = int(np.argmax(probs))
    true_label: int | None = None
    if y_sample is not None:
        if isinstance(y_sample, pd.Series):
            true_label = int(y_sample.iloc[high_risk_idx])
        else:
            true_label = int(np.asarray(y_sample)[high_risk_idx])

    return {
        "index": high_risk_idx,
        "predicted_probability": float(probs[high_risk_idx]),
        "true_label": true_label,
    }
