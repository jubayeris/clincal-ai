"""Subgroup fairness auditing helpers using Fairlearn."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
)
from sklearn.metrics import recall_score

from .data import SENSITIVE_COLUMNS


def _recall_zero_div(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(recall_score(y_true, y_pred, zero_division=0))


def _group_count(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    del y_pred
    return int(len(y_true))


def evaluate_subgroup_fairness(
    y_true: np.ndarray | pd.Series | Sequence[int],
    y_prob: np.ndarray | pd.Series | Sequence[float],
    sensitive_features: pd.DataFrame,
    model_name: str,
    threshold: float = 0.50,
    sensitive_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute overall fairness gaps and per-group metrics for one model."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)

    cols = (
        list(sensitive_cols)
        if sensitive_cols is not None
        else [col for col in SENSITIVE_COLUMNS if col in sensitive_features.columns]
    )
    if not cols:
        raise ValueError("No requested sensitive columns are present in sensitive_features.")

    summary_rows: list[dict[str, float | int | str]] = []
    subgroup_frames: list[pd.DataFrame] = []

    for attr in cols:
        sf = sensitive_features[attr].astype(int).to_numpy()
        dp_diff = demographic_parity_difference(y_true_arr, y_pred, sensitive_features=sf)
        eo_diff = equalized_odds_difference(y_true_arr, y_pred, sensitive_features=sf)

        mf = MetricFrame(
            metrics={
                "selection_rate": selection_rate,
                "recall_tpr": _recall_zero_div,
                "false_positive_rate": false_positive_rate,
                "count": _group_count,
            },
            y_true=y_true_arr,
            y_pred=y_pred,
            sensitive_features=sf,
        )

        summary_rows.append(
            {
                "model": model_name,
                "sensitive_feature": attr,
                "n_groups": int(len(np.unique(sf))),
                "demographic_parity_diff": round(float(dp_diff), 5),
                "equalized_odds_diff": round(float(eo_diff), 5),
                "min_group_recall": round(float(mf.by_group["recall_tpr"].min()), 5),
                "max_group_recall": round(float(mf.by_group["recall_tpr"].max()), 5),
                "max_group_fpr": round(
                    float(mf.by_group["false_positive_rate"].max()), 5
                ),
            }
        )

        grp_df = mf.by_group.reset_index().rename(
            columns={"sensitive_feature_0": "group_value", "index": "group_value"}
        )
        if "group_value" not in grp_df.columns:
            grp_df = grp_df.rename(columns={grp_df.columns[0]: "group_value"})
        grp_df["model"] = model_name
        grp_df["sensitive_feature"] = attr
        subgroup_frames.append(grp_df)

    summary_df = pd.DataFrame(summary_rows)
    subgroup_df = pd.concat(subgroup_frames, ignore_index=True)
    return summary_df, subgroup_df


def evaluate_models_fairness(
    y_true: np.ndarray | pd.Series | Sequence[int],
    probs_by_model: Mapping[str, np.ndarray | Sequence[float]],
    X_eval: pd.DataFrame,
    sensitive_cols: Sequence[str] = SENSITIVE_COLUMNS,
    threshold: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Fairlearn demographic parity and equalized odds across multiple models."""
    available_cols = [col for col in sensitive_cols if col in X_eval.columns]
    if not available_cols:
        raise ValueError(
            f"None of sensitive_cols={list(sensitive_cols)} found in X_eval columns."
        )

    summary_frames: list[pd.DataFrame] = []
    subgroup_frames: list[pd.DataFrame] = []
    for model_name, probs in probs_by_model.items():
        s_df, g_df = evaluate_subgroup_fairness(
            y_true=y_true,
            y_prob=probs,
            sensitive_features=X_eval,
            model_name=model_name,
            threshold=threshold,
            sensitive_cols=available_cols,
        )
        summary_frames.append(s_df)
        subgroup_frames.append(g_df)

    fairness_summary_df = (
        pd.concat(summary_frames, ignore_index=True)
        .sort_values(["sensitive_feature", "equalized_odds_diff"])
        .reset_index(drop=True)
    )
    subgroup_df = pd.concat(subgroup_frames, ignore_index=True)
    return fairness_summary_df, subgroup_df
