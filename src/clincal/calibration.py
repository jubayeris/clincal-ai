"""Probability calibration diagnostics and out-of-fold calibration utilities."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def compute_ece(
    y_true: np.ndarray | pd.Series | Sequence[int],
    y_prob: np.ndarray | pd.Series | Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width bins in [0, 1]."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if len(y_true_arr) == 0:
        raise ValueError("y_true and y_prob must be non-empty.")
    if y_true_arr.shape != y_prob_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true_arr.shape} != y_prob {y_prob_arr.shape}."
        )
    if np.any((y_prob_arr < 0.0) | (y_prob_arr > 1.0)) or np.any(np.isnan(y_prob_arr)):
        raise ValueError("y_prob values must be finite numbers in [0, 1].")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_arr)

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob_arr >= bin_edges[i]) & (y_prob_arr <= bin_edges[i + 1])
        else:
            mask = (y_prob_arr >= bin_edges[i]) & (y_prob_arr < bin_edges[i + 1])
        if np.any(mask):
            bin_acc = y_true_arr[mask].mean()
            bin_conf = y_prob_arr[mask].mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def sigmoid_calibrate_oof(
    y_true: np.ndarray | pd.Series | Sequence[int],
    probs: np.ndarray | pd.Series | Sequence[float],
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Apply out-of-fold Platt scaling via logistic regression on log-odds."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_arr / (1.0 - p_arr)).reshape(-1, 1)

    oof = np.zeros_like(p_arr, dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr_idx, ev_idx in skf.split(logits, y_arr):
        lr = LogisticRegression(solver="lbfgs")
        lr.fit(logits[tr_idx], y_arr[tr_idx])
        oof[ev_idx] = lr.predict_proba(logits[ev_idx])[:, 1]
    return oof


def isotonic_calibrate_oof(
    y_true: np.ndarray | pd.Series | Sequence[int],
    probs: np.ndarray | pd.Series | Sequence[float],
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Apply out-of-fold Isotonic Regression calibration clipped to [0, 1]."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)

    oof = np.zeros_like(p_arr, dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr_idx, ev_idx in skf.split(p_arr.reshape(-1, 1), y_arr):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_arr[tr_idx], y_arr[tr_idx])
        oof[ev_idx] = iso.predict(p_arr[ev_idx])
    return oof


def compare_calibration_methods(
    y_true: np.ndarray | pd.Series | Sequence[int],
    probs_by_model: Mapping[str, np.ndarray | Sequence[float]],
    n_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Compare uncalibrated, sigmoid (Platt), and isotonic OOF calibration per model."""
    y_arr = np.asarray(y_true, dtype=int)
    rows: list[dict[str, float | str]] = []
    calibrated_probs: dict[str, dict[str, np.ndarray]] = {}

    for name, raw_p in probs_by_model.items():
        raw_arr = np.asarray(raw_p, dtype=float)
        sig_p = sigmoid_calibrate_oof(
            y_arr, raw_arr, n_splits=n_splits, random_state=random_state
        )
        iso_p = isotonic_calibrate_oof(
            y_arr, raw_arr, n_splits=n_splits, random_state=random_state
        )
        calibrated_probs[name] = {
            "uncalibrated": raw_arr,
            "sigmoid": sig_p,
            "isotonic": iso_p,
        }
        for method, p in calibrated_probs[name].items():
            rows.append(
                {
                    "model": name,
                    "calibration": method,
                    "brier_score": round(float(brier_score_loss(y_arr, p)), 5),
                    "ece": round(compute_ece(y_arr, p, n_bins=n_bins), 5),
                    "roc_auc": round(float(roc_auc_score(y_arr, p)), 5),
                    "pr_auc": round(float(average_precision_score(y_arr, p)), 5),
                }
            )

    cal_df = (
        pd.DataFrame(rows).sort_values(["model", "ece"]).reset_index(drop=True)
    )
    return cal_df, calibrated_probs
