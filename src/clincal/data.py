"""Data loading, target binarization, demographic auditing, and stratified splitting."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

UCI_DIABETES_ID: int = 891
DEFAULT_RANDOM_SEED: int = 42

FEATURE_COLUMNS: tuple[str, ...] = (
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
)

CANDIDATE_DEMOGRAPHIC_COLUMNS: tuple[str, ...] = (
    "Sex",
    "Age",
    "Income",
    "Education",
    "Race",
    "Ethnicity",
    "race",
    "ethnicity",
)

SENSITIVE_COLUMNS: tuple[str, ...] = ("Sex", "Age", "Income")


def binarize_target(y: pd.Series | np.ndarray | Sequence[int]) -> pd.Series:
    """Map target labels so 0 = healthy and >= 1 = prediabetes/diabetes (1)."""
    if isinstance(y, pd.Series):
        return (y.astype(int) >= 1).astype(int)
    return (pd.Series(y).astype(int) >= 1).astype(int)


def load_uci_diabetes(
    dataset_id: int = UCI_DIABETES_ID,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Fetch the CDC Diabetes Health Indicators dataset from the UCI ML Repository.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series, pd.Series]
        ``(X_raw, y_binary, y_orig)`` where ``y_orig`` preserves the original target
        column labels and ``y_binary`` maps values ``>= 1`` to ``1``.
    """
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=dataset_id)
    X_raw = dataset.data.features.copy()
    y_raw = dataset.data.targets.copy()
    target_col = y_raw.columns[0]
    y_orig = y_raw[target_col].astype(int).copy()
    y_binary = binarize_target(y_orig)
    return X_raw, y_binary, y_orig


def verify_no_split_overlap(
    train_idx: np.ndarray | Sequence[int],
    val_idx: np.ndarray | Sequence[int],
    test_idx: np.ndarray | Sequence[int],
) -> bool:
    """Verify zero index overlap across train, validation, and test splits."""
    train_set = set(np.asarray(train_idx).tolist())
    val_set = set(np.asarray(val_idx).tolist())
    test_set = set(np.asarray(test_idx).tolist())

    overlap_tv = train_set & val_set
    overlap_tt = train_set & test_set
    overlap_vt = val_set & test_set
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "Split index overlap detected: "
            f"train∩val={len(overlap_tv)}, "
            f"train∩test={len(overlap_tt)}, "
            f"val∩test={len(overlap_vt)}."
        )
    return True


def create_stratified_splits(
    y: pd.Series | np.ndarray | Sequence[int],
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, np.ndarray]:
    """Create deterministic two-stage stratified train/val/test index splits.

    Matches notebook 01: first holds out ``val_size + test_size``, then splits the
    temporary holdout according to ``test_size / (val_size + test_size)``.
    """
    if any(r <= 0.0 for r in (train_size, val_size, test_size)):
        raise ValueError("train_size, val_size, and test_size must all be positive.")
    total = train_size + val_size + test_size
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")

    y_arr = np.asarray(y)
    indices = np.arange(len(y_arr))
    temp_size = val_size + test_size

    train_idx, temp_idx, _, y_temp = train_test_split(
        indices,
        y_arr,
        test_size=temp_size,
        stratify=y_arr,
        random_state=random_state,
    )
    relative_test_size = test_size / temp_size
    val_idx, test_idx, _, _ = train_test_split(
        temp_idx,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state,
    )

    verify_no_split_overlap(train_idx, val_idx, test_idx)
    return {
        "train_idx": np.asarray(train_idx, dtype=int),
        "val_idx": np.asarray(val_idx, dtype=int),
        "test_idx": np.asarray(test_idx, dtype=int),
    }


def summarize_splits(
    y: pd.Series | np.ndarray | Sequence[int],
    splits: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Summarize sample counts, share of total dataset, and positive rate per split."""
    y_series = pd.Series(np.asarray(y))
    n_total = len(y_series)
    label_map = [
        ("Train (70%)", "train_idx"),
        ("Val (15%)", "val_idx"),
        ("Test (15%)", "test_idx"),
    ]
    rows = []
    for label, key in label_map:
        if key not in splits:
            raise KeyError(f"Missing split key: '{key}'")
        idx = splits[key]
        pos_rate = float(y_series.iloc[idx].mean() * 100.0)
        rows.append(
            {
                "split": label,
                "n_samples": int(len(idx)),
                "pct_total": round(len(idx) / n_total * 100.0, 2),
                "positive_rate_pct": round(pos_rate, 3),
            }
        )
    return pd.DataFrame(rows)


def inspect_demographics(
    X: pd.DataFrame,
    candidates: Sequence[str] = CANDIDATE_DEMOGRAPHIC_COLUMNS,
) -> dict[str, list[str]]:
    """Audit which candidate demographic columns are present vs. missing in ``X``."""
    present = [col for col in candidates if col in X.columns]
    missing = [col for col in candidates if col not in X.columns]
    return {"present": present, "missing": missing}


def save_split_indices(splits: Mapping[str, np.ndarray], path: str | Path) -> Path:
    """Persist train/val/test split index arrays to a compressed ``.npz`` file."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target_path,
        train_idx=np.asarray(splits["train_idx"], dtype=int),
        val_idx=np.asarray(splits["val_idx"], dtype=int),
        test_idx=np.asarray(splits["test_idx"], dtype=int),
    )
    return target_path


def load_split_indices(path: str | Path) -> dict[str, np.ndarray]:
    """Load train/val/test split index arrays from a ``.npz`` file and verify no overlap."""
    with np.load(Path(path)) as data:
        splits = {
            "train_idx": np.asarray(data["train_idx"], dtype=int),
            "val_idx": np.asarray(data["val_idx"], dtype=int),
            "test_idx": np.asarray(data["test_idx"], dtype=int),
        }
    verify_no_split_overlap(splits["train_idx"], splits["val_idx"], splits["test_idx"])
    return splits
