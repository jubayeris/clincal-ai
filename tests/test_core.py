"""Offline unit tests for clincal package, extracted artifacts, and Streamlit dashboard."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest
from xgboost import XGBClassifier

from clincal import (
    FEATURE_COLUMNS,
    binarize_target,
    build_model_pipelines,
    compare_calibration_methods,
    compute_ece,
    compute_tree_shap,
    create_stratified_splits,
    evaluate_missingness_robustness,
    evaluate_models_fairness,
    evaluate_predictions,
    evaluate_subgroup_fairness,
    fit_imputers,
    inject_mcar,
    inspect_demographics,
    isotonic_calibrate_oof,
    load_split_indices,
    prepare_shap_sample,
    save_split_indices,
    select_highest_risk_case,
    sigmoid_calibrate_oof,
    summarize_splits,
    train_and_evaluate_models,
    verify_no_split_overlap,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT_DIR / "results" / "tables"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
APP_PATH = ROOT_DIR / "app" / "streamlit_app.py"


def _make_synthetic_dataset(
    n_samples: int = 240, seed: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "GenHlth": rng.integers(1, 6, size=n_samples),
            "HighBP": rng.integers(0, 2, size=n_samples),
            "BMI": rng.normal(28.0, 5.0, size=n_samples).round(1),
            "Age": rng.integers(1, 14, size=n_samples),
            "HighChol": rng.integers(0, 2, size=n_samples),
            "Income": rng.integers(1, 9, size=n_samples),
            "Sex": rng.integers(0, 2, size=n_samples),
        }
    )
    logits = (
        0.6 * (X["GenHlth"] - 3.0)
        + 0.8 * X["HighBP"]
        + 0.08 * (X["BMI"] - 28.0)
        + 0.1 * (X["Age"] - 7.0)
        - 0.5
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((rng.random(n_samples) < probs).astype(int), name="Diabetes_binary")
    return X, y


# --- data.py ---


def test_binarize_target() -> None:
    raw = pd.Series([0, 1, 2, 0, 2])
    expected = pd.Series([0, 1, 1, 0, 1])
    pd.testing.assert_series_equal(binarize_target(raw), expected)
    np.testing.assert_array_equal(binarize_target([0, 1, 2]).to_numpy(), [0, 1, 1])


def test_create_stratified_splits_and_summary() -> None:
    _, y = _make_synthetic_dataset(n_samples=300, seed=7)
    splits = create_stratified_splits(y, 0.70, 0.15, 0.15, random_state=42)
    splits_repeat = create_stratified_splits(y, 0.70, 0.15, 0.15, random_state=42)

    assert len(splits["train_idx"]) == 210
    assert len(splits["val_idx"]) == 45
    assert len(splits["test_idx"]) == 45
    assert verify_no_split_overlap(
        splits["train_idx"], splits["val_idx"], splits["test_idx"]
    )
    for key in ("train_idx", "val_idx", "test_idx"):
        np.testing.assert_array_equal(splits[key], splits_repeat[key])

    overall_rate = y.mean()
    for key in ("train_idx", "val_idx", "test_idx"):
        assert abs(y.iloc[splits[key]].mean() - overall_rate) < 0.05

    summary = summarize_splits(y, splits)
    assert list(summary.columns) == [
        "split",
        "n_samples",
        "pct_total",
        "positive_rate_pct",
    ]
    assert summary["n_samples"].sum() == len(y)


def test_create_stratified_splits_invalid_ratios() -> None:
    y = np.array([0, 1] * 20)
    with pytest.raises(ValueError):
        create_stratified_splits(y, 0.6, 0.2, 0.1)
    with pytest.raises(ValueError):
        create_stratified_splits(y, 0.0, 0.5, 0.5)


def test_verify_no_split_overlap_raises() -> None:
    with pytest.raises(ValueError, match="overlap"):
        verify_no_split_overlap([0, 1, 2], [2, 3], [4, 5])


def test_inspect_demographics_flags_missing_race_ethnicity() -> None:
    X = pd.DataFrame(columns=list(FEATURE_COLUMNS))
    audit = inspect_demographics(X)
    assert audit["present"] == ["Sex", "Age", "Income", "Education"]
    assert set(["Race", "Ethnicity", "race", "ethnicity"]).issubset(
        set(audit["missing"])
    )


def test_save_and_load_split_indices(tmp_path: Path) -> None:
    _, y = _make_synthetic_dataset(n_samples=100, seed=1)
    splits = create_stratified_splits(y, random_state=42)
    out_file = save_split_indices(splits, tmp_path / "split_indices.npz")
    loaded = load_split_indices(out_file)
    for key in ("train_idx", "val_idx", "test_idx"):
        np.testing.assert_array_equal(splits[key], loaded[key])


# --- calibration.py ---


def test_compute_ece_bounds_and_validation() -> None:
    y_true = np.array([0, 0, 1, 1])
    assert compute_ece(y_true, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert compute_ece(y_true, np.array([1.0, 1.0, 0.0, 0.0])) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        compute_ece(y_true, np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        compute_ece(y_true, np.array([-0.1, 0.2, 0.5, 0.9]))
    with pytest.raises(ValueError):
        compute_ece(y_true, np.array([0.1, 0.2, 0.5, 0.9]), n_bins=0)


def test_oof_calibration_and_comparison() -> None:
    X, y = _make_synthetic_dataset(n_samples=200, seed=9)
    rng = np.random.default_rng(9)
    raw_probs = np.clip(0.2 + 0.5 * y.to_numpy() + rng.normal(0, 0.15, len(y)), 0.01, 0.99)

    sig = sigmoid_calibrate_oof(y, raw_probs, n_splits=5, random_state=42)
    iso = isotonic_calibrate_oof(y, raw_probs, n_splits=5, random_state=42)
    assert sig.shape == raw_probs.shape
    assert iso.shape == raw_probs.shape
    assert np.all((sig >= 0.0) & (sig <= 1.0))
    assert np.all((iso >= 0.0) & (iso <= 1.0))

    cal_df, cal_dict = compare_calibration_methods(
        y, {"demo_model": raw_probs}, n_splits=5, n_bins=10, random_state=42
    )
    assert list(cal_df.columns) == [
        "model",
        "calibration",
        "brier_score",
        "ece",
        "roc_auc",
        "pr_auc",
    ]
    assert set(cal_df["calibration"]) == {"uncalibrated", "sigmoid", "isotonic"}
    assert set(cal_dict["demo_model"].keys()) == {"uncalibrated", "sigmoid", "isotonic"}


# --- modeling.py ---


def test_build_model_pipelines_structure() -> None:
    pipes = build_model_pipelines(random_state=42, include_xgboost=True)
    assert list(pipes.keys()) == [
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
    ]
    for pipe in pipes.values():
        assert isinstance(pipe, Pipeline)
        assert isinstance(pipe.named_steps["imputer"], SimpleImputer)
        assert pipe.named_steps["imputer"].strategy == "median"


def test_evaluate_predictions_and_train_models(tmp_path: Path) -> None:
    X, y = _make_synthetic_dataset(n_samples=200, seed=11)
    splits = create_stratified_splits(y, 0.7, 0.15, 0.15, random_state=42)
    X_tr, y_tr = X.iloc[splits["train_idx"]], y.iloc[splits["train_idx"]]
    X_va, y_va = X.iloc[splits["val_idx"]], y.iloc[splits["val_idx"]]

    custom_models = {
        "logistic_regression": build_model_pipelines(include_xgboost=False)[
            "logistic_regression"
        ],
        "xgb_fast": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=10,
                        max_depth=3,
                        learning_rate=0.1,
                        tree_method="hist",
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results_df, val_probs, fitted = train_and_evaluate_models(
        X_tr, y_tr, X_va, y_va, models=custom_models, save_dir=tmp_path
    )
    assert list(results_df.columns) == [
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
    assert len(results_df) == 2
    assert set(val_probs.keys()) == {"logistic_regression", "xgb_fast"}
    assert set(fitted.keys()) == {"logistic_regression", "xgb_fast"}
    assert (tmp_path / "logistic_regression.joblib").exists()
    assert (tmp_path / "xgb_fast.joblib").exists()

    m = evaluate_predictions(y_va, val_probs["xgb_fast"], threshold=0.5, n_bins=10)
    assert set(m.keys()) == {
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "brier_score",
        "ece",
    }


# --- fairness.py ---


def test_fairness_evaluation() -> None:
    X, y = _make_synthetic_dataset(n_samples=200, seed=13)
    rng = np.random.default_rng(13)
    probs = np.clip(0.15 + 0.6 * y.to_numpy() + rng.normal(0, 0.2, len(y)), 0.0, 1.0)

    s_df, g_df = evaluate_subgroup_fairness(
        y, probs, X, model_name="demo", threshold=0.5, sensitive_cols=["Sex", "Age", "Income"]
    )
    assert len(s_df) == 3
    assert set(s_df["sensitive_feature"]) == {"Sex", "Age", "Income"}
    assert "group_value" in g_df.columns
    assert "recall_tpr" in g_df.columns

    all_s, all_g = evaluate_models_fairness(
        y, {"m1": probs, "m2": probs * 0.8}, X, sensitive_cols=("Sex", "Income")
    )
    assert len(all_s) == 4
    assert len(all_g) > 0


# --- robustness.py ---


def test_inject_mcar_and_imputers() -> None:
    X, y = _make_synthetic_dataset(n_samples=150, seed=17)
    original_copy = X.copy()

    clean = inject_mcar(X, rate=0.0, seed=42)
    assert clean.isna().sum().sum() == 0

    m1 = inject_mcar(X, rate=0.20, seed=42)
    m2 = inject_mcar(X, rate=0.20, seed=42)
    pd.testing.assert_frame_equal(m1, m2)
    assert m1.isna().sum().sum() > 0
    pd.testing.assert_frame_equal(X, original_copy)

    with pytest.raises(ValueError):
        inject_mcar(X, rate=1.5)

    imputers = fit_imputers(X)
    assert set(imputers.keys()) == {"median", "mean", "constant_zero"}

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                XGBClassifier(
                    n_estimators=10,
                    max_depth=3,
                    tree_method="hist",
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    ).fit(X, y)
    rob_df = evaluate_missingness_robustness(
        pipe, X, X, y, missing_rates=(0.0, 0.10), seed=42
    )
    assert list(rob_df.columns) == [
        "missingness_pct",
        "imputation",
        "roc_auc",
        "pr_auc",
        "brier_score",
    ]
    assert len(rob_df) == 6


# --- explainability.py ---


def test_explainability_helpers() -> None:
    X, y = _make_synthetic_dataset(n_samples=160, seed=19)
    X_sample, y_sample = prepare_shap_sample(X, y, sample_size=40, random_state=42)
    assert len(X_sample) == 40
    assert len(y_sample) == 40

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                XGBClassifier(
                    n_estimators=10,
                    max_depth=3,
                    tree_method="hist",
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    ).fit(X, y)

    shap_values, shap_imp_df = compute_tree_shap(pipe, X_sample)
    assert shap_values.values.shape[0] == 40
    assert list(shap_imp_df.columns) == ["feature", "mean_abs_shap"]
    assert len(shap_imp_df) == X.shape[1]
    assert shap_imp_df["mean_abs_shap"].is_monotonic_decreasing

    case = select_highest_risk_case(pipe, X_sample, y_sample)
    assert 0 <= int(case["index"]) < 40
    assert 0.0 <= float(case["predicted_probability"]) <= 1.0
    assert case["true_label"] in (0, 1)


# --- Extracted artifacts integrity ---


def test_extracted_tables_and_figures_integrity() -> None:
    expected_csvs = [
        "target_original_distribution.csv",
        "target_binary_distribution.csv",
        "split_summary.csv",
        "02_val_model_comparison.csv",
        "03_calibration_comparison.csv",
        "04_fairness_summary.csv",
        "05_robustness_results.csv",
        "05_shap_feature_importance.csv",
    ]
    for name in expected_csvs:
        path = TABLES_DIR / name
        assert path.exists(), f"Missing table: {path}"
        assert len(pd.read_csv(path)) > 0

    meta = json.loads((TABLES_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    assert meta["uci_id"] == 891
    assert meta["n_rows"] == 253680
    assert meta["n_features"] == 21
    assert meta["duplicate_rows"] == 24206

    model_df = pd.read_csv(TABLES_DIR / "02_val_model_comparison.csv")
    xgb_row = model_df[model_df["model"] == "xgboost"].iloc[0]
    assert xgb_row["roc_auc"] == pytest.approx(0.82863)

    cal_df = pd.read_csv(TABLES_DIR / "03_calibration_comparison.csv")
    assert len(cal_df) == 12
    assert cal_df["ece"].min() == pytest.approx(0.00135)

    rob_df = pd.read_csv(TABLES_DIR / "05_robustness_results.csv")
    med20 = rob_df[(rob_df["missingness_pct"] == 20) & (rob_df["imputation"] == "median")].iloc[0]
    assert med20["roc_auc"] == pytest.approx(0.80229)

    shap_df = pd.read_csv(TABLES_DIR / "05_shap_feature_importance.csv")
    assert len(shap_df) == 10
    assert shap_df.iloc[0]["feature"] == "GenHlth"
    assert shap_df.iloc[0]["mean_abs_shap"] == pytest.approx(0.629449)

    expected_pngs = [
        "01_class_balance.png",
        "02_val_roc_pr_curves.png",
        "03_reliability_diagrams.png",
        "04_fairness_gaps.png",
        "04_subgroup_recall.png",
        "05_robustness_curves.png",
        "05_shap_summary_beeswarm.png",
        "05_shap_waterfall_individual.png",
    ]
    for name in expected_pngs:
        path = FIGURES_DIR / name
        assert path.exists(), f"Missing figure: {path}"
        header = path.read_bytes()[:8]
        assert header == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header for {name}"


# --- Dashboard smoke test ---


def test_streamlit_dashboard_smoke() -> None:
    py_compile.compile(str(APP_PATH), doraise=True)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1

    radio = at.sidebar.radio[0]
    for option in radio.options:
        radio.set_value(option).run()
        assert not at.exception, f"Dashboard raised exception on page '{option}'"
