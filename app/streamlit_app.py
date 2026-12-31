"""ClinCal AI — Clinical Risk Calibration, Fairness & Robustness Research Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT_DIR / "results" / "tables"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
DOCS_DIR = ROOT_DIR / "docs"

SECTIONS = (
    "Overview & Dataset Audit",
    "Model Comparison",
    "Probability Calibration",
    "Fairness Analysis",
    "Robustness & SHAP Explainability",
    "Limitations & Research Scope",
)


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame | None:
    """Load a CSV table from results/tables/ if present."""
    path = TABLES_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_json(filename: str) -> dict[str, Any] | None:
    """Load a JSON metadata file from results/tables/ if present."""
    path = TABLES_DIR / filename
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def load_markdown(filename: str) -> str | None:
    """Load a documentation markdown file from docs/ if present."""
    path = DOCS_DIR / filename
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def show_figure(filename: str, caption: str) -> None:
    """Render a PNG figure from results/figures/ or display a missing-file warning."""
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found: `results/figures/{filename}`")


def render_overview() -> None:
    st.title("ClinCal AI — Clinical Risk Calibration & Fairness Research")
    st.caption(
        "Empirical evaluation of tabular diabetes risk models on the UCI CDC Diabetes "
        "Health Indicators dataset (ID 891). All reported metrics come from the "
        "stratified 15% validation split (n = 38,052); the 15% test split (n = 38,052) "
        "remains untouched."
    )

    meta = load_json("dataset_metadata.json")
    split_df = load_csv("split_summary.csv")
    orig_dist = load_csv("target_original_distribution.csv")
    bin_dist = load_csv("target_binary_distribution.csv")

    if meta is not None:
        dup_pct = meta["duplicate_rows"] / meta["n_rows"] * 100.0
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Rows", f"{meta['n_rows']:,}")
        c2.metric("Features", str(meta["n_features"]))
        pos_pct = (
            f"{float(bin_dist.loc[bin_dist['Diabetes_binary'] == 1, 'percent'].iloc[0]):.2f}%"
            if bin_dist is not None and not bin_dist.empty
            else "N/A"
        )
        c3.metric("Positive Rate", pos_pct)
        c4.metric("Duplicate Rows", f"{meta['duplicate_rows']:,} ({dup_pct:.2f}%)")
        c5.metric("Missing Values", "0")
    else:
        st.warning("Missing `results/tables/dataset_metadata.json`.")

    st.info(
        "**Demographic Audit Notice:** `Race` and `Ethnicity` are **not present** in the "
        "UCI ID 891 extract. Only `Sex`, `Age`, `Income`, and `Education` exist; "
        "Fairlearn subgroup audits therefore cover `Sex`, `Age`, and `Income`."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Target Distribution")
        if orig_dist is not None:
            st.markdown("**Original & Binary Target (`Diabetes_binary`)**")
            st.dataframe(orig_dist, use_container_width=True, hide_index=True)
        else:
            st.warning("Missing `results/tables/target_original_distribution.csv`.")

        st.subheader("Stratified 70 / 15 / 15 Split")
        if split_df is not None:
            st.dataframe(split_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Missing `results/tables/split_summary.csv`.")

    with col_right:
        st.subheader("Class Balance")
        show_figure(
            "01_class_balance.png",
            "Original and binary target class distribution in UCI ID 891 (n = 253,680).",
        )

    if meta is not None:
        with st.expander("Feature Schema (21 Predictors)"):
            st.write(", ".join(f"`{col}`" for col in meta["feature_columns"]))


def render_model_comparison() -> None:
    st.header("Validation Model Comparison (Threshold = 0.50)")
    model_df = load_csv("02_val_model_comparison.csv")
    if model_df is None:
        st.warning("Missing `results/tables/02_val_model_comparison.csv`.")
        return

    top_row = model_df.sort_values("roc_auc", ascending=False).iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top Model (ROC-AUC)", str(top_row["model"]))
    c2.metric("ROC-AUC", f"{top_row['roc_auc']:.5f}")
    c3.metric("PR-AUC", f"{top_row['pr_auc']:.5f}")
    c4.metric("Brier / ECE", f"{top_row['brier_score']:.5f} / {top_row['ece']:.5f}")

    st.warning(
        "**Low Recall at Default Threshold (0.50):** Because only 13.93% of rows are "
        "positive, default probability thresholding yields low recall across all four "
        f"models (`{model_df['recall'].min():.5f}` to `{model_df['recall'].max():.5f}`). "
        "Clinical deployment would require cost-sensitive threshold selection."
    )

    st.subheader("Metrics Table")
    st.dataframe(model_df, use_container_width=True, hide_index=True)

    st.subheader("Discrimination & Calibration Comparison")
    metric_choice = st.selectbox(
        "Select metric to compare across models",
        ["roc_auc", "pr_auc", "f1", "precision", "recall", "brier_score", "ece", "train_time_sec"],
        index=0,
    )
    chart_df = model_df.set_index("model")[[metric_choice]]
    st.bar_chart(chart_df)

    st.subheader("ROC and Precision-Recall Curves")
    show_figure(
        "02_val_roc_pr_curves.png",
        "Validation-set ROC and Precision-Recall curves across all four baseline models.",
    )


def render_calibration() -> None:
    st.header("Probability Calibration (5-Fold Out-of-Fold)")
    cal_df = load_csv("03_calibration_comparison.csv")
    if cal_df is None:
        st.warning("Missing `results/tables/03_calibration_comparison.csv`.")
        return

    c1, c2, c3 = st.columns(3)
    best_ece = cal_df.sort_values("ece").iloc[0]
    best_brier = cal_df.sort_values("brier_score").iloc[0]
    best_auc = cal_df.sort_values("roc_auc", ascending=False).iloc[0]
    c1.metric(
        "Lowest ECE",
        f"{best_ece['ece']:.5f}",
        f"{best_ece['model']} ({best_ece['calibration']})",
    )
    c2.metric(
        "Lowest Brier Score",
        f"{best_brier['brier_score']:.5f}",
        f"{best_brier['model']} ({best_brier['calibration']})",
    )
    c3.metric(
        "Highest ROC-AUC",
        f"{best_auc['roc_auc']:.5f}",
        f"{best_auc['model']} ({best_auc['calibration']})",
    )

    st.info(
        "Isotonic regression consistently achieves the lowest 10-bin ECE across all four "
        "models (down to `0.00135` on Random Forest and `0.00232` on XGBoost), whereas "
        "sigmoid (Platt) scaling preserves slightly higher ROC-AUC/PR-AUC and achieves "
        "the lowest Brier score overall (`0.09697` on XGBoost, ECE `0.00318`)."
    )

    selected_models = st.multiselect(
        "Filter models",
        options=sorted(cal_df["model"].unique().tolist()),
        default=sorted(cal_df["model"].unique().tolist()),
    )
    filtered = cal_df[cal_df["model"].isin(selected_models)] if selected_models else cal_df
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.subheader("Reliability Diagrams")
    show_figure(
        "03_reliability_diagrams.png",
        "10-bin uniform reliability diagrams comparing uncalibrated, sigmoid, and isotonic calibration.",
    )


def render_fairness() -> None:
    st.header("Subgroup Fairness Audit (Fairlearn, Threshold = 0.50)")
    fair_df = load_csv("04_fairness_summary.csv")
    if fair_df is None:
        st.warning("Missing `results/tables/04_fairness_summary.csv`.")
        return

    c1, c2, c3 = st.columns(3)
    sex_min_eo = fair_df[fair_df["sensitive_feature"] == "Sex"]["equalized_odds_diff"].min()
    age_min_rec = fair_df[fair_df["sensitive_feature"] == "Age"]["min_group_recall"].min()
    inc_max_eo = fair_df[fair_df["sensitive_feature"] == "Income"]["equalized_odds_diff"].max()
    c1.metric("Lowest Sex EO Diff", f"{sex_min_eo:.5f}", "Near-parity (xgboost)")
    c2.metric("Min Age-Group Recall", f"{age_min_rec:.5f}", "All 4 models hit 0.00000")
    c3.metric("Max Income EO Diff", f"{inc_max_eo:.5f}", "logistic_regression")

    st.info(
        "Sex shows near-parity across models (`equalized_odds_diff` `0.00255`–`0.02021`). "
        "By contrast, Age (13 groups) and Income (8 groups) exhibit substantial recall and "
        "equalized-odds gaps (`0.17912`–`0.25587`). `Race` and `Ethnicity` are absent from "
        "UCI ID 891 and could not be audited."
    )

    f1, f2 = st.columns(2)
    with f1:
        attrs = st.multiselect(
            "Filter sensitive features",
            options=sorted(fair_df["sensitive_feature"].unique().tolist()),
            default=sorted(fair_df["sensitive_feature"].unique().tolist()),
        )
    with f2:
        models = st.multiselect(
            "Filter models",
            options=sorted(fair_df["model"].unique().tolist()),
            default=sorted(fair_df["model"].unique().tolist()),
            key="fairness_models",
        )

    filtered = fair_df[
        fair_df["sensitive_feature"].isin(attrs) & fair_df["model"].isin(models)
    ]
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        show_figure(
            "04_fairness_gaps.png",
            "Demographic parity and equalized odds differences across sensitive features.",
        )
    with col_right:
        show_figure(
            "04_subgroup_recall.png",
            "Per-group recall (TPR) for hist_gradient_boosting at threshold 0.50.",
        )

    subgroups_df = load_csv("04_fairness_subgroups.csv")
    if subgroups_df is not None:
        with st.expander("Per-Group Breakdown (`04_fairness_subgroups.csv`)"):
            st.dataframe(subgroups_df, use_container_width=True, hide_index=True)
    else:
        st.caption(
            "Note: `04_fairness_subgroups.csv` was not displayed in the executed Colab "
            "output cells and is therefore omitted rather than fabricated."
        )


def render_robustness_explainability() -> None:
    st.header("Missing-Data Robustness & SHAP Explainability (XGBoost)")

    st.subheader("1. Synthetic MCAR Missingness Stress Test")
    rob_df = load_csv("05_robustness_results.csv")
    if rob_df is not None:
        strategies = st.multiselect(
            "Filter imputation strategies",
            options=sorted(rob_df["imputation"].unique().tolist()),
            default=sorted(rob_df["imputation"].unique().tolist()),
        )
        filtered = rob_df[rob_df["imputation"].isin(strategies)] if strategies else rob_df
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.caption(
            "At 20% synthetic MCAR missingness, median imputation retains ROC-AUC `0.80229` "
            "(vs. `0.78622` mean and `0.75511` constant zero) from a `0.82863` clean baseline."
        )
    else:
        st.warning("Missing `results/tables/05_robustness_results.csv`.")

    show_figure(
        "05_robustness_curves.png",
        "XGBoost validation ROC-AUC, PR-AUC, and Brier score across 0%–20% MCAR missingness.",
    )

    st.divider()
    st.subheader("2. SHAP Global & Individual Explanations (n = 1,000 Validation Sample)")
    shap_df = load_csv("05_shap_feature_importance.csv")
    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        if shap_df is not None:
            st.markdown("**Top 10 Features by Mean |SHAP|**")
            st.dataframe(shap_df, use_container_width=True, hide_index=True)
            st.caption(
                "Only the top 10 features were displayed in notebook 05 output cells. "
                "SHAP values reflect statistical association, not causal clinical effects."
            )
        else:
            st.warning("Missing `results/tables/05_shap_feature_importance.csv`.")
    with col_right:
        show_figure(
            "05_shap_summary_beeswarm.png",
            "Global SHAP beeswarm summary for XGBoost (n = 1,000 stratified validation rows).",
        )

    st.subheader("Individual High-Risk Case Explanation")
    st.caption(
        "Selected high-risk validation example: subsample index `25`, predicted probability "
        "`0.8000`, true label `1`."
    )
    show_figure(
        "05_shap_waterfall_individual.png",
        "SHAP waterfall plot for high-risk validation case index 25 (p = 0.8000, true label = 1).",
    )


def render_limitations() -> None:
    st.header("Limitations & Research Scope")
    st.markdown(
        """
        Before interpreting or extending these validation findings, keep five key limitations in mind:
        1. **Missing Race/Ethnicity** — UCI ID 891 excludes `Race` and `Ethnicity`; fairness auditing only covers `Sex`, `Age`, and `Income`.
        2. **9.54% Duplicate Rows** — `24,206` exact duplicate rows exist across `253,680` records due to binned/categorical survey responses.
        3. **Low Recall at Threshold 0.50** — Overall recall ranges from `0.12335` to `0.16333` (and `0.00000` minimum Age-group recall) under `13.93%` class imbalance.
        4. **US BRFSS Self-Report Bias** — Data originate from US telephone survey self-reports, subject to recall bias, undiagnosed diabetes, and geographic/temporal shift.
        5. **Correlation vs. Causation** — Feature rankings and SHAP attributions (e.g., `GenHlth`, `Income`, `Sex`, `CholCheck`, `HvyAlcoholConsump`) capture associations, not causal mechanisms.
        """
    )

    tab_lim, tab_meth, tab_prop = st.tabs(
        ["limitations.md", "methodology.md", "research_proposal.md"]
    )
    with tab_lim:
        text = load_markdown("limitations.md")
        st.markdown(text) if text else st.warning("`docs/limitations.md` not found.")
    with tab_meth:
        text = load_markdown("methodology.md")
        st.markdown(text) if text else st.warning("`docs/methodology.md` not found.")
    with tab_prop:
        text = load_markdown("research_proposal.md")
        st.markdown(text) if text else st.warning("`docs/research_proposal.md` not found.")


def main() -> None:
    st.set_page_config(
        page_title="ClinCal AI — Research Dashboard",
        page_icon="🩺",
        layout="wide",
    )

    with st.sidebar:
        st.title("ClinCal AI")
        st.caption("Research Dashboard · Validation Results Only")
        selected = st.radio("Navigate", SECTIONS, index=0)
        st.divider()
        st.markdown(
            """
            **Verified Dataset Facts**
            - Source: UCI ID `891` (CDC BRFSS 2015)
            - Total rows: `253,680`
            - Validation split: `38,052` (15%)
            - Untouched test split: `38,052` (15%)
            - Random seed: `42`
            """
        )

    if selected == SECTIONS[0]:
        render_overview()
    elif selected == SECTIONS[1]:
        render_model_comparison()
    elif selected == SECTIONS[2]:
        render_calibration()
    elif selected == SECTIONS[3]:
        render_fairness()
    elif selected == SECTIONS[4]:
        render_robustness_explainability()
    else:
        render_limitations()


if __name__ == "__main__":
    main()
