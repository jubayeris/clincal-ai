# ClinCal AI

[![Tests](https://github.com/jubayeris/clincal-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/jubayeris/clincal-ai/actions/workflows/tests.yml)

> **TL;DR Finding:** On the `n = 38,052` stratified validation split of UCI ID 891 (`13.93%` positive), **XGBoost** outperforms the **Logistic Regression** baseline across every discrimination and scoring metric (**ROC-AUC `0.82863` vs. `0.82087`**, **PR-AUC `0.42744` vs. `0.40388`**, **Brier `0.09699` vs. `0.09920`**), and 5-fold OOF **Isotonic calibration** cuts XGBoost 10-bin ECE from `0.00518` to **`0.00232`** (lowest overall: **`0.00135`** on Random Forest). However, auditing beyond ROC-AUC exposes an unsafe default operating point—threshold `0.50` yields only **`0.16333`** XGBoost recall and **`0.00000` minimum Age-group recall** across all four models—while `X_train`-fit median imputation retains **`0.80229` ROC-AUC** under `20%` MCAR corruption vs. **`0.75511`** for constant-zero imputation.

**ClinCal AI** is a reproducible research toolkit for evaluating **discrimination, probability calibration, subgroup fairness, missing-data robustness, and SHAP explainability** of tabular diabetes risk models on the UCI CDC Diabetes Health Indicators dataset (**UCI ID 891**, derived from CDC BRFSS 2015).

> **Research Status:** All reported metrics are from the **stratified 15% validation split (`n = 38,052`)**. The **15% test split (`n = 38,052`) remains strictly untouched**. Results are for research and educational analysis only—not for clinical diagnosis or patient triage.

---

## Key Verified Highlights

- **Dataset:** UCI ID `891` — `253,680` rows, `21` predictors, `0` missing values, `24,206` duplicate rows (`9.54%`), binary target `Diabetes_binary` (`13.93%` positive).
- **Top Baseline Model:** `xgboost` achieves validation **ROC-AUC `0.82863`**, **PR-AUC `0.42744`**, **Brier `0.09699`**, and **ECE `0.00518`**.
- **Low-Recall Warning at `0.50`:** Default thresholding yields recall between `0.12335` (`random_forest`) and `0.16333` (`xgboost`), with `0.00000` minimum Age-group recall across all four models.
- **Best Calibration:** **Isotonic regression** lowers 10-bin ECE across every model (lowest: `random_forest` `0.00135`, `xgboost` `0.00232`). **Sigmoid (Platt)** scaling achieves the lowest overall Brier score (`0.09697` on `xgboost`, ECE `0.00318`, ROC-AUC `0.82859`).
- **Fairness Audit:** `Race` and `Ethnicity` are **not present** in UCI ID 891. On available attributes, `Sex` shows near-parity (`equalized_odds_diff` `0.00255`–`0.02021`), whereas `Age` (`0.19068`–`0.22752`) and `Income` (`0.17912`–`0.25587`) show large gaps.
- **Robustness:** At `20%` synthetic MCAR missingness, median imputation retains XGBoost ROC-AUC **`0.80229`** vs. **`0.78622`** (mean) and **`0.75511`** (constant zero).
- **SHAP Drivers (`n = 1,000`):** Top associations are `GenHlth` (`0.629449`), `HighBP` (`0.487628`), `BMI` (`0.414706`), `Age` (`0.396193`), and `HighChol` (`0.287511`).

---

## Engineering Decisions

- **Zero-overlap stratified splitting & untouched test vault:** Two-stage stratified `70 / 15 / 15` splitting (`create_stratified_splits`, `RANDOM_SEED = 42`) with explicit set-intersection assertions verifies zero index overlap (`177,576` train / `38,052` val / `38,052` untouched test); all model selection, calibration, fairness, MCAR stress-testing, and SHAP inspection run strictly on validation.
- **Leakage-free preprocessing & OOF post-hoc calibration:** Every estimator is wrapped in a scikit-learn `Pipeline` with `SimpleImputer(strategy="median")` (plus `StandardScaler` for logistic regression) fit strictly on `X_train`; post-hoc Sigmoid (Platt on clipped `[1e-6, 1 - 1e-6]` log-odds) and Isotonic calibrators run via 5-fold `StratifiedKFold` OOF CV so no sample is scored by a calibrator fit on itself.
- **Honest audit of data gaps & default-threshold failure:** Explicitly flags that `Race`/`Ethnicity` are absent from UCI ID 891 (limiting Fairlearn audits to `Sex`, `Age`, `Income`), documents `24,206` exact duplicate survey rows (`9.54%`) rather than silently dropping them, and exposes why high ROC-AUC (`0.82863`) still fails clinically at threshold `0.50` (`0.12335`–`0.16333` recall; `0.00000` min Age-group recall).
- **Explicit float casting & train-only imputation in MCAR stress tests:** `inject_mcar()` casts the `int64` feature matrix to `float` before NaN masking and evaluates `median`, `mean`, and `constant_zero` imputers fit exclusively on `X_train.astype(float)` against `focus_pipe.named_steps["clf"]`, preventing dtype errors and validation leakage.

---

## Project Structure

```text
.
├── .github/workflows/tests.yml
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── README.md
├── app/
│   └── streamlit_app.py
├── docs/
│   ├── limitations.md
│   ├── methodology.md
│   └── research_proposal.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_calibration.ipynb
│   ├── 04_fairness_analysis.ipynb
│   └── 05_robustness_explainability.ipynb
├── results/
│   ├── figures/                   # 8 PNGs extracted directly from notebooks
│   └── tables/                    # 8 verified CSVs + dataset_metadata.json
├── src/clincal/
│   ├── __init__.py
│   ├── data.py
│   ├── modeling.py
│   ├── calibration.py
│   ├── fairness.py
│   ├── robustness.py
│   └── explainability.py
└── tests/
    └── test_core.py
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive Streamlit research dashboard
streamlit run app/streamlit_app.py

# 3. Run the offline unit test suite
PYTHONPATH=src pytest -v
```

Trained `.joblib` models and `data/processed/` arrays generated by running the notebooks are excluded from version control via `.gitignore`.

---

## 1. UCI ID 891 Dataset & Split Summary

Fetched via `ucimlrepo.fetch_ucirepo(id=891)` with `RANDOM_SEED = 42` (`01_data_exploration.ipynb`).

| Attribute | Verified Value |
| :--- | :--- |
| Dataset Name | CDC Diabetes Health Indicators (UCI ID `891`) |
| Rows × Features | `253,680` × `21` (all `int64`, `0` missing values) |
| Duplicate Rows | `24,206` (`9.54%`) — retained and documented |
| Target Column | `Diabetes_binary` (`0`: `218,334` / `86.07%`; `1`: `35,346` / `13.93%`) |
| Present Demographics | `Sex` (2), `Age` (13), `Income` (8), `Education` (6) |
| Absent Demographics | `Race`, `Ethnicity` (not included in UCI ID 891) |
| Random Seed | `42` |

**Stratified 70 / 15 / 15 Split (zero index overlap verified):**

| split | n_samples | pct_total | positive_rate_pct |
| :--- | ---: | ---: | ---: |
| Train (70%) | 177,576 | 70.0 | 13.933 |
| Val (15%) | 38,052 | 15.0 | 13.934 |
| Test (15%) | 38,052 | 15.0 | 13.934 |

![Class balance for original and binary Diabetes_binary target](results/figures/01_class_balance.png)

---

## 2. Validation Model Comparison (Threshold = 0.50)

Source: [`results/tables/02_val_model_comparison.csv`](results/tables/02_val_model_comparison.csv) (`02_model_training.ipynb`).

| model | roc_auc | pr_auc | f1 | precision | recall | brier_score | ece | train_time_sec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `xgboost` | 0.82863 | 0.42744 | 0.25314 | 0.56234 | 0.16333 | 0.09699 | 0.00518 | 7.33 |
| `hist_gradient_boosting` | 0.82831 | 0.42675 | 0.24993 | 0.55971 | 0.16088 | 0.09702 | 0.00397 | 6.91 |
| `random_forest` | 0.82447 | 0.42518 | 0.20307 | 0.57419 | 0.12335 | 0.09752 | 0.00550 | 31.59 |
| `logistic_regression` | 0.82087 | 0.40388 | 0.24870 | 0.53692 | 0.16183 | 0.09920 | 0.01215 | 0.96 |

![Validation ROC and Precision-Recall curves](results/figures/02_val_roc_pr_curves.png)

---

## 3. Probability Calibration (5-Fold Out-of-Fold)

Source: [`results/tables/03_calibration_comparison.csv`](results/tables/03_calibration_comparison.csv) (`03_calibration.ipynb`, 10 equal-width bins).

| model | calibration | brier_score | ece | roc_auc | pr_auc |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `hist_gradient_boosting` | `isotonic` | 0.09714 | 0.00241 | 0.82706 | 0.42013 |
| `hist_gradient_boosting` | `sigmoid` | 0.09702 | 0.00336 | 0.82827 | 0.42656 |
| `hist_gradient_boosting` | `uncalibrated` | 0.09702 | 0.00397 | 0.82831 | 0.42675 |
| `logistic_regression` | `isotonic` | 0.09896 | 0.00295 | 0.81937 | 0.39634 |
| `logistic_regression` | `uncalibrated` | 0.09920 | 0.01215 | 0.82087 | 0.40388 |
| `logistic_regression` | `sigmoid` | 0.09920 | 0.01243 | 0.82082 | 0.40346 |
| `random_forest` | `isotonic` | 0.09767 | 0.00135 | 0.82285 | 0.41784 |
| `random_forest` | `sigmoid` | 0.09750 | 0.00366 | 0.82443 | 0.42487 |
| `random_forest` | `uncalibrated` | 0.09752 | 0.00550 | 0.82447 | 0.42518 |
| `xgboost` | `isotonic` | 0.09707 | 0.00232 | 0.82706 | 0.42144 |
| `xgboost` | `sigmoid` | 0.09697 | 0.00318 | 0.82859 | 0.42730 |
| `xgboost` | `uncalibrated` | 0.09699 | 0.00518 | 0.82863 | 0.42744 |

![Reliability diagrams across all four models](results/figures/03_reliability_diagrams.png)

---

## 4. Subgroup Fairness Summary (Fairlearn, Threshold = 0.50)

Source: [`results/tables/04_fairness_summary.csv`](results/tables/04_fairness_summary.csv) (`04_fairness_analysis.ipynb`). Only `Sex`, `Age`, and `Income` were evaluated because `Race` and `Ethnicity` are absent from UCI ID 891.

| model | sensitive_feature | n_groups | demographic_parity_diff | equalized_odds_diff | min_group_recall | max_group_recall | max_group_fpr |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_forest` | `Age` | 13 | 0.05468 | 0.19068 | 0.00000 | 0.19068 | 0.02908 |
| `hist_gradient_boosting` | `Age` | 13 | 0.07368 | 0.21560 | 0.00000 | 0.21560 | 0.04107 |
| `logistic_regression` | `Age` | 13 | 0.09344 | 0.21818 | 0.00000 | 0.21818 | 0.06396 |
| `xgboost` | `Age` | 13 | 0.08065 | 0.22752 | 0.00000 | 0.22752 | 0.04536 |
| `random_forest` | `Income` | 8 | 0.09900 | 0.17912 | 0.04588 | 0.22500 | 0.06684 |
| `xgboost` | `Income` | 8 | 0.12202 | 0.21308 | 0.07303 | 0.28611 | 0.08289 |
| `hist_gradient_boosting` | `Income` | 8 | 0.11945 | 0.21498 | 0.06835 | 0.28333 | 0.07932 |
| `logistic_regression` | `Income` | 8 | 0.13928 | 0.25587 | 0.05524 | 0.31111 | 0.09358 |
| `xgboost` | `Sex` | 2 | 0.00573 | 0.00255 | 0.16241 | 0.16435 | 0.02204 |
| `logistic_regression` | `Sex` | 2 | 0.00550 | 0.00405 | 0.15990 | 0.16395 | 0.02375 |
| `hist_gradient_boosting` | `Sex` | 2 | 0.00744 | 0.00458 | 0.15990 | 0.16197 | 0.02311 |
| `random_forest` | `Sex` | 2 | 0.00193 | 0.02021 | 0.11274 | 0.13295 | 0.01559 |

![Demographic parity and equalized odds differences](results/figures/04_fairness_gaps.png)

![Per-group recall breakdown for hist_gradient_boosting](results/figures/04_subgroup_recall.png)

---

## 5. Missing-Data Robustness (Synthetic MCAR, XGBoost)

Source: [`results/tables/05_robustness_results.csv`](results/tables/05_robustness_results.csv) (`05_robustness_explainability.ipynb`). Imputers were fit strictly on `X_train`.

| missingness_pct | imputation | roc_auc | pr_auc | brier_score |
| ---: | :--- | ---: | ---: | ---: |
| 0 | `median` | 0.82863 | 0.42744 | 0.09699 |
| 0 | `mean` | 0.82863 | 0.42744 | 0.09699 |
| 0 | `constant_zero` | 0.82863 | 0.42744 | 0.09699 |
| 5 | `median` | 0.82211 | 0.41475 | 0.09823 |
| 5 | `mean` | 0.81703 | 0.40959 | 0.09902 |
| 5 | `constant_zero` | 0.80908 | 0.40395 | 0.10008 |
| 10 | `median` | 0.81636 | 0.40308 | 0.09957 |
| 10 | `mean` | 0.80661 | 0.39386 | 0.10099 |
| 10 | `constant_zero` | 0.78847 | 0.37804 | 0.10371 |
| 20 | `median` | 0.80229 | 0.38301 | 0.10259 |
| 20 | `mean` | 0.78622 | 0.36653 | 0.10520 |
| 20 | `constant_zero` | 0.75511 | 0.33705 | 0.11035 |

![XGBoost robustness curves across MCAR missingness rates](results/figures/05_robustness_curves.png)

---

## 6. SHAP Explainability (XGBoost, `n = 1,000` Stratified Validation Subsample)

Source: [`results/tables/05_shap_feature_importance.csv`](results/tables/05_shap_feature_importance.csv) (`05_robustness_explainability.ipynb`). Only the top 10 features were displayed in notebook output; ranks 11–21 are intentionally omitted rather than fabricated.

| Rank | feature | mean_abs_shap |
| ---: | :--- | ---: |
| 1 | `GenHlth` | 0.629449 |
| 2 | `HighBP` | 0.487628 |
| 3 | `BMI` | 0.414706 |
| 4 | `Age` | 0.396193 |
| 5 | `HighChol` | 0.287511 |
| 6 | `Income` | 0.129165 |
| 7 | `Sex` | 0.129031 |
| 8 | `HeartDiseaseorAttack` | 0.068183 |
| 9 | `CholCheck` | 0.062145 |
| 10 | `HvyAlcoholConsump` | 0.060688 |

**Individual High-Risk Case:** Validation subsample index `25`, predicted probability **`0.8000`**, true label **`1`**.

![Global SHAP summary beeswarm plot](results/figures/05_shap_summary_beeswarm.png)

![Individual SHAP waterfall plot for high-risk validation case](results/figures/05_shap_waterfall_individual.png)

---

## Documentation

- [Methodology](docs/methodology.md) — Dataset provenance, exact hyperparameters, calibration, Fairlearn, MCAR, and SHAP protocols.
- [Limitations](docs/limitations.md) — Missing Race/Ethnicity, 9.54% duplicate rows, low recall at `0.50`, US BRFSS self-report bias, and correlation vs. causation.
- [Research Proposal](docs/research_proposal.md) — Problem framing, verified preliminary results, and roadmap for test-set evaluation and clinical extensions.
- [Notebooks](notebooks/) — Executed Colab notebooks (`01_data_exploration.ipynb` through `05_robustness_explainability.ipynb`).
