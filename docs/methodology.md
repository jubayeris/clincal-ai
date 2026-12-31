# Methodology

This document records the exact reproducible experimental protocol executed across notebooks [`01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb) through [`05_robustness_explainability.ipynb`](../notebooks/05_robustness_explainability.ipynb) and modularized under [`src/clincal/`](../src/clincal/).

---

## 1. Dataset Provenance & Auditing

- **Source:** UCI Machine Learning Repository, **CDC Diabetes Health Indicators** (**ID `891`**), fetched programmatically with `ucimlrepo.fetch_ucirepo(id=891)`. The underlying cohort comes from the 2015 U.S. CDC Behavioral Risk Factor Surveillance System (BRFSS) telephone survey.
- **Dimensions:** `253,680` records × `21` predictor columns + `1` target column (`Diabetes_binary`), all typed `int64` (`42.6 MB` in memory).
- **Missingness:** `0` missing values across all `22` columns.
- **Duplicate Handling:** `24,206` exact duplicate rows (`9.54%`) were detected via `df.duplicated().sum()`. Because survey responses are binned and categorical, exact matches can represent distinct respondents with identical profiles. Following notebook 01, duplicates were **retained and documented** rather than silently dropped; sensitivity evaluation on a deduplicated cohort is deferred to future work (see [limitations.md](limitations.md)).
- **Predictor Schema (21 features):**
  `HighBP`, `HighChol`, `CholCheck`, `BMI`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk`, `Sex`, `Age`, `Education`, `Income`.
- **Demographic Availability Audit:**
  - Present: `Sex` (`2` unique values: `[0, 1]`), `Age` (`13` unique values: `[1..13]`), `Income` (`8` unique values: `[1..8]`), `Education` (`6` unique values: `[1..6]`).
  - Absent: `Race`, `Ethnicity`, `race`, `ethnicity`.
- **Target Mapping:** Original target column `Diabetes_binary` contains `0` (`218,334`, `86.07%`) and `1` (`35,346`, `13.93%`). The pipeline applies `y_binary = (y_orig >= 1).astype(int)` so the helper code also handles three-class encodings (`0` = healthy, `1` = prediabetes, `2` = diabetes) consistently.

---

## 2. Leakage-Free Stratified Splitting

- **Seed:** `RANDOM_SEED = 42` (`numpy`, `sklearn`, and `xgboost`).
- **Two-Stage Stratified Split** (`src/clincal/data.py:create_stratified_splits`):
  1. `train_test_split(indices, y_binary, test_size=0.30, stratify=y_binary, random_state=42)` → `70%` train, `30%` temp.
  2. `train_test_split(temp_idx, y_temp, test_size=0.50, stratify=y_temp, random_state=42)` → `15%` validation, `15%` test.
- **Verification:** Explicit set-intersection assertions confirm zero index overlap across all three splits:
  - `Train (70%)`: `177,576` rows (`70.0%`), positive rate `13.933%`
  - `Val (15%)`: `38,052` rows (`15.0%`), positive rate `13.934%`
  - `Test (15%)`: `38,052` rows (`15.0%`), positive rate `13.934%` (**strictly untouched**)
- All model selection, calibration, fairness auditing, missingness stress testing, and SHAP inspection occurred exclusively on the validation split (`n = 38,052`).

---

## 3. Model Architectures & Hyperparameters

Every model is wrapped in a scikit-learn `Pipeline` starting with `SimpleImputer(strategy="median")` (`src/clincal/modeling.py:build_model_pipelines`) so preprocessing parameters are fit strictly on `X_train`:

| Model Key | Preprocessing | Estimator & Exact Hyperparameters (`random_state=42`) |
| :--- | :--- | :--- |
| `logistic_regression` | `SimpleImputer("median")` → `StandardScaler()` | `LogisticRegression(max_iter=1000, random_state=42)` |
| `random_forest` | `SimpleImputer("median")` | `RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42)` |
| `hist_gradient_boosting` | `SimpleImputer("median")` | `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=8, random_state=42)` |
| `xgboost` | `SimpleImputer("median")` | `XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=42)` |

*Note on Runtime Environment:* Executed Colab notebooks logged Python `3.13.18`, pandas `2.2.3`, and numpy `2.4.6` in `01_data_exploration.ipynb`.

---

## 4. Evaluation Metrics

All classification and discrimination metrics in `02_model_training.ipynb` were computed on the validation set (`n = 38,052`) at default threshold `0.50`:

- **Discrimination:** `roc_auc_score` (ROC-AUC) and `average_precision_score` (PR-AUC).
- **Thresholded Classification (`p >= 0.50`):** `f1_score`, `precision_score`, and `recall_score` with `zero_division=0`.
- **Proper Scoring Rule:** `brier_score_loss` (lower is better).
- **Expected Calibration Error (ECE):** 10 equal-width bins over `[0, 1]`, with the final bin closed on both ends (`[0.9, 1.0]`):
  $$\mathrm{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{n} \left| \bar{y}(B_b) - \bar{p}(B_b) \right|$$

---

## 5. Probability Calibration Protocol

In `03_calibration.ipynb` (`src/clincal/calibration.py`), two post-hoc calibrators were compared against uncalibrated probabilities using **5-fold stratified out-of-fold (OOF)** cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) on the validation predictions so no sample is scored by a calibrator fit on itself:

1. **Sigmoid (Platt) Scaling:** Clips probabilities to `[1e-6, 1 - 1e-6]`, computes log-odds $\log(p / (1 - p))$, and fits `LogisticRegression(solver="lbfgs")` on each training fold.
2. **Isotonic Regression:** Fits `IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")` on raw probabilities in each training fold.
3. **Evaluation:** Computes Brier score, 10-bin ECE, ROC-AUC, and PR-AUC on the full OOF predictions (`n = 38,052`), and plots 10-bin uniform reliability diagrams (`calibration_curve(..., strategy="uniform")`).

---

## 6. Subgroup Fairness Audit Protocol

In `04_fairness_analysis.ipynb` (`src/clincal/fairness.py`), fairness was audited across the three sensitive attributes present in UCI ID 891 (`Sex`, `Age`, `Income`) at classification threshold `0.50` using `fairlearn.metrics`:

- **Gap Metrics:** `demographic_parity_difference` and `equalized_odds_difference`.
- **Per-Group Metrics (`MetricFrame`):** `selection_rate`, `recall_tpr` (`recall_score(..., zero_division=0)`), `false_positive_rate`, and `count`.
- Summary outputs report `n_groups`, `demographic_parity_diff`, `equalized_odds_diff`, `min_group_recall`, `max_group_recall`, and `max_group_fpr`.
- Subgroup recall plots (`results/figures/04_subgroup_recall.png`) visualize `hist_gradient_boosting` per-group recall across `Sex`, `Age`, and `Income`.

---

## 7. Missing-Data Robustness Stress Test

In `05_robustness_explainability.ipynb` (`src/clincal/robustness.py`), robustness of the fitted `xgboost` pipeline was stress-tested against synthetic **Missing Completely At Random (MCAR)** corruption:

- **Corruption Rates:** `0%`, `5%`, `10%`, and `20%` applied independently across all validation feature entries using `np.random.default_rng(42)`.
- **Imputation Strategies (fit strictly on `X_train.astype(float)`):**
  - `median`: `SimpleImputer(strategy="median")`
  - `mean`: `SimpleImputer(strategy="mean")`
  - `constant_zero`: `SimpleImputer(strategy="constant", fill_value=0.0)`
- **Scoring:** Extracted `focus_pipe.named_steps["clf"]` predicts probabilities on each imputed validation matrix; reports `roc_auc`, `pr_auc`, and `brier_score`.

---

## 8. SHAP Explainability Protocol

In `05_robustness_explainability.ipynb` (`src/clincal/explainability.py`):

- **Subsample:** Stratified `n = 1,000` validation subsample (`train_test_split(..., train_size=1000, stratify=y_val, random_state=42)`), preprocessed with the fitted pipeline imputer.
- **Explainer:** `shap.TreeExplainer(focus_pipe.named_steps["clf"])`.
- **Global Explanation:** Beeswarm summary plot (`max_display=15`) and mean absolute SHAP ranking table (`results/tables/05_shap_feature_importance.csv` preserves the top 10 rows displayed in notebook output).
- **Local Explanation:** Waterfall plot (`max_display=12`) for the highest predicted-probability case in the 1,000-row subsample (`index = 25`, predicted probability `0.8000`, true label `1`).
