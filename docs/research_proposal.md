# Research Proposal — ClinCal AI

**Title:** *Beyond Discrimination: Calibration, Subgroup Fairness, and Missingness-Resilient Evaluation of Tabular Clinical Risk Models*

---

## 1. Problem Statement & Clinical Motivation

Tabular machine learning models for chronic-disease risk screening are routinely benchmarked using aggregate discrimination metrics such as ROC-AUC alone. In clinical settings, however, a high ROC-AUC does not guarantee that:

1. Predicted probabilities match true observed event frequencies (**calibration**), which is essential for risk communication and shared decision-making.
2. Sensitivity and error rates are equitable across age, socioeconomic, sex, and racial/ethnic strata (**fairness**).
3. Performance remains stable when patient records contain missing inputs (**robustness**).
4. Explanations accurately convey association strength without misleading clinicians into causal interpretations (**explainability**).

**ClinCal AI** addresses this gap with an end-to-end, reproducible evaluation framework anchored on the UCI CDC Diabetes Health Indicators cohort (ID `891`, `253,680` rows, `21` predictors, `13.93%` positive rate).

---

## 2. Research Questions

- **RQ1 (Discrimination vs. Operating Point):** How strongly do gradient-boosted trees (`xgboost`, `hist_gradient_boosting`), bagged trees (`random_forest`), and linear baselines (`logistic_regression`) differ in ROC-AUC, PR-AUC, and threshold-`0.50` recall under `13.93%` class imbalance?
- **RQ2 (Calibration Trade-Offs):** Does 5-fold out-of-fold Isotonic Regression or Platt (Sigmoid) scaling achieve superior calibration (ECE, Brier score) without degrading ranking quality (ROC-AUC, PR-AUC)?
- **RQ3 (Subgroup Equity):** How do demographic parity and equalized odds gaps vary across `Sex`, `Age`, and `Income`—and how does missing `Race`/`Ethnicity` constrain equity claims?
- **RQ4 (Missing-Data Resilience):** Under controlled synthetic MCAR corruption (`0%–20%`), which train-only imputation strategy best preserves discrimination and probability calibration?
- **RQ5 (Feature Attribution Audit):** Which survey predictors drive individual and global `TreeExplainer` SHAP attributions, and how do those drivers interact with self-report and reverse-causality risks?

---

## 3. Preliminary Verified Validation Findings

All preliminary evidence comes strictly from the stratified `15%` validation split (`n = 38,052`; `15%` test split of `n = 38,052` remains locked and untouched):

- **Baseline Performance (`02_model_training.ipynb`):** `xgboost` leads ROC-AUC (`0.82863`), PR-AUC (`0.42744`), F1 (`0.25314`), and Brier (`0.09699`); `hist_gradient_boosting` is nearly tied (ROC-AUC `0.82831`, lowest baseline ECE `0.00397`); `logistic_regression` trains in `0.96s` with ROC-AUC `0.82087`. However, recall at threshold `0.50` is severely depressed across all models (`0.12335`–`0.16333`).
- **Calibration (`03_calibration.ipynb`):** Isotonic regression yields the lowest 10-bin ECE for every model (`random_forest`: `0.00135`, `xgboost`: `0.00232`, `hist_gradient_boosting`: `0.00241`, `logistic_regression`: `0.00295`). Sigmoid scaling preserves ranking better and achieves the lowest overall Brier score (`xgboost`: `0.09697`, ECE `0.00318`, ROC-AUC `0.82859`).
- **Fairness (`04_fairness_analysis.ipynb`):** `Sex` exhibits near-parity (`equalized_odds_diff` `0.00255` on `xgboost` to `0.02021` on `random_forest`). Large disparities emerge for `Age` (13 groups, `equalized_odds_diff` `0.19068`–`0.22752`, `min_group_recall = 0.00000` for every model) and `Income` (8 groups, `equalized_odds_diff` `0.17912`–`0.25587`). `Race` and `Ethnicity` are absent from UCI ID `891`.
- **Robustness (`05_robustness_explainability.ipynb`):** Under `20%` synthetic MCAR missingness, median imputation retains XGBoost ROC-AUC `0.80229` (PR-AUC `0.38301`, Brier `0.10259`), substantially outperforming mean (`0.78622`) and constant-zero (`0.75511`) imputation.
- **SHAP (`05_robustness_explainability.ipynb`):** On `n = 1,000` stratified validation rows, the top 5 drivers by mean `|SHAP|` are `GenHlth` (`0.629449`), `HighBP` (`0.487628`), `BMI` (`0.414706`), `Age` (`0.396193`), and `HighChol` (`0.287511`). Individual case index `25` yields `p = 0.8000` (true label `1`).

---

## 4. Proposed Extensions

1. **Cost-Sensitive Threshold Optimization & Decision-Curve Analysis (DCA):** Replace threshold `0.50` with pre-specified clinical screening operating points (e.g., fixed sensitivity targets and net-benefit curves across clinically plausible threshold probabilities) and quantify precision-recall trade-offs.
2. **Deduplicated Split Sensitivity Audit:** Repeat training and calibration after deduplicating the `24,206` exact duplicate rows (`9.54%`) prior to splitting, measuring the exact performance delta attributable to cross-split duplicate overlap.
3. **Fairness-Aware Post-Processing & Multi-Metric Auditing:** Re-run Fairlearn audits at calibrated, screening-relevant thresholds (to resolve the `0.00000` minimum Age-group recall artifact), add calibration-by-group (subgroup ECE/Brier), and benchmark Fairlearn `ThresholdOptimizer` trade-offs.
4. **Realistic MAR/MNAR Clinical Missingness:** Extend robustness evaluation beyond MCAR to structured missingness mechanisms (e.g., missing `CholCheck`, `BMI`, or `Income` conditioned on age, healthcare access, and cost barriers) and evaluate native missing-value handling in `HistGradientBoostingClassifier` and `XGBClassifier`.
5. **One-Shot Locked Test-Set Evaluation:** After freezing hyperparameters, calibration method, and screening thresholds, execute a single unedited evaluation pass on the reserved `38,052`-row test split with bootstrap `95%` confidence intervals.
6. **External Validation on Clinical EHR Cohorts:** Validate on de-identified EHR datasets containing **race/ethnicity**, laboratory-confirmed glycemic endpoints (HbA1c / fasting glucose), and longitudinal outcomes to directly resolve the primary limitations of BRFSS self-reports.

---

## 5. Reproducibility & Software Engineering Artifacts

The project packages its pipeline cleanly for peer review and replication:

- **Modular Python package:** [`src/clincal/`](../src/clincal/) (`data`, `modeling`, `calibration`, `fairness`, `robustness`, `explainability`).
- **Automated testing & CI:** Offline unit tests in [`tests/test_core.py`](../tests/test_core.py) executed on Python `3.11` and `3.12` via [`.github/workflows/tests.yml`](../.github/workflows/tests.yml).
- **Verified artifacts:** Extracted CSV tables and embedded PNG figures committed under `results/tables/` and `results/figures/`.
- **Interactive audit dashboard:** [`app/streamlit_app.py`](../app/streamlit_app.py) exposing every table, figure, and limitation.
- **Deterministic seeds:** `RANDOM_SEED = 42` applied across splits, models, OOF calibration folds, MCAR masks, and SHAP subsampling.

---

## 6. Ethical Considerations

- **No Clinical Deployment:** Predictions must not guide patient diagnosis, insurance decisions, or resource allocation without prospective clinical validation and regulatory review.
- **Equity Blind Spots:** Because `Race`/`Ethnicity` are unavailable in UCI ID `891`, reporting aggregate or `Sex`-only fairness metrics risks masking structural disparities.
- **Non-Causal Communication:** Risk dashboards and documentation explicitly distinguish statistical SHAP attributions from causal clinical interventions.

---

## 7. Proposed Milestones

| Phase | Deliverable | Exit Criterion |
| :--- | :--- | :--- |
| **Phase 1 (Complete)** | Reproducible UCI ID 891 baseline, calibration, Fairlearn, MCAR, and SHAP pipeline + package + dashboard + CI | All 5 notebooks executed; unit tests and dashboard verified |
| **Phase 2** | Deduplicated split audit, DCA/threshold tuning, and subgroup calibration | Quantified sensitivity delta and screening threshold protocol frozen |
| **Phase 3** | MAR/MNAR robustness benchmarking and fairness post-processing | Robustness & fairness Pareto frontiers reported on validation set |
| **Phase 4** | Locked one-shot evaluation on `38,052`-row test split + bootstrap 95% CIs | Reproducible final report and archival release |
| **Phase 5** | External EHR validation with Race/Ethnicity & lab-confirmed labels | Cross-cohort calibration drift and equity report |
