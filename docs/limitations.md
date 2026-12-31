# Limitations & Interpretive Guardrails

ClinCal AI is a research benchmark and is **not approved or validated for clinical decision-making**. Every result in this repository should be interpreted alongside the following limitations verified directly in the executed notebooks.

---

## 1. Missing Race and Ethnicity in UCI ID 891

Notebook [`01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb) explicitly checked for `Race`, `Ethnicity`, `race`, and `ethnicity`. **None of these columns exist in the UCI ID 891 extract.** Only `Sex` (`2` groups), `Age` (`13` groups), `Income` (`8` groups), and `Education` (`6` groups) are present.

- **Impact:** Fairlearn audits in [`04_fairness_analysis.ipynb`](../notebooks/04_fairness_analysis.ipynb) cover only `Sex`, `Age`, and `Income`. Racial and ethnic disparities—well documented in U.S. diabetes epidemiology and healthcare access—**cannot be detected, quantified, or mitigated** using this dataset alone.
- **Required Follow-Up:** Any clinical fairness claim requires external validation on cohorts with self-reported or EHR-recorded race and ethnicity.

---

## 2. Duplicate Rows (`24,206` / `9.54%`)

Exact duplicate detection across all `22` columns (`21` predictors + `Diabetes_binary`) identified **`24,206` duplicate rows (`9.54%` of `253,680` records)**.

- **Why They Occur:** Survey datasets with heavily binned/categorical indicators frequently yield identical feature-label tuples across distinct respondents.
- **Impact:** Duplicates were retained and documented rather than silently dropped. However, random stratified splitting allows exact feature-label tuples appearing in `Train (70%)` to also appear in `Val (15%)` or `Test (15%)`, which can slightly inflate apparent validation metrics—especially for high-capacity tree ensembles (`xgboost`, `random_forest`, `hist_gradient_boosting`).
- **Required Follow-Up:** Run a deduplicated split sensitivity audit comparing performance with and without exact duplicates removed prior to splitting.

---

## 3. Low Recall at Default Threshold `0.50`

Because only **`13.93%`** (`35,346 / 253,680`) of records are labeled positive, applying the default classification threshold `0.50` yields severe false-negative rates across every model on the validation set (`n = 38,052`):

| model | precision | recall | f1 |
| :--- | ---: | ---: | ---: |
| `xgboost` | 0.56234 | 0.16333 | 0.25314 |
| `hist_gradient_boosting` | 0.55971 | 0.16088 | 0.24993 |
| `random_forest` | 0.57419 | 0.12335 | 0.20307 |
| `logistic_regression` | 0.53692 | 0.16183 | 0.24870 |

- **Subgroup Compounding Effect:** At threshold `0.50`, **`min_group_recall` hits `0.00000`** for `Age` across **all four models**, and drops as low as **`0.04588` (`random_forest`)** to **`0.07303` (`xgboost`)** across `Income` groups (with `equalized_odds_diff` up to `0.25587` on `Income` for `logistic_regression` and `0.22752` on `Age` for `xgboost`).
- **Impact:** A model with strong ROC-AUC (`0.82863`) and low ECE (`0.00232` isotonic / `0.00318` sigmoid) is **still unusable as a screening classifier at threshold `0.50`**, missing roughly `84%–88%` of positive cases overall and `100%` of positive cases in at least one Age stratum.
- **Required Follow-Up:** Operating thresholds must be selected using prevalence-aware, cost-sensitive criteria (e.g., target sensitivity, Youden's J, or decision-curve net benefit) prior to evaluating subgroup fairness.

---

## 4. U.S. BRFSS Self-Report, Recall, and Sampling Bias

UCI ID 891 is derived from the **2015 U.S. CDC BRFSS telephone survey**:

- **Self-Report & Recall Error:** Diagnoses (`HighBP`, `HighChol`, `Stroke`, `HeartDiseaseorAttack`, `Diabetes_binary`), `BMI`, lifestyle indicators (`Fruits`, `Veggies`, `PhysActivity`, `Smoker`, `HvyAlcoholConsump`), and `GenHlth` are self-reported rather than verified by laboratory biomarkers (e.g., HbA1c, fasting plasma glucose, measured blood pressure).
- **Undiagnosed Diabetes:** Respondents who have diabetes or prediabetes but have not been diagnosed by a clinician are labeled `0`, introducing asymmetric label noise correlated with healthcare access (`AnyHealthcare`, `NoDocbcCost`, `CholCheck`, `Income`).
- **Temporal & Geographic Shift:** Survey data from 2015 U.S. adult telephone respondents may not generalize to contemporary populations, non-U.S. health systems, inpatient EHR cohorts, or younger/unreached populations.
- **No Survey Weights:** The UCI extract omits BRFSS complex sampling weights (`_LLCPWT`, strata, PSUs), so population-level prevalence and calibration estimates reflect the unweighted respondent sample.

---

## 5. Correlation vs. Causation

Model coefficients, tree splits, and **SHAP attributions** measure **predictive associations** within the observational BRFSS survey—**not causal effects**:

- Top SHAP features for `xgboost` (`n = 1,000` validation sample)—`GenHlth` (`0.629449`), `HighBP` (`0.487628`), `BMI` (`0.414706`), `Age` (`0.396193`), `HighChol` (`0.287511`), `Income` (`0.129165`), `Sex` (`0.129031`), `HeartDiseaseorAttack` (`0.068183`), `CholCheck` (`0.062145`), and `HvyAlcoholConsump` (`0.060688`)—reflect correlated risk factors, reverse causality, screening intensity, and confounding.
- For example, `CholCheck` can act as a proxy for healthcare utilization/diagnosis opportunity rather than a biological cause of diabetes, and `HvyAlcoholConsump` or `GenHlth` associations may reflect unmeasured confounders or behavioral changes following diagnosis.
- **Do not** interpret "what-if" edits to top SHAP features as actionable clinical interventions or causal risk reductions.

---

## 6. Additional Methodological Scope Notes

- **Synthetic MCAR vs. Real-World Missingness:** Notebook 05 injects Missing Completely At Random (MCAR) noise (`0%–20%`). Real clinical data typically exhibit Missing At Random (MAR) or Missing Not At Random (MNAR) patterns (e.g., lab tests ordered primarily for symptomatic patients), which degrade models differently than MCAR.
- **Validation-Only Metrics & Untouched Test Set:** All numbers reported across this repository come from the `15%` validation split (`n = 38,052`). The reserved `15%` test split (`n = 38,052`) has **not** been evaluated yet.
- **Truncated Notebook Outputs:** Full per-group fairness CSV (`04_fairness_subgroups.csv`) and SHAP ranks `11–21` were written to Colab's ephemeral runtime disk but not displayed in executed cell outputs; they are intentionally omitted rather than reconstructed without executing against the live dataset.
