"""ClinCal AI — clinical risk calibration, fairness, robustness, and XAI package."""

from .calibration import (
    compare_calibration_methods,
    compute_ece,
    isotonic_calibrate_oof,
    sigmoid_calibrate_oof,
)
from .data import (
    CANDIDATE_DEMOGRAPHIC_COLUMNS,
    DEFAULT_RANDOM_SEED,
    FEATURE_COLUMNS,
    SENSITIVE_COLUMNS,
    UCI_DIABETES_ID,
    binarize_target,
    create_stratified_splits,
    inspect_demographics,
    load_split_indices,
    load_uci_diabetes,
    save_split_indices,
    summarize_splits,
    verify_no_split_overlap,
)
from .explainability import (
    compute_tree_shap,
    prepare_shap_sample,
    select_highest_risk_case,
)
from .fairness import (
    evaluate_models_fairness,
    evaluate_subgroup_fairness,
)
from .modeling import (
    build_model_pipelines,
    evaluate_predictions,
    train_and_evaluate_models,
)
from .robustness import (
    evaluate_missingness_robustness,
    fit_imputers,
    inject_mcar,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "UCI_DIABETES_ID",
    "DEFAULT_RANDOM_SEED",
    "FEATURE_COLUMNS",
    "CANDIDATE_DEMOGRAPHIC_COLUMNS",
    "SENSITIVE_COLUMNS",
    "binarize_target",
    "load_uci_diabetes",
    "create_stratified_splits",
    "verify_no_split_overlap",
    "summarize_splits",
    "inspect_demographics",
    "save_split_indices",
    "load_split_indices",
    "build_model_pipelines",
    "evaluate_predictions",
    "train_and_evaluate_models",
    "compute_ece",
    "sigmoid_calibrate_oof",
    "isotonic_calibrate_oof",
    "compare_calibration_methods",
    "evaluate_subgroup_fairness",
    "evaluate_models_fairness",
    "inject_mcar",
    "fit_imputers",
    "evaluate_missingness_robustness",
    "prepare_shap_sample",
    "compute_tree_shap",
    "select_highest_risk_case",
]
