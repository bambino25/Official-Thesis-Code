# Modeling Module
# Logistic regression, statistical validation, and results consolidation.

from .regression import (
    fit_logistic_regression,
    extract_coefficients,
    compute_odds_ratios,
    get_model_stats,
    fit_model_for_llm
)
from .validation import (
    wald_test,
    likelihood_ratio_test,
    check_multicollinearity,
    validate_model,
    get_significant_predictors
)
from .results import (
    generate_results_table,
    save_results,
    save_model_summary,
    save_all_results,
    save_marginal_effects_summary,
    save_box_tidwell_test,
    save_box_tidwell_summary_csv,
    box_tidwell_test
)

__all__ = [
    # Regression
    "fit_logistic_regression", "extract_coefficients", 
    "compute_odds_ratios", "get_model_stats", "fit_model_for_llm",
    # Validation
    "wald_test", "likelihood_ratio_test", "check_multicollinearity",
    "validate_model", "get_significant_predictors",
    # Results
    "generate_results_table", "save_results", "save_model_summary", "save_all_results", 
    "save_marginal_effects_summary", "save_box_tidwell_test", "save_box_tidwell_summary_csv", "box_tidwell_test"
]
