"""
Validation Module

Handles statistical validation (Wald test, LRT, etc.).
"""

import logging
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


def wald_test(
    result: sm.Logit,
    alpha: float = 0.05
) -> Dict[str, Dict[str, any]]:
    """
    Performs Wald test for individual coefficient significance.
    
    Args:
        result: Fitted Logit model result.
        alpha: Significance level (default: 0.05).
        
    Returns:
        Dictionary with Wald test results for each coefficient:
        {
            "feature": {
                "coefficient": value,
                "std_error": value,
                "z_value": value,
                "p_value": value,
                "significant": bool
            }
        }
    """
    wald_results = {}
    
    for param in result.params.index:
        wald_results[param] = {
            "coefficient": result.params[param],
            "std_error": result.bse[param],
            "z_value": result.tvalues[param],
            "p_value": result.pvalues[param],
            "significant": result.pvalues[param] < alpha
        }
    
    return wald_results


def likelihood_ratio_test(
    result: sm.Logit
) -> Dict[str, float]:
    """
    Extracts Likelihood Ratio Test results.
    
    Args:
        result: Fitted Logit model result.
        
    Returns:
        Dictionary with LRT results:
        {
            "llr": Likelihood ratio statistic,
            "llr_pvalue": p-value,
            "df": Degrees of freedom
        }
    """
    return {
        "llr": result.llr,
        "llr_pvalue": result.llr_pvalue,
        "df": result.df_model
    }


def check_multicollinearity(
    X: pd.DataFrame
) -> Dict[str, float]:
    """
    Checks for multicollinearity using Variance Inflation Factor (VIF).
    
    Args:
        X: DataFrame of independent variables.
        
    Returns:
        Dictionary with VIF for each feature.
        Values > 5 indicate moderate multicollinearity.
        Values > 10 indicate severe multicollinearity.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    
    vif_data = {}
    
    try:
        for col in X.columns:
            vif = variance_inflation_factor(X.values, X.columns.get_loc(col))
            vif_data[col] = vif
    except Exception as e:
        logger.warning(f"Could not compute VIF: {e}")
        # Return empty dict if VIF computation fails
        return {}
    
    return vif_data


def validate_model(
    result: sm.Logit,
    X: pd.DataFrame,
    alpha: float = 0.05
) -> Dict[str, any]:
    """
    Performs comprehensive model validation.
    
    Args:
        result: Fitted Logit model result.
        X: DataFrame of independent variables.
        alpha: Significance level (default: 0.05).
        
    Returns:
        Dictionary containing:
        - "wald_test": Individual coefficient tests
        - "likelihood_ratio_test": Overall model test
        - "multicollinearity": VIF scores
        - "model_fit": McFadden's R-squared
    """
    validation = {
        "wald_test": wald_test(result, alpha),
        "likelihood_ratio_test": likelihood_ratio_test(result),
        "multicollinearity": check_multicollinearity(X),
        "model_fit": {
            "prsquared": result.prsquared,
            "is_good_fit": result.prsquared > 0.2  # Rule of thumb for pseudo R²
        }
    }
    
    return validation


def get_significant_predictors(
    wald_results: Dict[str, Dict[str, any]],
    alpha: float = 0.05
) -> List[str]:
    """
    Identifies significant predictors based on Wald test.
    
    Args:
        wald_results: Dictionary from wald_test().
        alpha: Significance level (default: 0.05).
        
    Returns:
        List of feature names with p-value < alpha.
    """
    return [
        feature for feature, data in wald_results.items()
        if data["p_value"] < alpha and feature != "const"
    ]
