"""
Regression Module

Handles logistic regression modeling with statsmodels.
"""

import logging
import random
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


def undersample_majority_class(
    X: pd.DataFrame,
    y: pd.Series,
    drop_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Randomly drops a proportion of the majority class (0s/non-matches) to address class imbalance.
    
    Args:
        X: DataFrame of independent variables (features).
        y: Series of dependent variable (binary labels).
        drop_ratio: Proportion of majority class to drop (default: 0.8 = drop 80%).
        
    Returns:
        Tuple of (undersampled_X, undersampled_y) with balanced classes.
    """
    # Count class distribution
    class_counts = y.value_counts()
    majority_class = class_counts.idxmax()
    minority_class = class_counts.idxmin()
    
    logger.info(f"Original class distribution: {dict(class_counts)}")
    
    if majority_class == 1:
        logger.warning("Majority class is 1 (matches), but we expect 0 (non-matches) to be majority")
    
    # Get indices of majority class (0s/non-matches)
    majority_indices = y[y == majority_class].index.tolist()
    minority_indices = y[y == minority_class].index.tolist()
    
    # Calculate how many majority samples to keep
    n_minority = len(minority_indices)
    n_majority = len(majority_indices)
    n_to_keep = int(n_majority * (1 - drop_ratio))
    
    # Ensure we keep at least as many majority as minority
    n_to_keep = max(n_to_keep, n_minority)
    
    # Randomly sample majority indices to keep
    random.seed(42)  # For reproducibility
    sampled_majority_indices = random.sample(majority_indices, n_to_keep)
    
    # Combine indices
    all_kept_indices = sampled_majority_indices + minority_indices
    
    # Undersample
    X_undersampled = X.loc[all_kept_indices]
    y_undersampled = y.loc[all_kept_indices]
    
    # Shuffle to avoid ordering effects
    combined = pd.concat([X_undersampled, y_undersampled], axis=1)
    combined = combined.sample(frac=1, random_state=42)
    X_undersampled = combined[X.columns]
    y_undersampled = combined[y.name]
    
    new_class_counts = y_undersampled.value_counts()
    logger.info(f"Undersampled class distribution: {dict(new_class_counts)}")
    
    return X_undersampled, y_undersampled


def fit_logistic_regression(
    X: pd.DataFrame,
    y: pd.Series,
    cov_type: str = "HC0"
) -> sm.Logit:
    """
    Fits a logistic regression model with robust standard errors.
    
    Args:
        X: DataFrame of independent variables (features).
        y: Series of dependent variable (binary labels).
        cov_type: Type of covariance matrix for robust standard errors.
                  Default: "HC0" (Hubert-White sandwich estimator).
        
    Returns:
        Fitted Logit model.
    """
    # Add constant (intercept)
    X_with_const = sm.add_constant(X)
    
    # Fit model
    model = sm.Logit(y, X_with_const)
    result = model.fit(cov_type=cov_type)
    
    return result


def extract_coefficients(
    result: sm.Logit
) -> Dict[str, Dict[str, float]]:
    """
    Extracts coefficients, standard errors, p-values, and confidence intervals.
    
    Args:
        result: Fitted Logit model result.
        
    Returns:
        Dictionary with coefficient information:
        {
            "params": {"feature": coefficient},
            "bse": {"feature": std_error},
            "pvalues": {"feature": p_value},
            "conf_int": {"feature": (lower, upper)}
        }
    """
    # Convert conf_int DataFrame to dict of tuples
    # conf_int() returns a DataFrame with features as index and [0, 1] as columns
    conf_int_df = result.conf_int()
    conf_int_dict = {}
    for feature in conf_int_df.index:
        conf_int_dict[feature] = (conf_int_df.loc[feature, 0], conf_int_df.loc[feature, 1])
    
    return {
        "params": result.params.to_dict(),
        "bse": result.bse.to_dict(),
        "pvalues": result.pvalues.to_dict(),
        "conf_int": conf_int_dict
    }


def compute_odds_ratios(
    result: sm.Logit
) -> Dict[str, Dict[str, float]]:
    """
    Computes odds ratios and their confidence intervals.
    
    Args:
        result: Fitted Logit model result.
        
    Returns:
        Dictionary with odds ratio information:
        {
            "odds_ratios": {"feature": odds_ratio},
            "conf_int_or": {"feature": (lower, upper)}
        }
    """
    # Exponentiate coefficients for odds ratios
    odds_ratios = np.exp(result.params)
    
    # Convert conf_int DataFrame to dict of tuples
    # conf_int() returns a DataFrame with features as index and [0, 1] as columns
    conf_int_or_df = np.exp(result.conf_int())
    conf_int_or_dict = {}
    for feature in conf_int_or_df.index:
        conf_int_or_dict[feature] = (conf_int_or_df.loc[feature, 0], conf_int_or_df.loc[feature, 1])
    
    return {
        "odds_ratios": odds_ratios.to_dict(),
        "conf_int_or": conf_int_or_dict
    }


def get_model_stats(
    result: sm.Logit
) -> Dict[str, float]:
    """
    Extracts model statistics (pseudo R-squared, LLR p-value, etc.).
    
    Args:
        result: Fitted Logit model result.
        
    Returns:
        Dictionary with model statistics:
        {
            "prsquared": McFadden's pseudo R-squared,
            "llr_pvalue": Likelihood Ratio Test p-value,
            "llf": Log-likelihood,
            "nobs": Number of observations
        }
    """
    return {
        "prsquared": result.prsquared,
        "llr_pvalue": result.llr_pvalue,
        "llf": result.llf,
        "nobs": result.nobs
    }


def fit_model_for_llm(
    pairs_df: pd.DataFrame,
    llm_column: str,
    feature_columns: List[str] = ["TH", "CV", "GR"],
    undersample: bool = True,
    drop_ratio: float = 0.8
) -> Dict[str, any]:
    """
    Fits a logistic regression model for a specific LLM's labels.
    
    Args:
        pairs_df: DataFrame with pairs and features.
        llm_column: Name of the column containing LLM labels (e.g., "y_openai").
        feature_columns: List of feature column names to use.
        undersample: Whether to apply case-control under-sampling (default: True).
        drop_ratio: Proportion of majority class (0s) to drop (default: 0.8 = 80%).
        
    Returns:
        Dictionary containing:
        - "result": Fitted model result
        - "coefficients": Extracted coefficients
        - "odds_ratios": Computed odds ratios
        - "stats": Model statistics
        - "n_original": Original number of observations
        - "n_undersampled": Number of observations after under-sampling (if applied)
    """
    if llm_column not in pairs_df.columns:
        raise ValueError(f"Column {llm_column} not found in DataFrame")
    
    for col in feature_columns:
        if col not in pairs_df.columns:
            raise ValueError(f"Feature column {col} not found in DataFrame")
    
    # Prepare data
    X = pairs_df[feature_columns]
    y = pairs_df[llm_column]
    
    n_original = len(X)
    logger.info(f"Original data for {llm_column}: {n_original} observations")
    
    # Apply under-sampling to address class imbalance
    if undersample:
        X, y = undersample_majority_class(X, y, drop_ratio=drop_ratio)
        n_undersampled = len(X)
        logger.info(f"After under-sampling: {n_undersampled} observations")
    else:
        n_undersampled = n_original
    
    logger.info(f"Fitting model for {llm_column} with {len(X)} observations")
    
    # Fit model
    result = fit_logistic_regression(X, y)
    
    # Extract results
    coefficients = extract_coefficients(result)
    odds_ratios = compute_odds_ratios(result)
    stats = get_model_stats(result)
    
    return {
        "result": result,
        "coefficients": coefficients,
        "odds_ratios": odds_ratios,
        "stats": stats,
        "n_original": n_original,
        "n_undersampled": n_undersampled
    }
