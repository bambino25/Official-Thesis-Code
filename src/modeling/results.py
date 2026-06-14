"""
Results Module

Consolidates and saves model results.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats

logger = logging.getLogger(__name__)


def box_tidwell_test(
    result: sm.Logit,
    linear_vars: List[str]
) -> Dict[str, any]:
    """
    Manually implements the Box-Tidwell test for linearity assumption.
    
    The Box-Tidwell test adds interaction terms between each continuous variable
    and its natural log, then performs a likelihood ratio test to check if the
    interaction terms are jointly zero.
    
    H0: The relationship is linear (interaction coefficients = 0)
    H1: The relationship is non-linear (at least one interaction coefficient != 0)
    
    Args:
        result: Fitted statsmodels Logit result object.
        linear_vars: List of continuous variable names to test.
        
    Returns:
        Dictionary containing test results:
        {
            'test_statistic': float,
            'p_value': float,
            'df': int,
            'null_llf': float,
            'alternative_llf': float,
            'individual_results': Dict[str, Dict]  # Per-variable results
        }
    """
    # Get the original design matrix and response
    X = result.model.exog
    y = result.model.endog
    
    # Get column names (excluding intercept)
    all_cols = result.model.exog_names
    
    # Find the indices of the linear variables we want to test
    # The design matrix includes an intercept as the first column
    var_indices = {}
    for var in linear_vars:
        if var in all_cols:
            var_indices[var] = all_cols.index(var)
    
    if not var_indices:
        raise ValueError(f"None of the specified variables {linear_vars} found in model")
    
    # Create interaction terms: X * ln(X) for each linear variable
    # We need to get the actual values from the design matrix
    X_df = pd.DataFrame(X, columns=all_cols)
    
    interaction_terms = {}
    for var, idx in var_indices.items():
        col_values = X_df[var]
        # Avoid log(0) or log(negative) - replace with small positive value
        col_values_safe = col_values.copy()
        col_values_safe[col_values_safe <= 0] = 1e-10
        interaction_terms[f"{var}_log"] = col_values_safe * np.log(col_values_safe)
    
    if not interaction_terms:
        raise ValueError("Could not create interaction terms")
    
    # Create augmented design matrix with interaction terms
    X_augmented = X_df.copy()
    for name, values in interaction_terms.items():
        X_augmented[name] = values.values
    
    # Add constant (intercept) - it's already in X
    X_augmented_with_const = sm.add_constant(X_augmented)
    
    # Fit augmented model
    augmented_model = sm.Logit(y, X_augmented_with_const)
    augmented_result = augmented_model.fit(disp=0)
    
    # Perform likelihood ratio test
    # H0: interaction coefficients are all zero
    # We need to create a restricted model where interaction terms are forced to zero
    # This is equivalent to comparing the original model with the augmented model
    
    null_llf = result.llf
    alternative_llf = augmented_result.llf
    
    # Degrees of freedom = number of interaction terms
    df = len(interaction_terms)
    
    # Likelihood ratio test statistic = 2 * (ll_alt - ll_null)
    lr_statistic = 2 * (alternative_llf - null_llf)
    
    # p-value from chi-square distribution
    p_value = 1 - stats.chi2.cdf(lr_statistic, df)
    
    # Individual variable tests (Wald test on each interaction term)
    individual_results = {}
    for var in interaction_terms.keys():
        if var in augmented_result.params:
            coef = augmented_result.params[var]
            std_err = augmented_result.bse[var]
            t_stat = coef / std_err if std_err > 0 else 0
            p_val = 2 * (1 - stats.norm.cdf(abs(t_stat))) if std_err > 0 else 1.0
            individual_results[var] = {
                'coefficient': coef,
                'std_error': std_err,
                't_statistic': t_stat,
                'p_value': p_val
            }
    
    return {
        'test_statistic': lr_statistic,
        'p_value': p_value,
        'df': df,
        'null_llf': null_llf,
        'alternative_llf': alternative_llf,
        'individual_results': individual_results,
        'null_model_llf': null_llf,
        'augmented_model_llf': alternative_llf
    }


def generate_results_table(
    all_results: Dict[str, Dict[str, any]],
    models: List[str]
) -> pd.DataFrame:
    """
    Generates a consolidated results table for all models.
    
    Args:
        all_results: Dictionary of results for each model.
                     Structure: {model_key: {result, coefficients, odds_ratios, stats}}
        models: List of model names to include.
        
    Returns:
        DataFrame with consolidated results.
    """
    rows = []
    
    for model_key in models:
        if model_key not in all_results:
            continue
            
        result_data = all_results[model_key]
        coefficients = result_data["coefficients"]
        odds_ratios = result_data["odds_ratios"]
        stats = result_data["stats"]
        
        # Extract data for each feature
        for feature in ["TH_scaled", "CV_scaled", "GR_scaled"]:
            if feature in coefficients["params"]:
                row = {
                    "Model": model_key,
                    "Feature": feature,
                    "Coefficient": coefficients["params"][feature],
                    "Std_Error": coefficients["bse"][feature],
                    "P_Value": coefficients["pvalues"][feature],
                    "Odds_Ratio": odds_ratios["odds_ratios"][feature],
                    "OR_Lower": odds_ratios["conf_int_or"][feature][0],
                    "OR_Upper": odds_ratios["conf_int_or"][feature][1],
                    "McFadden_R2": stats["prsquared"],
                    "LLR_P_Value": stats["llr_pvalue"],
                    "N_Obs": int(stats["nobs"])
                }
                rows.append(row)
            else:
                # Feature not present (e.g., CV was skipped)
                logger.warning(f"Feature {feature} not found in coefficients for {model_key}")
    
    return pd.DataFrame(rows)


def save_results(
    results_df: pd.DataFrame,
    output_path: str = "outputs/results.csv"
) -> None:
    """
    Saves results DataFrame to CSV.
    
    Args:
        results_df: DataFrame containing consolidated results.
        output_path: Path to save the CSV file.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    logger.info(f"Saved results to: {output_path}")


def save_model_summary(
    result: any,
    model_name: str,
    output_dir: str = "outputs"
) -> None:
    """
    Saves detailed model summary to a text file.
    
    Args:
        result: Fitted statsmodels result object.
        model_name: Name of the model.
        output_dir: Directory to save the summary.
    """
    output_path = Path(output_dir) / f"summary_{model_name}.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        f.write(f"Model Summary: {model_name}\n")
        f.write("=" * 80 + "\n")
        f.write(result.summary().as_text())
    
    logger.info(f"Saved model summary to: {output_path}")


def save_marginal_effects_summary(
    result: any,
    model_name: str,
    output_dir: str = "outputs/marginal_effects"
) -> None:
    """
    Saves marginal effects summary to a text file.
    Uses get_margeff(at='overall', method='dydx') for average marginal effects.
    
    Args:
        result: Fitted statsmodels Logit result object.
        model_name: Name of the model.
        output_dir: Directory to save the marginal effects summary.
    """
    output_path = Path(output_dir) / f"marginal_effects_{model_name}.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Compute average marginal effects
        marginal_effects = result.get_margeff(at='overall', method='dydx')
        
        with open(output_path, "w") as f:
            f.write(f"Marginal Effects Summary: {model_name}\n")
            f.write("=" * 80 + "\n")
            f.write(marginal_effects.summary().as_text())
        
        logger.info(f"Saved marginal effects to: {output_path}")
    except Exception as e:
        logger.warning(f"Could not save marginal effects for {model_name}: {e}")


def save_box_tidwell_test(
    result: any,
    pairs_df: pd.DataFrame,
    model_name: str,
    output_dir: str = "outputs/box_tidwell"
) -> None:
    """
    Saves Box-Tidwell test results to a text file.
    Tests for linearity between continuous independent variables and log-odds of dependent variable.
    
    Uses a manual implementation of the Box-Tidwell test since statsmodels 0.14.6
    doesn't include it (it was added in 0.15.0).
    
    Args:
        result: Fitted statsmodels Logit result object.
        pairs_df: DataFrame containing the original (unscaled) feature columns.
        model_name: Name of the model.
        output_dir: Directory to save the Box-Tidwell test results.
    """
    output_path = Path(output_dir) / f"box_tidwell_{model_name}.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Get the unscaled feature columns that were used in the model
        # The model uses scaled features, but Box-Tidwell needs the original continuous variables
        unscaled_features = ["TH_scaled", "CV_scaled", "GR_scaled"]
        available_unscaled = [f for f in unscaled_features if f in pairs_df.columns]
        
        if not available_unscaled:
            logger.warning(f"No scaled features found for Box-Tidwell test for {model_name}")
            return
        
        # Run the manual Box-Tidwell test
        bt_test = box_tidwell_test(result, available_unscaled)
        
        with open(output_path, "w") as f:
            f.write(f"Box-Tidwell Test for Linearity: {model_name}\n")
            f.write("=" * 80 + "\n")
            f.write(f"Testing variables: {available_unscaled}\n")
            f.write("\n")
            f.write("Null Hypothesis: The relationship is linear\n")
            f.write("Alternative Hypothesis: The relationship is non-linear\n")
            f.write("\n")
            f.write("=" * 80 + "\n")
            f.write("Overall Test Results:\n")
            f.write("=" * 80 + "\n")
            f.write(f"Likelihood Ratio Test Statistic: {bt_test['test_statistic']:.4f}\n")
            f.write(f"Degrees of Freedom: {bt_test['df']}\n")
            f.write(f"P-value: {bt_test['p_value']:.6f}\n")
            f.write(f"Null Model Log-Likelihood: {bt_test['null_llf']:.4f}\n")
            f.write(f"Augmented Model Log-Likelihood: {bt_test['alternative_llf']:.4f}\n")
            f.write("\n")
            
            f.write("=" * 80 + "\n")
            f.write("Individual Variable Results:\n")
            f.write("=" * 80 + "\n")
            
            for var, var_result in bt_test['individual_results'].items():
                f.write(f"\nVariable: {var}\n")
                f.write(f"  Coefficient: {var_result['coefficient']:.6f}\n")
                f.write(f"  Std Error: {var_result['std_error']:.6f}\n")
                f.write(f"  T-statistic: {var_result['t_statistic']:.4f}\n")
                f.write(f"  P-value: {var_result['p_value']:.6f}\n")
            
            f.write("\n")
            f.write("=" * 80 + "\n")
            f.write("Interpretation:\n")
            if bt_test['p_value'] < 0.05:
                f.write("REJECT H0: Evidence of non-linear relationship\n")
            else:
                f.write("FAIL TO REJECT H0: No evidence of non-linear relationship\n")
        
        logger.info(f"Saved Box-Tidwell test to: {output_path}")
    except Exception as e:
        logger.warning(f"Could not save Box-Tidwell test for {model_name}: {e}")
        import traceback
        logger.warning(f"Traceback: {traceback.format_exc()}")


def save_box_tidwell_summary_csv(
    all_results: Dict[str, Dict[str, any]],
    models: List[str],
    all_pairs: Optional[Dict[str, pd.DataFrame]] = None,
    output_path: str = "outputs/box_tidwell_summary.csv"
) -> None:
    """
    Saves a consolidated CSV summary of Box-Tidwell test results.
    
    Args:
        all_results: Dictionary of results for each model.
        models: List of model names.
        all_pairs: Dictionary of pairs DataFrames for each scenario.
        output_path: Path to save the CSV file.
    """
    rows = []
    
    if all_pairs is None:
        logger.warning("No pairs data provided, skipping Box-Tidwell summary CSV")
        return
    
    for model_name in models:
        if model_name not in all_results:
            continue
        
        # Extract scenario and LLM name
        parts = model_name.split("_")
        if len(parts) >= 2:
            scenario_name = parts[0]
            llm_name = "_".join(parts[1:])
        else:
            scenario_name = model_name
            llm_name = "unknown"
        
        if scenario_name not in all_pairs:
            continue
        
        pairs_df = all_pairs[scenario_name]
        result = all_results[model_name]["result"]
        
        try:
            # Run Box-Tidwell test
            unscaled_features = ["TH_scaled", "CV_scaled", "GR_scaled"]
            available_unscaled = [f for f in unscaled_features if f in pairs_df.columns]
            
            if not available_unscaled:
                logger.warning(f"No scaled features for Box-Tidwell test for {model_name}")
                continue
            
            bt_test = box_tidwell_test(result, available_unscaled)
            
            # Overall test result
            overall_linear = "Linear" if bt_test['p_value'] >= 0.05 else "Non-linear"
            
            # Individual variable results
            for var, var_result in bt_test['individual_results'].items():
                var_linear = "Linear" if var_result['p_value'] >= 0.05 else "Non-linear"
                
                row = {
                    "Scenario": scenario_name,
                    "LLM": llm_name,
                    "Variable": var.replace("_log", ""),  # Remove _log suffix
                    "Overall_Test_Statistic": bt_test['test_statistic'],
                    "Overall_DF": bt_test['df'],
                    "Overall_P_Value": bt_test['p_value'],
                    "Overall_Conclusion": overall_linear,
                    "Variable_Coefficient": var_result['coefficient'],
                    "Variable_Std_Error": var_result['std_error'],
                    "Variable_T_Statistic": var_result['t_statistic'],
                    "Variable_P_Value": var_result['p_value'],
                    "Variable_Conclusion": var_linear,
                    "Null_LL": bt_test['null_llf'],
                    "Augmented_LL": bt_test['alternative_llf']
                }
                rows.append(row)
                
        except Exception as e:
            logger.warning(f"Could not compute Box-Tidwell for {model_name}: {e}")
    
    if rows:
        summary_df = pd.DataFrame(rows)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_path, index=False)
        logger.info(f"Saved Box-Tidwell summary CSV to: {output_path}")


def save_all_results(
    all_results: Dict[str, Dict[str, any]],
    models: List[str],
    all_pairs: Optional[Dict[str, pd.DataFrame]] = None
) -> None:
    """
    Saves all results (consolidated table + individual summaries + marginal effects + Box-Tidwell test).
    
    Args:
        all_results: Dictionary of results for each model.
        models: List of model names.
        all_pairs: Dictionary of pairs DataFrames for each scenario (needed for Box-Tidwell test).
    """
    # Save consolidated results
    results_df = generate_results_table(all_results, models)
    save_results(results_df)
    
    # Save Box-Tidwell summary CSV
    if all_pairs is not None:
        save_box_tidwell_summary_csv(all_results, models, all_pairs)
    
    # Save individual summaries, marginal effects, and Box-Tidwell tests
    for model_name in models:
        if model_name in all_results:
            save_model_summary(
                all_results[model_name]["result"],
                model_name
            )
            save_marginal_effects_summary(
                all_results[model_name]["result"],
                model_name
            )
            
            # Save Box-Tidwell test if pairs data is available
            if all_pairs is not None:
                # Extract scenario name from model_name (format: "scenario_model")
                scenario_name = model_name.split("_")[0]
                if scenario_name in all_pairs:
                    pairs_df = all_pairs[scenario_name]
                    save_box_tidwell_test(
                        all_results[model_name]["result"],
                        pairs_df,
                        model_name
                    )
    
    logger.info("Saved all results")
