"""
Visualization Script for Semantic Heterogeneity Analysis

Creates visualizations for the thesis RQ1 analysis:
1. Correlation Matrix Heatmap of the Indicators
2. Forest Plot of Odds Ratios
3. Marginal Effects Plot
4. McFadden's Pseudo R^2 Comparison Bar Chart
5. LLM Predictions stacked bar chart
6. LLM Predictions by Scenario

Usage:
    python src/visualization/visualize.py

Output:
    All visualizations are saved to outputs/vis/ directory.
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Ensure output directory exists
OUTPUT_DIR = Path("outputs/vis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set style for all plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16


def parse_summary_files():
    """Parse summary text files to extract regression results."""
    import re
    import glob
    
    rows = []
    summary_files = glob.glob('outputs/summary_*.txt')
    
    for filepath in summary_files:
        with open(filepath) as f:
            content = f.read()
        
        # Extract model name from filename
        basename = os.path.basename(filepath)
        name_part = basename[8:-4]  # Remove 'summary_' and '.txt'
        parts = name_part.split('_')
        
        if len(parts) < 2:
            continue
        
        scenario = parts[0]
        model = parts[1]
        
        # Find the Pseudo R-squ line
        r2_match = re.search(r'Pseudo R-squ:\s+([\d.\-]+)', content)
        prsquared = float(r2_match.group(1)) if r2_match else 0.0
        
        # Find the LLR p-value line
        llr_match = re.search(r'LLR p-value:\s+([\d.\-e]+)', content)
        llr_pvalue = float(llr_match.group(1)) if llr_match else 1.0
        
        # Find the Nobs line
        nobs_match = re.search(r'No\. Observations:\s+(\d+)', content)
        nobs = int(nobs_match.group(1)) if nobs_match else 0
        
        # Parse the coefficients table
        for line in content.split('\n'):
            match = re.match(r'\s*(\w+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)', line)
            if match:
                feature = match.group(1)
                coef = float(match.group(2))
                std_err = float(match.group(3))
                z = float(match.group(4))
                pvalue = float(match.group(5))
                ci_lower = float(match.group(6))
                ci_upper = float(match.group(7))
                
                odds_ratio = pow(2.71828, coef)
                or_lower = pow(2.71828, ci_lower)
                or_upper = pow(2.71828, ci_upper)
                
                if feature in ['TH_scaled', 'CV_scaled', 'GR_scaled']:
                    orig_feature = feature.replace('_scaled', '')
                    rows.append({
                        'Model': f'{scenario}_{model}',
                        'Feature': orig_feature,
                        'Coefficient': coef,
                        'Std_Error': std_err,
                        'P_Value': pvalue,
                        'Odds_Ratio': odds_ratio,
                        'OR_Lower': or_lower,
                        'OR_Upper': or_upper,
                        'McFadden_R2': prsquared,
                        'LLR_P_Value': llr_pvalue,
                        'N_Obs': nobs
                    })
                elif feature == 'const':
                    rows.append({
                        'Model': f'{scenario}_{model}',
                        'Feature': 'const',
                        'Coefficient': coef,
                        'Std_Error': std_err,
                        'P_Value': pvalue,
                        'Odds_Ratio': odds_ratio,
                        'OR_Lower': or_lower,
                        'OR_Upper': or_upper,
                        'McFadden_R2': prsquared,
                        'LLR_P_Value': llr_pvalue,
                        'N_Obs': nobs
                    })
    
    return pd.DataFrame(rows)


def load_data():
    """Load all necessary data files for the three main scenarios."""
    # Load regression results
    results_path = "outputs/results.csv"
    
    # If results.csv doesn't exist or is empty, parse from summary files
    if not Path(results_path).exists() or Path(results_path).stat().st_size <= 1:
        logger.info("results.csv not found or empty, parsing from summary files...")
        results_df = parse_summary_files()
        # Save the parsed results for future use
        results_df.to_csv(results_path, index=False)
        logger.info(f"Generated results.csv with {len(results_df)} rows")
    else:
        results_df = pd.read_csv(results_path)
    
    # Validate results_df has required columns
    required_cols = ['Model', 'Feature', 'Coefficient', 'Odds_Ratio', 'OR_Lower', 'OR_Upper', 'McFadden_R2']
    for col in required_cols:
        if col not in results_df.columns:
            raise ValueError(f"Results file missing required column: {col}")
    
    # Load pairs with features for each scenario
    scenarios = ['CIRPASS', 'fpsl', 'Hedge-IoT']
    pairs_dfs = {}
    labeled_dfs = {}
    
    for scenario in scenarios:
        pairs_path = Path(f"outputs/step2_pairs_with_features_{scenario}.csv")
        labeled_path = Path(f"outputs/step3_labeled_pairs_{scenario}.csv")
        
        if not pairs_path.exists():
            raise FileNotFoundError(f"Pairs file not found: {pairs_path}")
        if not labeled_path.exists():
            raise FileNotFoundError(f"Labeled pairs file not found: {labeled_path}")
        
        pairs_df = pd.read_csv(pairs_path)
        labeled_df = pd.read_csv(labeled_path)
        
        # Validate required columns
        for col in ['TH', 'CV', 'GR', 'source_name', 'target_name']:
            if col not in pairs_df.columns:
                raise ValueError(f"Pairs file for {scenario} missing column: {col}")
        
        for col in ['y_mistral', 'y_openai', 'y_anthropic']:
            if col not in labeled_df.columns:
                raise ValueError(f"Labeled pairs file for {scenario} missing column: {col}")
        
        pairs_dfs[scenario] = pairs_df
        labeled_dfs[scenario] = labeled_df
    
    # Combine all pairs for correlation matrix
    all_pairs_df = pd.concat(pairs_dfs.values(), ignore_index=True)
    
    # Combine all labeled for LLM predictions
    all_labeled_df = pd.concat(labeled_dfs.values(), ignore_index=True)
    
    return results_df, all_pairs_df, all_labeled_df, pairs_dfs, labeled_dfs


def get_model_display_name(model_name):
    """Extract provider from model name and return full display name from .env."""
    from dotenv import load_dotenv
    import os
    
    # Load environment variables
    load_dotenv()
    
    if model_name == 'Model':
        return model_name
    
    parts = model_name.split('_')
    provider = parts[-1].lower()
    
    # Map provider to environment variable name and get the model name
    provider_to_env = {
        'mistral': 'MISTRAL_MODEL',
        'openai': 'OPENAI_MODEL',
        'anthropic': 'ANTHROPIC_MODEL'
    }
    
    env_var = provider_to_env.get(provider)
    if env_var and os.getenv(env_var):
        # Get the model name from environment
        model_name_from_env = os.getenv(env_var)
        # Format the model name nicely
        # Replace hyphens with spaces, then capitalize properly
        formatted = model_name_from_env.replace('-', ' ').title()
        # Fix specific capitalization issues
        formatted = formatted.replace('Gpt', 'GPT')
        return formatted
    
    # Fallback to hardcoded names
    model_map = {
        'mistral': 'Mistral Medium 3-5',
        'openai': 'GPT-5.5',
        'anthropic': 'Claude Opus 4-7'
    }
    return model_map.get(provider, model_name)


def standardize_features(pairs_df):
    """Standardize TH, CV, and GR features (z-score normalization)."""
    df = pairs_df.copy()
    for col in ['TH', 'CV', 'GR']:
        df[f'{col}_std'] = zscore(df[col])
    return df


def plot_correlation_matrix(pairs_df):
    """Plot 1: Correlation Matrix Heatmap of TH, CV, and GR."""
    df = standardize_features(pairs_df)
    
    feature_cols = [col for col in df.columns if col.endswith('_std') and col.startswith(('TH', 'CV', 'GR'))]
    corr_df = df[feature_cols]
    corr_matrix = corr_df.corr()
    
    plt.figure(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap='coolwarm',
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar=False
    )
    
    plt.tight_layout()
    
    save_path = OUTPUT_DIR / "correlation_matrix.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_forest_plot(results_df):
    """Plot 2: Forest Plot of Odds Ratios - one plot per scenario."""
    features = ['TH', 'CV', 'GR']
    feature_names = {
        'TH': 'Terminological Heterogeneity',
        'CV': 'Contextual Variability',
        'GR': 'Granularity'
    }
    
    # Define scenario and model order
    scenario_order = ['fpsl', 'CIRPASS', 'Hedge-IoT']
    model_provider_order = ['mistral', 'openai', 'anthropic']
    
    # Feature order for display (reversed: Granularity first, then Contextual Variability, then Terminological Heterogeneity)
    feature_order = ['Granularity', 'Contextual Variability', 'Terminological Heterogeneity']
    
    # Add display names
    results_df['Model_Display'] = results_df['Model'].apply(get_model_display_name)
    
    for scenario in scenario_order:
        # Filter data for this scenario
        scenario_models = [f'{scenario}_{p}' for p in model_provider_order]
        scenario_data = results_df[results_df['Model'].isin(scenario_models)].copy()
        
        # Filter to only include our features (handle both scaled and unscaled)
        feature_cols = [f for f in features if f in scenario_data['Feature'].values] + \
                      [f'{f}_scaled' for f in features if f'{f}_scaled' in scenario_data['Feature'].values]
        scenario_data = scenario_data[scenario_data['Feature'].isin(feature_cols)].copy()
        
        # Map feature names
        scenario_data['Feature_Display'] = scenario_data['Feature'].apply(
            lambda x: feature_names.get(x.replace('_scaled', ''), x)
        )
        
        # Get unique models for this scenario
        unique_models = [get_model_display_name(m) for m in scenario_models if m in scenario_data['Model'].values]
        
        color_palette = ['#4e79a7', '#f28e2b', '#59a14f']
        colors = {model: color_palette[i % len(color_palette)] for i, model in enumerate(model_provider_order)}
        
        plt.figure(figsize=(12, 6))
        
        # Create legend elements including the null effect line
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = []
        for provider in model_provider_order:
            model_name = f'{scenario}_{provider}'
            model_display = get_model_display_name(model_name)
            legend_elements.append(Patch(facecolor=colors[provider], label=model_display))
        # Add dashed line to legend
        legend_elements.append(Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='Null Effect (OR=1.00)'))
        
        for provider in model_provider_order:
            model_name = f'{scenario}_{provider}'
            color = colors[provider]
            
            model_data = scenario_data[scenario_data['Model'] == model_name]
            
            for _, row in model_data.iterrows():
                feature_display = row['Feature_Display']
                or_estimate = round(row['Odds_Ratio'], 2)
                or_lower = round(row['OR_Lower'], 2)
                or_upper = round(row['OR_Upper'], 2)
                
                feature_idx = feature_order.index(feature_display)
                
                # y_pos: each feature gets a block, models are stacked within
                # Reverse the order: put last model at the top
                reversed_provider_idx = len(model_provider_order) - 1 - model_provider_order.index(provider)
                y_pos = feature_idx * len(model_provider_order) + reversed_provider_idx
                
                plt.scatter(or_estimate, y_pos, color=color, s=200, zorder=3)
                plt.hlines(y=y_pos, xmin=or_lower, xmax=or_upper, color=color, linewidth=3, zorder=2)
                plt.hlines(y=y_pos, xmin=or_lower, xmax=or_lower, color=color, linewidth=1, zorder=2)
                plt.hlines(y=y_pos, xmin=or_upper, xmax=or_upper, color=color, linewidth=1, zorder=2)
        
        plt.axvline(x=1.0, color='black', linestyle='--', linewidth=2)
        
        # Create y-axis labels - just feature names, models are in legend
        # Reverse the model order in labels too
        y_labels = []
        for feature in feature_order:
            for provider in reversed(model_provider_order):
                y_labels.append(feature)
        plt.yticks(range(len(y_labels)), y_labels)
        
        plt.xscale('log')
        plt.xlim(0.0001, 10)
        plt.xlabel('Odds Ratio (logarithmic scale)')
        plt.legend(handles=legend_elements, loc='upper right')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        save_path = OUTPUT_DIR / f"forest_plot_{scenario}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved: {save_path}")


def plot_marginal_effects(results_df, pairs_df, labeled_dfs):
    """Plot 3: Marginal Effects Plot - one plot per scenario with subplots for each indicator."""
    # Feature names - use both scaled and unscaled versions
    features = ['TH', 'CV', 'GR']
    feature_names = {
        'TH': 'Terminological Heterogeneity',
        'CV': 'Contextual Variability',
        'GR': 'Granularity'
    }
    
    # Get unique models from results
    all_models = results_df['Model'].unique()
    models = sorted(set([m for m in all_models if m != 'Model']))
    
    # Extract scenario names from model names (e.g., "CIRPASS_mistral" -> "CIRPASS")
    scenarios = sorted(set([m.split('_')[0] for m in models]))
    
    std_range = np.linspace(-3, 3, 100)
    
    color_palette = ['#4e79a7', '#f28e2b', '#59a14f']
    model_colors = {model: color_palette[i % len(color_palette)] for i, model in enumerate(models)}
    
    # Get intercepts and coefficients from results
    # Note: results use scaled features (TH_scaled, CV_scaled, GR_scaled)
    model_intercepts = {}
    model_coeffs = {}
    
    for model in models:
        # Get intercept (const)
        constant_row = results_df[(results_df['Model'] == model) & (results_df['Feature'] == 'const')]
        if len(constant_row) > 0:
            model_intercepts[model] = constant_row.iloc[0]['Coefficient']
        else:
            model_intercepts[model] = 0
        
        # Get coefficients for each feature (using scaled feature names)
        for feature in features:
            scaled_feature = f'{feature}_scaled'
            feat_row = results_df[(results_df['Model'] == model) & (results_df['Feature'] == scaled_feature)]
            if len(feat_row) > 0:
                model_coeffs[(model, feature)] = feat_row.iloc[0]['Coefficient']
            else:
                # Try without _scaled suffix
                feat_row = results_df[(results_df['Model'] == model) & (results_df['Feature'] == feature)]
                if len(feat_row) > 0:
                    model_coeffs[(model, feature)] = feat_row.iloc[0]['Coefficient']
                else:
                    model_coeffs[(model, feature)] = 0
    
    # Create one figure per scenario
    for scenario in scenarios:
        # Filter models for this scenario
        scenario_models = [m for m in models if m.startswith(f'{scenario}_')]
        
        if not scenario_models:
            continue
        
        # Get the mean prediction probability for each model to center the plot
        # Since we don't have intercepts, we'll show the marginal effect relative to mean
        # Compute mean probability for each model from the labeled data
        model_mean_prob = {}
        for model in scenario_models:
            model_key = model.split('_')[1]  # e.g., 'mistral' from 'CIRPASS_mistral'
            col_name = f'y_{model_key}'
            # Use the labeled_dfs for this scenario
            if scenario in labeled_dfs and col_name in labeled_dfs[scenario].columns:
                mean_prob = labeled_dfs[scenario][col_name].mean()
                model_mean_prob[model] = mean_prob
            else:
                model_mean_prob[model] = 0.5  # Default to 0.5 if not found
        
        # Create subplots for each indicator
        fig, axes = plt.subplots(1, len(features), figsize=(18, 6))
        
        if len(features) == 1:
            axes = [axes]
        
        for i, feature in enumerate(features):
            ax = axes[i]
            
            for model in scenario_models:
                beta = model_coeffs.get((model, feature), 0)
                mean_prob = model_mean_prob.get(model, 0.5)
                
                # Convert to log-odds scale for the calculation
                # P = 1 / (1 + exp(-(intercept + beta * x)))
                # At x=0: P_mean = 1 / (1 + exp(-intercept))
                # So: intercept = -log(1/P_mean - 1)
                intercept = -np.log(1/mean_prob - 1) if mean_prob > 0 and mean_prob < 1 else 0
                
                log_odds = intercept + beta * std_range
                prob = 1 / (1 + np.exp(-log_odds))
                
                color = model_colors[model]
                label = get_model_display_name(model)
                
                ax.plot(std_range, prob, color=color, linewidth=3, label=label)
            
            ax.set_xlabel(f'Standardized {feature_names[feature]}')
            ax.set_ylabel('Predicted Probability')
            ax.set_title(f'{feature_names[feature]}')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            
            # Add legend only once per scenario
            if i == len(features) - 1:
                handles, labels = ax.get_legend_handles_labels()
                if len(handles) > 0 and len(set(labels)) > 1:
                    ax.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        save_path = OUTPUT_DIR / f"marginal_effects_{scenario}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved: {save_path}")


def plot_mcfadden_r2(results_df):
    """Plot 4: McFadden's Pseudo R^2 Comparison Bar Chart."""
    # Get first R^2 for each model
    model_r2 = results_df.groupby('Model')['McFadden_R2'].first().reset_index()
    model_r2['Model_Display'] = model_r2['Model'].apply(get_model_display_name)
    
    plt.figure(figsize=(10, 6))
    colors = ['#4e79a7', '#f28e2b', '#59a14f']
    
    bars = plt.bar(model_r2['Model_Display'], model_r2['McFadden_R2'], color=colors, width=0.6)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f'{height:.3f}',
            ha='center',
            va='bottom',
            fontsize=12
        )
    
    plt.ylabel("McFadden's Pseudo $R^2$")
    plt.title("Model Fit Comparison: McFadden's Pseudo $R^2$")
    plt.ylim(0, 0.8)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    save_path = OUTPUT_DIR / "mcfadden_r2.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_llm_predictions(labeled_df, results_df):
    """Plot 5: LLM Match/No Match Predictions."""
    model_columns = ['y_mistral', 'y_openai', 'y_anthropic']
    
    melted_df = labeled_df.melt(
        id_vars=['source_name', 'target_name'],
        value_vars=model_columns,
        var_name='Model_Col',
        value_name='Prediction'
    )
    
    model_mapping = {
        'y_mistral': get_model_display_name('mistral'),
        'y_openai': get_model_display_name('openai'),
        'y_anthropic': get_model_display_name('anthropic')
    }
    melted_df['Model_Display'] = melted_df['Model_Col'].map(model_mapping)
    
    prediction_counts = melted_df.groupby(['Model_Display', 'Prediction']).size().reset_index(name='Count')
    pivot_df = prediction_counts.pivot(index='Model_Display', columns='Prediction', values='Count').fillna(0)
    
    pivot_df['Total'] = pivot_df.sum(axis=1)
    pivot_df[0] = (pivot_df[0] / pivot_df['Total']) * 100
    pivot_df[1] = (pivot_df[1] / pivot_df['Total']) * 100
    
    plt.figure(figsize=(12, 6))
    bottom = None
    colors = {0: '#e74c3c', 1: '#2ecc71'}
    
    for prediction in [0, 1]:
        if bottom is None:
            bars = plt.bar(pivot_df.index, pivot_df[prediction], label='No Match (0)' if prediction == 0 else 'Match (1)', color=colors[prediction], width=0.6)
            bottom = pivot_df[prediction]
        else:
            bars = plt.bar(pivot_df.index, pivot_df[prediction], bottom=bottom, label='No Match (0)' if prediction == 0 else 'Match (1)', color=colors[prediction], width=0.6)
            bottom += pivot_df[prediction]
        
        for bar, height in zip(bars, pivot_df[prediction]):
            if not pd.isna(height) and height > 0:
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + height / 2, f'{height:.1f}%', ha='center', va='center', color='white', fontsize=10, fontweight='bold')
    
    plt.xlabel('Model')
    plt.ylabel('Percentage')
    plt.title('LLM Match/No Match Predictions (Stacked by Percentage)')
    plt.legend(title='Prediction')
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0, 100)
    plt.tight_layout()
    
    save_path = OUTPUT_DIR / "llm_predictions.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_llm_predictions_by_scenario(labeled_df, results_df, labeled_dfs):
    """Plot 6: LLM Predictions by Scenario - grouped by scenario, bars colored by model."""
    scenarios = list(labeled_dfs.keys())
    model_columns = ['y_mistral', 'y_openai', 'y_anthropic']
    
    model_display = {
        'y_mistral': get_model_display_name('mistral'),
        'y_openai': get_model_display_name('openai'),
        'y_anthropic': get_model_display_name('anthropic')
    }
    
    # Model colors - different color for each model
    model_colors = {
        'y_mistral': '#4e79a7',
        'y_openai': '#f28e2b',
        'y_anthropic': '#59a14f'
    }
    
    n_models = len(model_columns)
    n_scenarios = len(scenarios)
    
    plt.figure(figsize=(14, 8))
    
    # Width for each bar
    bar_width = 0.25
    
    # X positions for each scenario group
    x = np.arange(n_scenarios) * (n_models * bar_width * 1.5 + 0.3)
    
    # Create legend elements for models
    from matplotlib.patches import Patch
    legend_elements = []
    for model_col in model_columns:
        legend_elements.append(Patch(facecolor=model_colors[model_col], alpha=0.8, label=model_display[model_col]))
    
    for scenario_idx, scenario in enumerate(scenarios):
        df = labeled_dfs[scenario]
        
        for model_idx, model_col in enumerate(model_columns):
            if model_col in df.columns:
                predictions = df[model_col]
                
                # Calculate percentages
                total = len(predictions)
                no_match_pct = (predictions == 0).sum() / total * 100 if total > 0 else 0
                match_pct = (predictions == 1).sum() / total * 100 if total > 0 else 0
                
                # Position for this model within the scenario group
                offset = x[scenario_idx] + model_idx * bar_width * 1.5
                
                # Plot No Match (bottom) - darker shade
                no_match_color = adjust_lightness(model_colors[model_col], 0.7)
                bars = plt.bar(offset, no_match_pct, width=bar_width, color=no_match_color, alpha=0.8)
                
                # Plot Match (on top) - lighter shade
                match_color = adjust_lightness(model_colors[model_col], 1.3)
                bars = plt.bar(offset, match_pct, bottom=no_match_pct, width=bar_width, color=match_color, alpha=0.8)
                
                # Add percentage labels
                if no_match_pct > 5:
                    plt.text(offset, no_match_pct / 2, f'{no_match_pct:.0f}%', 
                             ha='center', va='center', color='black', fontsize=8, fontweight='bold')
                if match_pct > 5:
                    plt.text(offset, no_match_pct + match_pct / 2, f'{match_pct:.0f}%', 
                             ha='center', va='center', color='black', fontsize=8, fontweight='bold')
    
    plt.xticks(x + (n_models * bar_width * 1.5) / 2 - bar_width * 1.5 / 2, scenarios)
    plt.xlabel('Scenario')
    plt.ylabel('Percentage')
    plt.legend(handles=legend_elements, title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0, 100)
    plt.tight_layout()
    
    save_path = OUTPUT_DIR / "llm_predictions_by_scenario.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {save_path}")


def adjust_lightness(color, factor=1.0):
    """Lightens or darkens a color by a factor."""
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color] if color in mc.cnames else color
        c = colorsys.rgb_to_hls(*mc.to_rgb(c))
        rgb = colorsys.hls_to_rgb(c[0], max(0, min(1, factor * c[1])), c[2])
        return mc.to_hex(rgb)
    except:
        return color


def generate_descriptive_statistics(pairs_dfs):
    """Generate descriptive statistics tables for TH, CV, GR indicators by scenario."""
    TABLES_DIR = Path("outputs/tables")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    
    indicators = ['TH', 'CV', 'GR']
    
    # Create combined statistics across all scenarios
    all_stats = []
    
    for scenario, df in pairs_dfs.items():
        for indicator in indicators:
            if indicator in df.columns:
                stats = df[indicator].describe()
                stats_row = {
                    'Scenario': scenario,
                    'Indicator': indicator,
                    'Count': stats['count'],
                    'Mean': stats['mean'],
                    'Std': stats['std'],
                    'Min': stats['min'],
                    '25%': stats['25%'],
                    '50%': stats['50%'],
                    '75%': stats['75%'],
                    'Max': stats['max']
                }
                all_stats.append(stats_row)
    
    # Create DataFrame and save as CSV
    stats_df = pd.DataFrame(all_stats)
    
    # Save combined statistics
    combined_path = TABLES_DIR / "descriptive_statistics_combined.csv"
    stats_df.to_csv(combined_path, index=False)
    logger.info(f"Saved: {combined_path}")
    
    # Save per-scenario statistics
    for scenario, df in pairs_dfs.items():
        scenario_stats = []
        for indicator in indicators:
            if indicator in df.columns:
                stats = df[indicator].describe()
                stats_row = {
                    'Indicator': indicator,
                    'Count': stats['count'],
                    'Mean': stats['mean'],
                    'Std': stats['std'],
                    'Min': stats['min'],
                    '25%': stats['25%'],
                    '50%': stats['50%'],
                    '75%': stats['75%'],
                    'Max': stats['max']
                }
                scenario_stats.append(stats_row)
        
        scenario_df = pd.DataFrame(scenario_stats)
        scenario_path = TABLES_DIR / f"descriptive_statistics_{scenario}.csv"
        scenario_df.to_csv(scenario_path, index=False)
        logger.info(f"Saved: {scenario_path}")
    
    return stats_df


def generate_model_evaluation_table(results_df):
    """Generate model evaluation table with LRT p-value, pseudo-r squared, and observations.
    
    Groups by scenario (fpsl, CIRPASS, Hedge-IoT) then by LLM (mistral, openai, anthropic).
    Uses full model names from .env.
    """
    TABLES_DIR = Path("outputs/tables")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Define scenario and model order
    scenario_order = ['fpsl', 'CIRPASS', 'Hedge-IoT']
    model_provider_order = ['mistral', 'openai', 'anthropic']
    
    # Extract data from results_df
    rows = []
    for scenario in scenario_order:
        for provider in model_provider_order:
            model_name = f'{scenario}_{provider}'
            model_data = results_df[results_df['Model'] == model_name]
            
            if len(model_data) == 0:
                continue
            
            # Get values from the first row (all features have same stats)
            row = model_data.iloc[0]
            
            # Get model display name from .env
            display_name = get_model_display_name(model_name)
            
            rows.append({
                'Scenario': scenario,
                'Model': display_name,
                'LRT_P_Value': row['LLR_P_Value'],
                'Pseudo_R_Squared': row['McFadden_R2'],
                'N_Obs': int(row['N_Obs'])
            })
    
    eval_df = pd.DataFrame(rows)
    
    # Save to CSV
    save_path = TABLES_DIR / "model_evaluation.csv"
    eval_df.to_csv(save_path, index=False)
    logger.info(f"Saved: {save_path}")
    
    return eval_df


def plot_indicator_boxplots(pairs_dfs):
    """Plot boxplots for TH, CV, GR indicators by scenario."""
    indicators = ['TH', 'CV', 'GR']
    scenarios = list(pairs_dfs.keys())
    
    # Prepare data for boxplot
    all_data = []
    for scenario in scenarios:
        df = pairs_dfs[scenario]
        for indicator in indicators:
            if indicator in df.columns:
                for value in df[indicator]:
                    all_data.append({
                        'Scenario': scenario,
                        'Indicator': indicator,
                        'Value': value
                    })
    
    box_df = pd.DataFrame(all_data)
    
    # Create figure with subplots for each indicator
    fig, axes = plt.subplots(1, len(indicators), figsize=(18, 6), sharey=True)
    
    if len(indicators) == 1:
        axes = [axes]
    
    indicator_names = {
        'TH': 'Terminological Heterogeneity',
        'CV': 'Contextual Variability',
        'GR': 'Granularity'
    }
    
    for i, indicator in enumerate(indicators):
        ax = axes[i]
        indicator_data = box_df[box_df['Indicator'] == indicator]
        
        # Create boxplot
        sns.boxplot(
            data=indicator_data,
            x='Scenario',
            y='Value',
            ax=ax
        )
        
        ax.set_xlabel('Scenario')
        ax.set_ylabel('Value')
        ax.set_title(f'{indicator_names.get(indicator, indicator)}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = OUTPUT_DIR / "indicator_boxplots.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {save_path}")


def main():
    """Main function to generate all visualizations."""
    logger.info("Loading data...")
    results_df, all_pairs_df, all_labeled_df, pairs_dfs, labeled_dfs = load_data()
    
    logger.info("\nGenerating tables...")
    logger.info("=" * 60)
    logger.info("\n7. Descriptive Statistics Tables")
    generate_descriptive_statistics(pairs_dfs)
    
    logger.info("\n8. Model Evaluation Table")
    generate_model_evaluation_table(results_df)
    
    logger.info("\nGenerating visualizations...")
    logger.info("=" * 60)
    
    logger.info("\n0. Indicator Boxplots")
    plot_indicator_boxplots(pairs_dfs)
    
    logger.info("\n1. Correlation Matrix Heatmap")
    plot_correlation_matrix(all_pairs_df)
    
    logger.info("\n2. Forest Plot of Odds Ratios")
    plot_forest_plot(results_df)
    
    logger.info("\n3. Marginal Effects Plot")
    plot_marginal_effects(results_df, all_pairs_df, labeled_dfs)
    
    logger.info("\n4. McFadden's Pseudo R^2 Comparison")
    plot_mcfadden_r2(results_df)
    
    logger.info("\n5. LLM Predictions")
    plot_llm_predictions(all_labeled_df, results_df)
    
    logger.info("\n6. LLM Predictions by Scenario")
    plot_llm_predictions_by_scenario(all_labeled_df, results_df, labeled_dfs)
    
    logger.info("\n" + "=" * 60)
    logger.info("All visualizations saved to outputs/vis/")
    logger.info("All tables saved to outputs/tables/")


if __name__ == "__main__":
    main()
