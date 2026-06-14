"""
Main Pipeline Orchestration

Orchestrates the entire pipeline:
1. Data Preparation (JSON parsing, pair generation)
2. Feature Engineering (TH, CV, GR)
3. LLM Labeling
4. Modeling (logistic regression)
5. Results Consolidation
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import and setup colored logging
from utils.logging_utils import setup_colored_logging

# Configure logging with colored console output
setup_colored_logging(
    level=logging.INFO,
    format_str="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(PROJECT_ROOT / "pipeline.log")
    ]
)

logger = logging.getLogger(__name__)

# Import modules
from data_prep.pair_generator import generate_all_pairs, load_pairs, SCENARIOS
from features import add_th_column, add_cv_column, add_gr_column
from llm import label_pairs_with_available_llms
from modeling import (
    fit_model_for_llm,
    validate_model,
    get_significant_predictors,
    save_all_results
)
from concurrent.futures import ThreadPoolExecutor


def run_pipeline(
    scenarios: Optional[Dict[str, Dict[str, str]]] = None,
    use_cache: bool = False,
    steps: Optional[List[int]] = None
) -> None:
    """
    Runs the complete pipeline for all scenarios.
    
    Args:
        scenarios: Dictionary of scenario configurations.
                   Default: SCENARIOS from pair_generator.
        use_cache: Whether to use cached embeddings (default: True).
        steps: List of step numbers to run (1-5). If None, runs all steps (default: None).
    """
    # Default to all steps if not specified
    if steps is None:
        steps = [1, 2, 3, 4, 5]
    if scenarios is None:
        scenarios = SCENARIOS
    
    logger.info("=" * 80)
    logger.info("Starting Semantic Heterogeneity Pipeline")
    logger.info(f"Steps to run: {steps}")
    logger.info("=" * 80)
    
    # Initialize all_pairs - will be populated by step 1 or loaded from files
    all_pairs = {}
    
    # Step 1: Data Preparation
    if 1 in steps:
        logger.info("\n[Step 1] Data Preparation")
        logger.info("-" * 80)
        
        # Ensure outputs directory exists
        (PROJECT_ROOT / "outputs").mkdir(parents=True, exist_ok=True)
        
        all_pairs = {}
        for scenario_name in scenarios.keys():
            try:
                if use_cache:
                    pairs_df = load_pairs(scenario_name)
                else:
                    # Generate fresh pairs
                    pairs_dfs = generate_all_pairs({scenario_name: scenarios[scenario_name]})
                    pairs_df = pairs_dfs[scenario_name]
                logger.info(f"Loaded {len(pairs_df)} pairs for {scenario_name}")
            except FileNotFoundError:
                logger.warning(f"Pairs not found for {scenario_name}, generating fresh...")
                pairs_dfs = generate_all_pairs({scenario_name: scenarios[scenario_name]})
                pairs_df = pairs_dfs[scenario_name]
                logger.info(f"Generated {len(pairs_df)} pairs for {scenario_name}")
            
            all_pairs[scenario_name] = pairs_df
            
            # Save raw pairs to outputs for verification (overwrite each run)
            output_path = PROJECT_ROOT / f"outputs/step1_raw_pairs_{scenario_name}.csv"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pairs_df.to_csv(output_path, index=False)
            logger.info(f"Saved raw pairs to: {output_path}")
    
    # If step 2+ is requested but step 1 was skipped, load pairs from files
    if 1 not in steps and any(s in steps for s in [2, 3, 4, 5]):
        logger.info("\nLoading pairs from step1 output files...")
        for scenario_name in scenarios.keys():
            input_path = PROJECT_ROOT / f"outputs/step1_raw_pairs_{scenario_name}.csv"
            if input_path.exists():
                pairs_df = pd.read_csv(input_path)
                all_pairs[scenario_name] = pairs_df
                logger.info(f"  Loaded {len(pairs_df)} pairs for {scenario_name}")
            else:
                logger.error(f"  Step 1 output not found: {input_path}")
                logger.error("  Please run step 1 first or use --step1")
                sys.exit(1)
    
    # Step 2: Feature Engineering
    if 2 in steps:
        logger.info("\n[Step 2] Feature Engineering")
        logger.info("-" * 80)
        
        for scenario_name, pairs_df in all_pairs.items():
            logger.info(f"\nProcessing features for {scenario_name}")
            
            # TH (Terminological Heterogeneity)
            pairs_df = add_th_column(pairs_df)
            
            # GR (Granularity)
            pairs_df = add_gr_column(pairs_df)
            
            # CV (Contextual Variability) - always computed
            try:
                pairs_df = add_cv_column(pairs_df, scenario_name)
            except Exception as e:
                logger.error(f"Failed to compute CV for {scenario_name}: {e}")
                raise  # Re-raise to stop pipeline if CV fails
            
            # Scale independent variables (TH, CV, GR) using StandardScaler
            # Store both original and scaled values
            from sklearn.preprocessing import StandardScaler
            
            feature_cols = ["TH", "CV", "GR"]
            available_features = [col for col in feature_cols if col in pairs_df.columns]
            
            if available_features:
                scaler = StandardScaler()
                # Fit and transform
                scaled_values = scaler.fit_transform(pairs_df[available_features])
                
                # Add scaled columns
                for i, col in enumerate(available_features):
                    scaled_col_name = f"{col}_scaled"
                    pairs_df[scaled_col_name] = scaled_values[:, i]
                
                logger.info(f"Scaled features: {available_features}")
            
            all_pairs[scenario_name] = pairs_df
            
            # Save processed pairs with features to outputs for verification (overwrite each run)
            output_path = PROJECT_ROOT / f"outputs/step2_pairs_with_features_{scenario_name}.csv"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pairs_df.to_csv(output_path, index=False)
            logger.info(f"Saved pairs with features to: {output_path}")
            
            # Also save to data/processed for pipeline continuity
            data_path = PROJECT_ROOT / f"data/processed/pairs_{scenario_name}_with_features.csv"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            pairs_df.to_csv(data_path, index=False)
    
    # If step 3+ is requested but step 2 was skipped, load pairs from files
    if 2 not in steps and any(s in steps for s in [3, 4, 5]):
        logger.info("\nLoading pairs from step2 output files...")
        for scenario_name in scenarios.keys():
            input_path = PROJECT_ROOT / f"outputs/step2_pairs_with_features_{scenario_name}.csv"
            if input_path.exists():
                pairs_df = pd.read_csv(input_path)
                all_pairs[scenario_name] = pairs_df
                logger.info(f"  Loaded {len(pairs_df)} pairs for {scenario_name}")
            else:
                logger.error(f"  Step 2 output not found: {input_path}")
                logger.error("  Please run step 2 first or use --step2")
                sys.exit(1)
    
    # Step 3: LLM Labeling
    if 3 in steps:
        logger.info("\n[Step 3] LLM Labeling")
        logger.info("-" * 80)
        
        # Calculate total pairs across all scenarios for combined progress bar
        total_pairs = sum(len(pairs_df) for pairs_df in all_pairs.values())
        
        # Concatenate all pairs from all scenarios for combined labeling
        # Each pairs_df has a 'scenario' column to identify which scenario it belongs to
        all_pairs_combined = pd.concat(all_pairs.values(), ignore_index=True)
        
        logger.info(f"\nLabeling {total_pairs} pairs across all scenarios")
        
        # Use real LLM APIs
        all_pairs_combined = label_pairs_with_available_llms(all_pairs_combined, total=total_pairs)
        logger.info(f"Used real LLM APIs for labeling")
        
        # Split the combined results back by scenario
        for scenario_name in all_pairs.keys():
            scenario_pairs = all_pairs_combined[all_pairs_combined["scenario"] == scenario_name]
            all_pairs[scenario_name] = scenario_pairs
            
            # Save labeled pairs to outputs for verification (overwrite each run)
            output_path = PROJECT_ROOT / f"outputs/step3_labeled_pairs_{scenario_name}.csv"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            scenario_pairs.to_csv(output_path, index=False)
            logger.info(f"Saved labeled pairs to: {output_path}")
    
    # If step 4+ is requested but step 3 was skipped, load pairs from files
    if 3 not in steps and any(s in steps for s in [4, 5]):
        logger.info("\nLoading pairs from step3 output files...")
        for scenario_name in scenarios.keys():
            input_path = PROJECT_ROOT / f"outputs/step3_labeled_pairs_{scenario_name}.csv"
            if input_path.exists():
                pairs_df = pd.read_csv(input_path)
                all_pairs[scenario_name] = pairs_df
                logger.info(f"  Loaded {len(pairs_df)} pairs for {scenario_name}")
            else:
                logger.error(f"  Step 3 output not found: {input_path}")
                logger.error("  Please run step 3 first or use --step3")
                sys.exit(1)
    
    # Step 4: Modeling
    if 4 in steps:
        logger.info("\n[Step 4] Modeling")
        logger.info("-" * 80)
        
        # Filter to only include matching scenarios (CIRPASS, Hedge-IoT, fpsl)
        # Exclude user and example as they are for testing only
        matching_scenarios = ["CIRPASS", "Hedge-IoT", "fpsl"]
        all_pairs_filtered = {k: v for k, v in all_pairs.items() if k in matching_scenarios}
        
        # Determine feature columns - exclude GR from modeling but keep it in data
        # CV is always computed now
        # Use scaled versions for modeling
        feature_columns = ["TH_scaled", "CV_scaled", "GR_scaled"]
        # Note: GR is computed but NOT used in the regression model
        
        all_results = {}
        
        for scenario_name, pairs_df in all_pairs_filtered.items():
            logger.info(f"\nFitting models for {scenario_name}")
            
            # Get available model columns from the pairs_df
            available_models = [
                col.replace("y_", "") for col in pairs_df.columns
                if col.startswith("y_") and col != "y_"
            ]
            
            if not available_models:
                logger.warning(f"No label columns found in {scenario_name}, skipping modeling")
                continue
            
            for model_name in available_models:
                llm_column = f"y_{model_name}"
                
                logger.info(f"  Fitting model for {model_name}...")
                
                try:
                    result = fit_model_for_llm(
                        pairs_df,
                        llm_column,
                        feature_columns
                    )
                    
                    # Validate model
                    X = pairs_df[feature_columns]
                    validation = validate_model(result["result"], X)
                    
                    # Get significant predictors
                    significant = get_significant_predictors(
                        validation["wald_test"],
                        alpha=0.05
                    )
                    
                    all_results[f"{scenario_name}_{model_name}"] = {
                        **result,
                        "validation": validation,
                        "significant_predictors": significant
                    }
                    
                    logger.info(f"    Model fitted successfully")
                    logger.info(f"    McFadden R²: {result['stats']['prsquared']:.4f}")
                    logger.info(f"    LLR p-value: {result['stats']['llr_pvalue']:.4f}")
                    logger.info(f"    Significant predictors: {significant}")
                
                except Exception as e:
                    logger.error(f"    Failed to fit model for {model_name}: {e}")
        
    # Step 5: Results Consolidation
    if 5 in steps:
        logger.info("\n[Step 5] Results Consolidation")
        logger.info("-" * 80)
        
        try:
            # Generate model names for results (these are the keys in all_results)
            result_model_names = list(all_results.keys())
            
            # Pass all_pairs to save_all_results for Box-Tidwell test
            save_all_results(all_results, result_model_names, all_pairs_filtered)
            logger.info("Results saved successfully")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
    
    logger.info("\n" + "=" * 80)
    logger.info("Pipeline Completed")
    logger.info("=" * 80)


def create_example_data() -> None:
    """
    Creates example JSON schema files for testing.
    Uses JSON Schema format similar to CIRPASS and Hedge-IoT.
    """
    import json
    
    # Example source schema in JSON Schema format
    example_source = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Source Schema",
        "description": "Example source schema for testing",
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "description": "Current status of the device",
                "format": "uri-reference"
            },
            "device": {
                "type": "object",
                "description": "Device information",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Unique identifier for the device"
                    },
                    "sensor": {
                        "type": "object",
                        "description": "Sensor measurements",
                        "properties": {
                            "temperature": {
                                "type": "number",
                                "description": "Ambient temperature in Celsius",
                                "unit": "C"
                            },
                            "humidity": {
                                "type": "number",
                                "description": "Relative humidity percentage",
                                "unit": "%"
                            }
                        }
                    }
                }
            },
            "appliesToProduct": {
                "type": "array",
                "description": "Products this applies to",
                "items": {
                    "type": "object",
                    "properties": {
                        "Has_compliance_information": {
                            "type": "string",
                            "description": "Compliance information",
                            "format": "uri-reference"
                        }
                    }
                }
            }
        }
    }
    
    # Example target schema in JSON Schema format
    example_target = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Target Schema",
        "description": "Example target schema for testing",
        "type": "object",
        "properties": {
            "state": {
                "type": "string",
                "description": "Current state of the equipment",
                "format": "uri"
            },
            "equipment": {
                "type": "object",
                "description": "Equipment information",
                "properties": {
                    "identifier": {
                        "type": "string",
                        "description": "Unique identifier for the equipment"
                    },
                    "measurement": {
                        "type": "object",
                        "description": "Environmental measurements",
                        "properties": {
                            "temp": {
                                "type": "number",
                                "description": "Temperature reading",
                                "unit": "Celsius"
                            },
                            "moisture": {
                                "type": "number",
                                "description": "Humidity level",
                                "unit": "percent"
                            }
                        }
                    }
                }
            },
            "appliesTo": {
                "type": "array",
                "description": "Products this applies to",
                "items": {
                    "type": "object",
                    "properties": {
                        "compliance_info": {
                            "type": "string",
                            "description": "Compliance information",
                            "format": "uri-reference"
                        }
                    }
                }
            }
        }
    }
    
    # Save example files
    example_dir = PROJECT_ROOT / "data/raw/example"
    example_dir.mkdir(parents=True, exist_ok=True)
    
    with open(example_dir / "source.json", "w") as f:
        json.dump(example_source, f, indent=2)
    
    with open(example_dir / "target.json", "w") as f:
        json.dump(example_target, f, indent=2)
    
    logger.info(f"Created example data in: {example_dir}")


def test_with_example_data(steps: Optional[List[int]] = None) -> None:
    """
    Tests the pipeline with example data.
    
    Args:
        steps: List of step numbers to run (1-5). If None, runs all steps (default: None).
    """
    logger.info("\n" + "=" * 80)
    logger.info("Testing with Example Data")
    logger.info("=" * 80)
    
    # Create example data
    create_example_data()
    
    # Define example scenario
    example_scenarios = {
        "example": {
            "source_path": str(PROJECT_ROOT / "data/raw/example/source.json"),
            "target_path": str(PROJECT_ROOT / "data/raw/example/target.json"),
            "source_id": "example_source",
            "target_id": "example_target"
        }
    }
    
    # Run pipeline with example data
    run_pipeline(
        scenarios=example_scenarios,
        use_cache=True,
        steps=steps
    )


if __name__ == "__main__":
    # Check if we should run with example data
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Semantic Heterogeneity Pipeline")
    parser.add_argument("--example", action="store_true", help="Run with example data")

    parser.add_argument("--no-cache", action="store_true", help="Regenerate all data")
    
    # Step-specific arguments
    parser.add_argument("--step", type=int, nargs="+", choices=[1, 2, 3, 4, 5], 
                        help="Run specific steps (1-5). Example: --step 1 2 3")
    
    args = parser.parse_args()
    
    # Determine which steps to run
    if args.step:
        steps_to_run = sorted(args.step)
    else:
        # Run all steps by default
        steps_to_run = [1, 2, 3, 4, 5]
    
    if args.example:
        test_with_example_data(steps=steps_to_run)
    else:
        run_pipeline(
            scenarios=SCENARIOS,
            use_cache=not args.no_cache,
            steps=steps_to_run
        )
