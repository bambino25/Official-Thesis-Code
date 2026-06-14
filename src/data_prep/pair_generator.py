"""
Pair Generator Module

Orchestrates the generation of attribute pairs for all scenarios.
"""

import logging
from typing import Dict, List, Tuple
import pandas as pd

from .json_parser import parse_schema_pair, generate_pairs, save_pairs

logger = logging.getLogger(__name__)


# Scenario configurations
# Rate limits per model (RPS = requests per second, TPM = tokens per minute)

# Active scenarios for analysis
SCENARIOS = {
    "CIRPASS": {
        "source_path": "data/raw/CIRPASS/MVP Textile DPP.json",
        "target_path": "data/raw/CIRPASS/CIRPASS DPP reference structure.json",
        "source_id": "CIRPASS_source",
        "target_id": "CIRPASS_target"
    },
    "Hedge-IoT": {
        "source_path": "data/raw/Hedge-IoT/Pilot 3 Measurement data (FIELD4).json",
        "target_path": "data/raw/Hedge-IoT/SAREF measurements data model.json",
        "source_id": "HedgeIoT_source",
        "target_id": "HedgeIoT_target"
    },
    "fpsl": {
        "source_path": "data/raw/fpsl/exemplary.json",
        "target_path": "data/raw/fpsl/UniversalOrder.json",
        "source_id": "fpsl_source",
        "target_id": "fpsl_target"
    }
}


def generate_all_pairs(
    scenarios: Dict[str, Dict[str, str]] = SCENARIOS,
    output_dir: str = "data/processed"
) -> Dict[str, pd.DataFrame]:
    """
    Generates pairs for all configured scenarios.
    
    Args:
        scenarios: Dictionary of scenario configurations.
        output_dir: Directory to save processed CSV files.
        
    Returns:
        Dictionary mapping scenario names to their pairs DataFrames.
    """
    all_pairs = {}
    
    for scenario_name, config in scenarios.items():
        logger.info(f"\nProcessing scenario: {scenario_name}")
        
        # Parse source and target schemas
        source_df, target_df = parse_schema_pair(
            config["source_path"],
            config["target_path"],
            config["source_id"],
            config["target_id"]
        )
        
        # Generate pairs
        pairs_df = generate_pairs(source_df, target_df, scenario_name)
        
        # Save to CSV
        output_path = f"{output_dir}/pairs_{scenario_name}.csv"
        save_pairs(pairs_df, output_path)
        
        all_pairs[scenario_name] = pairs_df
    
    return all_pairs


def load_pairs(
    scenario_name: str,
    input_dir: str = "data/processed"
) -> pd.DataFrame:
    """
    Loads pre-generated pairs from CSV.
    
    Args:
        scenario_name: Name of the scenario.
        input_dir: Directory containing processed CSV files.
        
    Returns:
        DataFrame with attribute pairs.
    """
    input_path = f"{input_dir}/pairs_{scenario_name}.csv"
    try:
        pairs_df = pd.read_csv(input_path)
        logger.info(f"Loaded {len(pairs_df)} pairs from: {input_path}")
        return pairs_df
    except FileNotFoundError:
        logger.error(f"Pairs file not found: {input_path}")
        raise
