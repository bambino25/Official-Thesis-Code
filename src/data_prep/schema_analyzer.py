"""
Schema Analyzer Module

Performs explanatory analysis of JSON schema files.
Analyzes nesting depth, attribute counts, and description coverage.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd

from ..utils.logging_utils import setup_colored_logging

setup_colored_logging(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_depth(
    data: Dict[str, Any],
    current_depth: int = 0
) -> Tuple[int, int, List[int]]:
    """
    Recursively calculates min, max, and all depths of nested properties.
    
    Args:
        data: JSON schema dictionary to analyze.
        current_depth: Current nesting depth (default: 0).
        
    Returns:
        Tuple of (min_depth, max_depth, list_of_all_depths)
    """
    depths = [current_depth]
    
    if isinstance(data, dict):
        # Check for properties
        if "properties" in data:
            for key, value in data["properties"].items():
                child_min, child_max, child_depths = calculate_depth(value, current_depth + 1)
                depths.extend(child_depths)
        
        # Check for items.properties
        if "items" in data and isinstance(data["items"], dict):
            if "properties" in data["items"]:
                for key, value in data["items"]["properties"].items():
                    child_min, child_max, child_depths = calculate_depth(value, current_depth + 1)
                    depths.extend(child_depths)
    
    if not depths:
        return (0, 0, [0])
    
    return (min(depths), max(depths), depths)


def count_attributes_with_descriptions(
    data: Dict[str, Any]
) -> Tuple[int, int]:
    """
    Counts total attributes and those with descriptions.
    
    Args:
        data: JSON schema dictionary to analyze.
        
    Returns:
        Tuple of (total_attributes, attributes_with_description)
    """
    total = 0
    with_desc = 0
    
    if isinstance(data, dict):
        # Count direct properties
        if "properties" in data:
            for key, value in data["properties"].items():
                total += 1
                if isinstance(value, dict) and value.get("description"):
                    with_desc += 1
                # Recursively count nested properties
                child_total, child_with_desc = count_attributes_with_descriptions(value)
                total += child_total
                with_desc += child_with_desc
        
        # Count items.properties
        if "items" in data and isinstance(data["items"], dict):
            if "properties" in data["items"]:
                for key, value in data["items"]["properties"].items():
                    total += 1
                    if isinstance(value, dict) and value.get("description"):
                        with_desc += 1
                    child_total, child_with_desc = count_attributes_with_descriptions(value)
                    total += child_total
                    with_desc += child_with_desc
    
    return (total, with_desc)


def analyze_schema(
    json_path: str,
    schema_type: str,
    scenario_name: str
) -> Dict[str, Any]:
    """
    Analyzes a single JSON schema file.
    
    Args:
        json_path: Path to the JSON schema file.
        schema_type: Type of schema (source/target).
        scenario_name: Name of the scenario.
        
    Returns:
        Dictionary with analysis results.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        logger.error(f"File not found: {json_path}")
        raise
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON in file: {json_path}")
        raise
    
    # Calculate depth statistics
    min_depth, max_depth, all_depths = calculate_depth(data)
    avg_depth = sum(all_depths) / len(all_depths) if all_depths else 0
    
    # Count attributes and description coverage
    total_attrs, attrs_with_desc = count_attributes_with_descriptions(data)
    coverage_pct = (attrs_with_desc / total_attrs * 100) if total_attrs > 0 else 0
    
    return {
        "scenario": scenario_name,
        "schema_type": schema_type,
        "total_attributes": total_attrs,
        "min_depth": min_depth,
        "max_depth": max_depth,
        "avg_depth": round(avg_depth, 2),
        "attributes_with_description": attrs_with_desc,
        "description_coverage_pct": round(coverage_pct, 2)
    }


def analyze_scenario(
    source_path: str,
    target_path: str,
    scenario_name: str
) -> pd.DataFrame:
    """
    Analyzes both source and target schemas for a scenario.
    
    Args:
        source_path: Path to source JSON schema.
        target_path: Path to target JSON schema.
        scenario_name: Name of the scenario.
        
    Returns:
        DataFrame with analysis results for both schemas.
    """
    logger.info(f"Analyzing scenario: {scenario_name}")
    
    # Analyze source
    source_results = analyze_schema(source_path, "source", scenario_name)
    logger.info(f"  Source: {source_results['total_attributes']} attributes, depth {source_results['min_depth']}-{source_results['max_depth']}")
    
    # Analyze target
    target_results = analyze_schema(target_path, "target", scenario_name)
    logger.info(f"  Target: {target_results['total_attributes']} attributes, depth {target_results['min_depth']}-{target_results['max_depth']}")
    
    # Combine results
    results_df = pd.DataFrame([source_results, target_results])
    return results_df


def analyze_all_scenarios(
    scenarios: Dict[str, Dict[str, str]],
    output_dir: str = "data/processed"
) -> None:
    """
    Analyzes all configured scenarios and saves results to CSV.
    
    Args:
        scenarios: Dictionary of scenario configurations.
        output_dir: Directory to save analysis CSV files.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for scenario_name, config in scenarios.items():
        logger.info(f"\nProcessing analysis for: {scenario_name}")
        
        # Analyze scenario
        results_df = analyze_scenario(
            config["source_path"],
            config["target_path"],
            scenario_name
        )
        
        # Save to CSV
        output_path = f"{output_dir}/explanatory_analysis_{scenario_name}.csv"
        results_df.to_csv(output_path, index=False)
        logger.info(f"  Saved analysis to: {output_path}")


# Scenario configurations (same as in pair_generator.py)
SCENARIOS = {
    "CIRPASS": {
        "source_path": "data/raw/CIRPASS/MVP Textile DPP.json",
        "target_path": "data/raw/CIRPASS/CIRPASS DPP reference structure.json",
    },
    "Hedge-IoT": {
        "source_path": "data/raw/Hedge-IoT/Pilot 3 Measurement data (FIELD4).json",
        "target_path": "data/raw/Hedge-IoT/SAREF measurements data model.json",
    },
    "fpsl": {
        "source_path": "data/raw/fpsl/exemplary.json",
        "target_path": "data/raw/fpsl/UniversalOrder.json",
    }
}


if __name__ == "__main__":
    analyze_all_scenarios(SCENARIOS)
