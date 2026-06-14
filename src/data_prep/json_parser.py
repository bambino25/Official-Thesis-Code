"""
JSON Parser Module

Extracts attributes (name, path, description) from nested JSON schemas.
Handles flattening of nested structures by concatenating keys with '.'.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd

# Import and setup colored logging
from utils.logging_utils import setup_colored_logging

# Configure logging with colored console output
setup_colored_logging(level=logging.INFO)

logger = logging.getLogger(__name__)


def flatten_json(
    data: Dict[str, Any],
    parent_key: str = "",
    sep: str = "."
) -> Dict[str, Any]:
    """
    Flattens a nested JSON schema dictionary by concatenating keys with separator.
    Handles JSON Schema format where attributes are under 'properties' key.
    Also handles items.properties for array of objects.
    Each attribute with its own properties becomes a path.
    
    Args:
        data: Nested dictionary to flatten.
        parent_key: Base key for recursion (default: "").
        sep: Separator for concatenating keys (default: ".").
        
    Returns:
        Flattened dictionary with keys as dot-separated paths.
        Each path points to the attribute's schema definition.
        
    Example:
        {"properties": {"a": {"type": "string"}}} -> {"a": {"type": "string"}}
        {"properties": {"a": {"properties": {"b": {"type": "number"}}}}} -> {"a": {...}, "a.b": {"type": "number"}}
        {"properties": {"a": {"items": {"properties": {"b": {"type": "string"}}}}}} -> {"a": {...}, "a.b": {"type": "string"}}
    """
    items: Dict[str, Any] = {}
    
    # Handle JSON Schema properties
    if isinstance(data, dict) and "properties" in data:
        # This is a JSON Schema object with properties
        for key, value in data["properties"].items():
            new_key = f"{parent_key}{sep}{key}" if parent_key else key
            
            # Always add the current attribute to items
            items[new_key] = value
            
            # Recursively flatten nested properties if they exist
            if isinstance(value, dict) and "properties" in value:
                items.update(flatten_json(value, new_key, sep=sep))
            
            # Handle items.properties pattern (array of objects)
            elif isinstance(value, dict) and "items" in value and isinstance(value["items"], dict) and "properties" in value["items"]:
                # Flatten the properties inside items
                items.update(flatten_json(value["items"], new_key, sep=sep))
    else:
        # Regular dict, flatten normally
        for key, value in data.items():
            # Skip metadata keys
            if key in ["$schema", "title", "description", "additionalProperties", "type", "format", "items", "required", "enum", "minimum", "maximum", "minItems", "pattern"]:
                continue
            new_key = f"{parent_key}{sep}{key}" if parent_key else key
            
            # Add current level
            items[new_key] = value
            
            if isinstance(value, dict):
                items.update(flatten_json(value, new_key, sep=sep))
            else:
                items[new_key] = value
    
    return items


def extract_attributes(
    json_path: str,
    schema_id: str
) -> pd.DataFrame:
    """
    Extracts attributes from a JSON schema file.
    Handles JSON Schema format where attributes are nested under 'properties'.
    
    Args:
        json_path: Path to the JSON schema file.
        schema_id: Identifier for the schema (e.g., "CIRPASS_source").
        
    Returns:
        DataFrame with columns: [name, path, description, schema_id]
        - name: Attribute name (last part of path)
        - path: Full dot-separated path
        - description: Attribute description (if available, else empty string)
        - schema_id: Schema identifier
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
    
    # Flatten the JSON structure
    flattened = flatten_json(data)
    
    # Extract attributes
    attributes = []
    for path, value in flattened.items():
        # Handle both dict and primitive values
        if isinstance(value, dict):
            # If value is a dict, extract description from schema fields only
            description = value.get("description", "")
            if not description:
                # Try other common description fields
                description = value.get("title", "") or value.get("def", "") or value.get("comment", "")
            # If still no description, leave it empty (don't use type/format)
        else:
            # Primitive value: use path as name, value as description
            description = str(value) if value else ""
        
        # Get the attribute name from the path
        name = path.split(".")[-1]
        
        attributes.append({
            "name": name.lower(),
            "path": path.lower(),
            "description": description.lower(),
            "schema_id": schema_id
        })
    
    return pd.DataFrame(attributes)


def parse_schema_pair(
    source_path: str,
    target_path: str,
    source_id: str,
    target_id: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parses a pair of source and target JSON schemas.
    
    Args:
        source_path: Path to source JSON schema.
        target_path: Path to target JSON schema.
        source_id: Identifier for source schema.
        target_id: Identifier for target schema.
        
    Returns:
        Tuple of (source_df, target_df) DataFrames.
    """
    logger.info(f"Parsing source schema: {source_path}")
    source_df = extract_attributes(source_path, source_id)
    logger.info(f"  Extracted {len(source_df)} attributes from source")
    
    logger.info(f"Parsing target schema: {target_path}")
    target_df = extract_attributes(target_path, target_id)
    logger.info(f"  Extracted {len(target_df)} attributes from target")
    
    return source_df, target_df


def generate_pairs(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    scenario_name: str
) -> pd.DataFrame:
    """
    Generates Cartesian product of source and target attributes.
    
    Args:
        source_df: Source attributes DataFrame.
        target_df: Target attributes DataFrame.
        scenario_name: Name of the scenario (e.g., "CIRPASS").
        
    Returns:
        DataFrame with all source-target pairs and columns:
        [source_name, source_path, source_description, 
         target_name, target_path, target_description,
         scenario]
    """
    # Create cross join
    pairs = pd.merge(
        source_df,
        target_df,
        how="cross",
        suffixes=("_source", "_target")
    )
    
    # Rename columns for clarity
    pairs = pairs.rename(columns={
        "name_source": "source_name",
        "path_source": "source_path",
        "description_source": "source_description",
        "schema_id_source": "source_schema",
        "name_target": "target_name",
        "path_target": "target_path",
        "description_target": "target_description",
        "schema_id_target": "target_schema"
    })
    
    # Add scenario identifier
    pairs["scenario"] = scenario_name
    
    # Drop schema_id columns if they exist (redundant with scenario)
    if "source_schema" in pairs.columns:
        pairs = pairs.drop(columns=["source_schema", "target_schema"])
    
    logger.info(f"Generated {len(pairs)} pairs for scenario: {scenario_name}")
    return pairs


def save_pairs(
    pairs_df: pd.DataFrame,
    output_path: str
) -> None:
    """
    Saves pairs DataFrame to CSV.
    
    Args:
        pairs_df: DataFrame containing attribute pairs.
        output_path: Path to save the CSV file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pairs_df.to_csv(output_path, index=False)
    logger.info(f"Saved pairs to: {output_path}")
