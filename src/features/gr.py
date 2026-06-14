"""
Granularity & Resolution (GR) Module

Computes path-based structural distance between attributes.
"""

import logging
from typing import List
import pandas as pd

logger = logging.getLogger(__name__)


def split_path(path: str) -> List[str]:
    """
    Splits a dot-separated path into its components.
    
    Args:
        path: Dot-separated path string.
        
    Returns:
        List of path components.
    """
    return path.split(".") if path else []


def compute_gr(
    source_path: str,
    target_path: str
) -> int:
    """
    Computes Granularity & Resolution distance between two paths.
    
    Counts element-wise mismatches between source and target paths,
    including mismatches due to different lengths.
    
    Args:
        source_path: Source attribute path (dot-separated, lowercased).
        target_path: Target attribute path (dot-separated, lowercased).
        
    Returns:
        Number of mismatched path components.
        
    Example:
        source_path = "a.b.c"
        target_path = "a.x"
        -> mismatches: b vs x, c vs (none) -> 2
    """
    source_components = split_path(source_path)
    target_components = split_path(target_path)
    
    max_len = max(len(source_components), len(target_components))
    mismatches = 0
    
    for i in range(max_len):
        # Get components at position i (or None if out of bounds)
        s_comp = source_components[i] if i < len(source_components) else None
        t_comp = target_components[i] if i < len(target_components) else None
        
        # Count as mismatch if components differ or one is None
        if s_comp != t_comp:
            mismatches += 1
    
    return mismatches


def add_gr_column(
    pairs_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Adds GR column to a pairs DataFrame.
    
    Args:
        pairs_df: DataFrame with source_path and target_path columns.
        
    Returns:
        DataFrame with added 'GR' column.
    """
    if "source_path" not in pairs_df.columns or "target_path" not in pairs_df.columns:
        raise ValueError("DataFrame must contain 'source_path' and 'target_path' columns")
    
    # Compute GR for all pairs
    pairs_df["GR"] = pairs_df.apply(
        lambda row: compute_gr(row["source_path"], row["target_path"]),
        axis=1
    )
    
    logger.info(f"Computed GR for {len(pairs_df)} pairs")
    return pairs_df
