"""
Terminological Heterogeneity (TH) Module

Computes Levenshtein distance between source and target attribute names.
"""

import logging
from typing import Tuple
import Levenshtein
import pandas as pd

logger = logging.getLogger(__name__)


def compute_th(
    source_name: str,
    target_name: str
) -> int:
    """
    Computes Terminological Heterogeneity as raw Levenshtein distance.
    
    Args:
        source_name: Source attribute name (lowercased).
        target_name: Target attribute name (lowercased).
        
    Returns:
        Levenshtein distance between the two names.
    """
    return Levenshtein.distance(source_name, target_name)


def add_th_column(
    pairs_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Adds TH column to a pairs DataFrame.
    
    Args:
        pairs_df: DataFrame with source_name and target_name columns.
        
    Returns:
        DataFrame with added 'TH' column.
    """
    if "source_name" not in pairs_df.columns or "target_name" not in pairs_df.columns:
        raise ValueError("DataFrame must contain 'source_name' and 'target_name' columns")
    
    # Compute TH for all pairs
    pairs_df["TH"] = pairs_df.apply(
        lambda row: compute_th(row["source_name"], row["target_name"]),
        axis=1
    )
    
    logger.info(f"Computed TH for {len(pairs_df)} pairs")
    return pairs_df
