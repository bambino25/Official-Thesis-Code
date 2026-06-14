"""
LLM Client Module

Base classes for LLM API calls.
"""

import logging
from typing import Dict, Optional
import pandas as pd

from .prompt import format_prompt

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Base LLM client class.
    To be extended with real API implementations.
    """
    
    def __init__(self, model_name: str):
        """
        Initialize LLM client.
        
        Args:
            model_name: Name of the model (e.g., "openai", "mistral", "anthropic").
        """
        self.model_name = model_name
    
    def call_api(self, prompt: str) -> str:
        """
        Call the LLM API with the given prompt.
        
        Args:
            prompt: The formatted prompt string.
            
        Returns:
            Raw response string from the API.
            
        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError("API call must be implemented by subclass")
    
    def parse_response(self, response: str) -> int:
        """
        Parses the LLM response to ensure it's a valid binary label.
        
        Args:
            response: Raw response string from API.
            
        Returns:
            Integer 0 or 1.
        """
        response = response.strip()
        if response == "1":
            return 1
        elif response == "0":
            return 0
        else:
            # Try to extract number from response
            for char in response:
                if char in "01":
                    return int(char)
            logger.warning(f"Could not parse response: {response}")
            return 0


def label_pairs(
    pairs_df: pd.DataFrame,
    client: LLMClient,
    label_column: str
) -> pd.DataFrame:
    """
    Labels all pairs in a DataFrame using the given LLM client.
    
    Args:
        pairs_df: DataFrame with attribute pairs.
        client: LLM client instance.
        label_column: Name of the column to store labels (e.g., "y_openai").
        
    Returns:
        DataFrame with added label column.
    """
    required_cols = [
        "source_name", "source_path", "source_description",
        "target_name", "target_path", "target_description"
    ]
    
    if not all(col in pairs_df.columns for col in required_cols):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")
    
    labels = []
    for _, row in pairs_df.iterrows():
        # Format prompt
        prompt = format_prompt(
            row["source_name"],
            row["source_path"],
            row["source_description"],
            row["target_name"],
            row["target_path"],
            row["target_description"]
        )
        
        # Call API
        response = client.call_api(prompt)
        
        # Parse response
        label = client.parse_response(response)
        labels.append(label)
    
    pairs_df[label_column] = labels
    logger.info(f"Labeled {len(pairs_df)} pairs with {client.model_name}")
    
    return pairs_df
