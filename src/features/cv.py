"""
Contextual Variability (CV) Module

Computes Cosine distance between CodeBERT embeddings of context strings.
Context strings combine path and description.
"""

import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from transformers import AutoTokenizer, AutoModel
import torch

logger = logging.getLogger(__name__)


# Configuration
MODEL_NAME = "microsoft/codebert-base"
BATCH_SIZE = 8  # For CPU inference
CACHE_DIR = "data/embeddings"

# Initialize tokenizer and model (lazy loading)
_tokenizer = None
_model = None


def get_tokenizer() -> AutoTokenizer:
    """Lazy load tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        logger.info("Loading CodeBERT tokenizer...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def get_model() -> AutoModel:
    """Lazy load model."""
    global _model
    if _model is None:
        logger.info("Loading CodeBERT model...")
        _model = AutoModel.from_pretrained(MODEL_NAME)
    return _model


def create_context_string(
    path: str,
    description: str
) -> str:
    """
    Creates a context string by concatenating path and description.
    
    Args:
        path: Dot-separated path.
        description: Attribute description.
        
    Returns:
        Combined context string.
    """
    return f"{path} {description}".strip()


def get_embedding_cache_path(scenario: str) -> Path:
    """Returns the path for cached embeddings for a scenario."""
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    return Path(CACHE_DIR) / f"{scenario}_embeddings.pkl"


def compute_embeddings(
    texts: List[str],
    batch_size: int = BATCH_SIZE
) -> np.ndarray:
    """
    Computes CodeBERT embeddings for a list of texts.
    
    Args:
        texts: List of text strings to embed.
        batch_size: Batch size for inference.
        
    Returns:
        NumPy array of embeddings (shape: [num_texts, embedding_dim]).
    """
    tokenizer = get_tokenizer()
    model = get_model()
    
    # Tokenize all texts
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=512
    )
    
    embeddings = []
    
    # Process in batches to avoid OOM
    for i in range(0, len(texts), batch_size):
        batch_inputs = {
            key: val[i:i+batch_size] 
            for key, val in inputs.items()
        }
        
        with torch.no_grad():
            outputs = model(**batch_inputs)
        
        # Use mean of last hidden states as embedding
        batch_embeddings = outputs.last_hidden_state.mean(dim=1).numpy()
        embeddings.append(batch_embeddings)
    
    return np.concatenate(embeddings, axis=0)


def load_or_compute_embeddings(
    pairs_df: pd.DataFrame,
    scenario: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads embeddings from cache or computes them if not available.
    
    Args:
        pairs_df: DataFrame with source/target context columns.
        scenario: Scenario name for caching.
        
    Returns:
        Tuple of (source_embeddings, target_embeddings) as NumPy arrays.
    """
    cache_path = get_embedding_cache_path(scenario)
    
    # Create context strings
    source_contexts = pairs_df.apply(
        lambda row: create_context_string(row["source_path"], row["source_description"]),
        axis=1
    ).tolist()
    
    target_contexts = pairs_df.apply(
        lambda row: create_context_string(row["target_path"], row["target_description"]),
        axis=1
    ).tolist()
    
    # Check if cache exists
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as f:
                cached_data = pickle.load(f)
            
            if (cached_data["source_contexts"] == source_contexts and 
                cached_data["target_contexts"] == target_contexts):
                logger.info(f"Loaded embeddings from cache: {cache_path}")
                return cached_data["source_embeddings"], cached_data["target_embeddings"]
        except (KeyError, pickle.PickleError) as e:
            logger.warning(f"Cache invalid or corrupted: {e}")
    
    # Compute embeddings
    logger.info(f"Computing embeddings for {len(source_contexts)} source contexts...")
    source_embeddings = compute_embeddings(source_contexts)
    
    logger.info(f"Computing embeddings for {len(target_contexts)} target contexts...")
    target_embeddings = compute_embeddings(target_contexts)
    
    # Save to cache
    cache_data = {
        "source_contexts": source_contexts,
        "target_contexts": target_contexts,
        "source_embeddings": source_embeddings,
        "target_embeddings": target_embeddings
    }
    
    with open(cache_path, "wb") as f:
        pickle.dump(cache_data, f)
    
    logger.info(f"Saved embeddings to cache: {cache_path}")
    return source_embeddings, target_embeddings


def compute_cv(
    source_embedding: np.ndarray,
    target_embedding: np.ndarray
) -> float:
    """
    Computes Contextual Variability as Cosine distance.
    
    Args:
        source_embedding: Source embedding vector.
        target_embedding: Target embedding vector.
        
    Returns:
        Cosine distance (1 - cosine_similarity).
    """
    return cosine(source_embedding, target_embedding)


def add_cv_column(
    pairs_df: pd.DataFrame,
    scenario: str
) -> pd.DataFrame:
    """
    Adds CV column to a pairs DataFrame.
    
    Args:
        pairs_df: DataFrame with source_path, source_description, 
                 target_path, target_description columns.
        scenario: Scenario name for caching.
        
    Returns:
        DataFrame with added 'CV' column.
    """
    required_cols = ["source_path", "source_description", "target_path", "target_description"]
    if not all(col in pairs_df.columns for col in required_cols):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")
    
    # Load or compute embeddings
    source_embeddings, target_embeddings = load_or_compute_embeddings(pairs_df, scenario)
    
    # Compute CV for all pairs
    cv_values = []
    for i in range(len(pairs_df)):
        cv = compute_cv(source_embeddings[i], target_embeddings[i])
        cv_values.append(cv)
    
    pairs_df["CV"] = cv_values
    logger.info(f"Computed CV for {len(pairs_df)} pairs")
    
    return pairs_df
