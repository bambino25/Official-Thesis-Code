"""
Real LLM Client Module

Implements actual API calls to OpenAI, Mistral, and Anthropic using LangChain.
Includes automatic rate limiting based on model-specific limits.
"""

import logging
import os
import sys
from typing import Dict, Optional, Union
from dotenv import load_dotenv
import pandas as pd

# Suppress LangChain HTTP request logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("langchain_core").setLevel(logging.WARNING)

from langchain_mistralai import ChatMistralAI
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from .prompt import format_prompt
from src.data_prep.pair_generator import SCENARIOS as MODEL_RATE_LIMITS

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class RealLLMClient:
    """
    Real LLM client that calls actual LLM APIs via LangChain.
    """
    
    def __init__(self, model_name: str = "mistral"):
        """
        Initialize real LLM client.
        
        Args:
            model_name: Name of the model provider ("openai", "mistral", "anthropic").
        """
        self.model_name = model_name
        self.model = self._initialize_model(model_name)
        logger.info(f"Initialized RealLLMClient for {model_name}")
    
    def _initialize_model(self, model_name: str):
        """
        Initialize the appropriate LangChain chat model based on provider.
        
        Args:
            model_name: Name of the model provider.
            
        Returns:
            LangChain chat model instance.
        """
        # Get API key and model from environment
        api_key = os.getenv(f"{model_name.upper()}_API_KEY")
        model_version = os.getenv(f"{model_name.upper()}_MODEL", None)
        
        if not api_key:
            raise ValueError(f"API key for {model_name} not found in environment variables")
        
        if model_name == "mistral":
            model_version = model_version or "mistral-tiny"
            return ChatMistralAI(
                api_key=api_key,
                model_name=model_version,
                temperature=0.2
            )
        elif model_name == "openai":
            model_version = model_version or "gpt-3.5-turbo"
            return ChatOpenAI(
                api_key=api_key,
                model_name=model_version,
                temperature=0.2
            )
        elif model_name == "anthropic":
            model_version = model_version or "claude-4-5-haiku"
            return ChatAnthropic(
                api_key=api_key,
                model_name=model_version
            )
        else:
            raise ValueError(f"Unknown model provider: {model_name}")
    
    def call_api(self, prompt: str) -> str:
        """
        Call the LLM API with the given prompt.
        
        Args:
            prompt: The formatted prompt string.
            
        Returns:
            Raw response string from the API.
        """
        try:
            # Use LangChain's invoke method
            response = self.model.invoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as e:
            logger.error(f"Error calling {self.model_name} API: {e}")
            raise
    
    def parse_response(self, response: str) -> int:
        """
        Parses the LLM response to ensure it's a valid binary label.
        
        Args:
            response: Raw response string from API.
            
        Returns:
            Integer 0 or 1.
            
        Raises:
            ValueError: If response cannot be parsed as binary.
        """
        response = response.strip()
        
        # Try to extract the first digit
        for char in response:
            if char in "01":
                return int(char)
        
        # If no digit found, try to parse as number
        try:
            parsed = int(response)
            if parsed in [0, 1]:
                return parsed
        except (ValueError, TypeError):
            pass
        
        logger.warning(f"Could not parse response: {response}")
        return 0


def get_rate_limit_info(model_name: str) -> Dict[str, float]:
    """
    Get rate limit information for a specific model.
    
    Args:
        model_name: Name of the model (e.g., "mistral-tiny", "gpt-4", "claude-3-sonnet")
        
    Returns:
        Dictionary with rate limit info (requests_per_second, tokens_per_minute)
        or default values if model not found.
    """
    # Get the actual model version from environment or use default
    actual_model = os.getenv(f"{model_name.upper()}_MODEL", model_name)
    
    # Look up rate limits
    if actual_model in MODEL_RATE_LIMITS:
        return MODEL_RATE_LIMITS[actual_model]
    
    # Try with provider prefix
    for key in MODEL_RATE_LIMITS:
        if model_name.lower() in key.lower():
            return MODEL_RATE_LIMITS[key]
    
    # Default conservative rate limits
    logger.warning(f"Rate limits not found for model {model_name}, using defaults")
    return {"requests_per_second": 1, "tokens_per_minute": 10000}


def label_pairs_with_model(
    pairs_df: pd.DataFrame,
    model_name: str,
    column_name: str,
    use_rate_limits: bool = True,
    total: Optional[int] = None
) -> pd.DataFrame:
    """
    Labels all pairs in a DataFrame with a single LLM model.
    Automatically applies rate limiting based on model-specific limits.
    
    Args:
        pairs_df: DataFrame with attribute pairs.
        model_name: Name of the model provider ("openai", "mistral", "anthropic").
        column_name: Name of the column to store labels.
        use_rate_limits: Whether to apply automatic rate limiting (default: True).
        total: Total number for tqdm progress bar (default: len(pairs_df)).
        
    Returns:
        DataFrame with added label column.
    """
    import time
    
    required_cols = [
        "source_name", "source_path", "source_description",
        "target_name", "target_path", "target_description"
    ]
    
    if not all(col in pairs_df.columns for col in required_cols):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")
    
    try:
        client = RealLLMClient(model_name)
        labels = []
        
        # Use conservative rate limits by default (1 RPS for free tier)
        # This ensures we don't hit rate limits
        conservative_delay = 1.0  # 1 second between requests
        
        # Use tqdm for progress bar
        from tqdm import tqdm
        
        # Use provided total or default to len(pairs_df)
        tqdm_total = total if total is not None else len(pairs_df)
        
        # Force tqdm to write to stderr to avoid conflicts with logging
        file = sys.stderr
        
        for idx, row in tqdm(
            pairs_df.iterrows(),
            total=tqdm_total,
            desc=f"Labeling with {model_name}",
            unit="pair",
            file=file,
            ncols=80
        ):
            # Format prompt
            prompt = format_prompt(
                row["source_name"],
                row["source_path"],
                row["source_description"],
                row["target_name"],
                row["target_path"],
                row["target_description"]
            )
            
            # Retry logic with exponential backoff for HTTP failures
            # For HTTP failures: retry 3 times with 60s, 120s, 240s delays, then raise error
            # For rate limits: keep retrying with exponential backoff (capped at 1 hour)
            max_http_retries = 3
            http_retry_delays = [60.0, 120.0, 240.0]
            http_retry_count = 0
            success = False
            
            while http_retry_count <= max_http_retries and not success:
                try:
                    # Call API
                    response = client.call_api(prompt)
                    
                    # Parse response
                    label = client.parse_response(response)
                    labels.append(label)
                    success = True
                    
                except Exception as e:
                    error_str = str(e)
                    
                    # Check if this is a rate limit error
                    is_rate_limit = (
                        "429" in error_str or
                        "rate limit" in error_str.lower() or
                        "rate_limited" in error_str.lower() or
                        "1300" in error_str  # Mistral rate limit code
                    )
                    
                    if is_rate_limit:
                        # Rate limit: retry indefinitely with exponential backoff
                        rate_retry_count = 0
                        rate_max_retries = 100
                        rate_base_wait = 60.0
                        rate_success = False
                        
                        while rate_retry_count < rate_max_retries and not rate_success:
                            try:
                                response = client.call_api(prompt)
                                label = client.parse_response(response)
                                labels.append(label)
                                success = True
                                rate_success = True
                            except Exception as rate_e:
                                rate_error_str = str(rate_e)
                                if "429" in rate_error_str or "rate limit" in rate_error_str.lower() or "rate_limited" in rate_error_str.lower() or "1300" in rate_error_str:
                                    rate_retry_count += 1
                                    rate_wait_time = rate_base_wait * (2 ** (rate_retry_count - 1))
                                    rate_wait_time = min(rate_wait_time, 3600)  # Cap at 1 hour
                                    logger.warning(
                                        f"Rate limit hit for {model_name} at pair {idx}, "
                                        f"retry {rate_retry_count}/{rate_max_retries}, waiting {rate_wait_time:.1f}s"
                                    )
                                    time.sleep(rate_wait_time)
                                else:
                                    # Non-rate-limit error during rate limit handling, bubble up
                                    raise
                        
                        if not rate_success:
                            raise Exception(f"Max rate limit retries exceeded for {model_name} at pair {idx}")
                    else:
                        # HTTP/request failure: retry with fixed delays (60s, 120s, 240s)
                        if http_retry_count < max_http_retries:
                            wait_time = http_retry_delays[http_retry_count]
                            http_retry_count += 1
                            logger.warning(
                                f"HTTP request failed for {model_name} at pair {idx}, "
                                f"retry {http_retry_count}/{max_http_retries}, waiting {wait_time}s: {e}"
                            )
                            time.sleep(wait_time)
                        else:
                            # All HTTP retries exhausted, raise error
                            raise Exception(f"HTTP request failed after {max_http_retries} retries for {model_name} at pair {idx}: {e}")
            
            if not success:
                raise Exception(f"Failed to label pair {idx} with {model_name} after all retries")
            
            # Apply conservative rate limiting between successful requests
            time.sleep(conservative_delay)
        
        pairs_df[column_name] = labels
        logger.info(f"Labeled {len(pairs_df)} pairs with {model_name}")
        
    except Exception as e:
        logger.error(f"Failed to label with {model_name}: {e}")
        # Add column with all 0s if model failed completely
        pairs_df[column_name] = 0
    
    return pairs_df


def label_pairs_with_real_llm(
    pairs_df: pd.DataFrame,
    models: Optional[Dict[str, str]] = None,
    use_rate_limits: bool = True,
    parallel: bool = True,
    total: Optional[int] = None
) -> pd.DataFrame:
    """
    Labels all pairs in a DataFrame using real LLM API calls.
    Can run models in parallel (each model labels all pairs independently).
    
    Args:
        pairs_df: DataFrame with attribute pairs.
        models: Dictionary of model names to column names.
                Default: {"openai": "y_openai", "mistral": "y_mistral", "anthropic": "y_anthropic"}
        use_rate_limits: Whether to apply automatic rate limiting (default: True).
        parallel: Whether to run models in parallel (default: True).
        total: Total number for tqdm progress bar (default: len(pairs_df)).
        
    Returns:
        DataFrame with added label columns.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    if models is None:
        models = {
            "openai": "y_openai",
            "mistral": "y_mistral", 
            "anthropic": "y_anthropic"
        }
    
    if parallel and len(models) > 1:
        # Run models in parallel
        logger.info(f"Running {len(models)} models in parallel...")
        
        with ThreadPoolExecutor(max_workers=len(models)) as executor:
            # Submit all model labeling tasks
            futures = {
                executor.submit(label_pairs_with_model, pairs_df.copy(), model_name, column_name, use_rate_limits, total): 
                (model_name, column_name)
                for model_name, column_name in models.items()
            }
            
            # Collect all results first (thread-safe), then merge into pairs_df
            # This avoids race conditions from multiple threads writing to pairs_df
            results_dict = {}
            for future in as_completed(futures):
                model_name, column_name = futures[future]
                try:
                    result_df = future.result()
                    results_dict[column_name] = result_df[column_name]
                except Exception as e:
                    logger.error(f"Failed to get results for {model_name}: {e}")
                    results_dict[column_name] = 0
            
            # Merge all results into pairs_df (single-threaded, no race condition)
            for column_name, labels in results_dict.items():
                pairs_df[column_name] = labels
        
    else:
        # Run models sequentially
        for model_name, column_name in models.items():
            pairs_df = label_pairs_with_model(pairs_df, model_name, column_name, use_rate_limits, total)
    
    return pairs_df


def label_pairs_with_available_llms(
    pairs_df: pd.DataFrame,
    total: Optional[int] = None
) -> pd.DataFrame:
    """
    Labels pairs with all available LLM models (those with API keys in .env).
    
    Args:
        pairs_df: DataFrame with attribute pairs.
        total: Total number for tqdm progress bar (default: len(pairs_df)).
        
    Returns:
        DataFrame with added label columns for available models.
    """
    # Check which API keys are available
    available_models = []
    
    if os.getenv("MISTRAL_API_KEY"):
        available_models.append(("mistral", "y_mistral"))
    if os.getenv("OPENAI_API_KEY"):
        available_models.append(("openai", "y_openai"))
    if os.getenv("ANTHROPIC_API_KEY"):
        available_models.append(("anthropic", "y_anthropic"))
    
    if not available_models:
        raise RuntimeError("No LLM API keys found in .env. Please set MISTRAL_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY.")
    
    logger.info(f"Found API keys for: {[m[0] for m in available_models]}")
    return label_pairs_with_real_llm(pairs_df, dict(available_models), total=total)
