# LLM Module
# Handles API calls, prompt management, and label parsing.

from .prompt import format_prompt, FIXED_PROMPT_TEMPLATE
from .client import LLMClient, label_pairs
from .real_client import (
    RealLLMClient, 
    label_pairs_with_real_llm, 
    label_pairs_with_available_llms,
    label_pairs_with_model
)

__all__ = [
    "format_prompt", "FIXED_PROMPT_TEMPLATE",
    "LLMClient", 
    "label_pairs",
    "RealLLMClient", 
    "label_pairs_with_real_llm", 
    "label_pairs_with_available_llms",
    "label_pairs_with_model"
]
