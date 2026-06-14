"""
Prompt Module

Contains the fixed prompt template for LLM matching.
"""

FIXED_PROMPT_TEMPLATE = """You are an expert in schema matching. Given a source attribute and a target attribute, determine if they are a semantic match.

A match is if the attributes describe a concept that is one of the following:
- exactMatch (the concepts are equivalent)
- closeMatch (the concepts are very similar but not identical)
- relatedMatch (the concepts are related)
- broadMatch (one concept is broader than the other)
- narrowMatch (one concept is more specific than the other)

Source Attribute: {source_name}
Source Path: {source_path}
Source Description: {source_description}

Target Attribute: {target_name}
Target Path: {target_path}
Target Description: {target_description}

Are these two attributes a semantic match according to the definitions above? Respond with ONLY a single number: 1 for yes, 0 for no."""


def format_prompt(
    source_name: str,
    source_path: str,
    source_description: str,
    target_name: str,
    target_path: str,
    target_description: str
) -> str:
    """
    Formats the fixed prompt with attribute information.
    
    Args:
        source_name: Source attribute name.
        source_path: Source attribute path.
        source_description: Source attribute description.
        target_name: Target attribute name.
        target_path: Target attribute path.
        target_description: Target attribute description.
        
    Returns:
        Formatted prompt string.
    """
    return FIXED_PROMPT_TEMPLATE.format(
        source_name=source_name,
        source_path=source_path,
        source_description=source_description,
        target_name=target_name,
        target_path=target_path,
        target_description=target_description
    )
