"""
Logging Utilities Module

Provides colored logging formatter for console output.
"""

import logging


class ColoredFormatter(logging.Formatter):
    """Formatter that colors log level names in console output."""
    
    # ANSI color codes
    BLUE = "\033[34m"
    YELLOW = "\033[33m"
    ORANGE = "\033[38;5;208m"  # Orange color
    RESET = "\033[0m"
    
    # Map log levels to colors
    LEVEL_COLORS = {
        logging.INFO: BLUE,
        logging.WARNING: YELLOW,
        logging.ERROR: ORANGE,
    }
    
    def format(self, record):
        # Get the original formatted message
        message = super().format(record)
        
        # Colorize the level name if it exists in the message
        level_name = record.levelname
        color = self.LEVEL_COLORS.get(record.levelno, "")
        
        if color:
            # Replace only the first occurrence of the level name (the actual log level)
            # Split on the level name and join with colored version
            parts = message.split(level_name, 1)
            if len(parts) == 2:
                message = f"{parts[0]}{color}{level_name}{self.RESET}{parts[1]}"
        
        return message


def setup_colored_logging(
    level: int = logging.INFO,
    format_str: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers: list = None
) -> None:
    """
    Configure logging with colored console output.
    
    Args:
        level: Logging level (default: logging.INFO)
        format_str: Format string for log messages
        handlers: List of handlers to add (default: StreamHandler to stdout)
    """
    if handlers is None:
        import sys
        handlers = [logging.StreamHandler(sys.stdout)]
    
    # Configure basic logging
    logging.basicConfig(
        level=level,
        format=format_str,
        handlers=handlers
    )
    
    # Apply colored formatter to all StreamHandlers
    for handler in logging.root.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setFormatter(ColoredFormatter(format_str))
