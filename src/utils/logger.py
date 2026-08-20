import logging
import sys
from src.utils.config import Config

def get_logger(name: str) -> logging.Logger:
    """
    Creates and returns a configured logger instance.
    
    Args:
        name (str): The name of the logger, typically __name__ of the calling module.
        
    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger(name)
    
    # Only configure if the logger doesn't already have handlers to prevent duplicate logs
    if not logger.handlers:
        level = getattr(logging, Config.LOG_LEVEL, logging.INFO)
        logger.setLevel(level)
        
        # Create console handler
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        
        # Define log format: [TIMESTAMP] - [LEVEL] - [LOGGER_NAME] - MESSAGE
        formatter = logging.Formatter(
            '%(asctime)s - [%(levelname)s] - %(name)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        
        logger.addHandler(handler)
        
    return logger
