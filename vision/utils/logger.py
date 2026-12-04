"""
utils/logger.py
---------------
Creates the logger used by all project files.
"""

import logging


def setup_logger(level=logging.INFO):
    logger = logging.getLogger("robot_vision")
    if not logger.handlers:  # do not add handlers twice
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
