# =============================================================================
# Centralized Logging Configuration
# File: logger_config.py
# =============================================================================

import logging
import os
import sys
from datetime import datetime

LOG_DIR = "logs/"
os.makedirs(LOG_DIR, exist_ok=True)

# Generate a timestamped log file for each run
_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = os.path.join(LOG_DIR, f"pipeline_{_timestamp}.log")


def get_logger(name: str, level: int = logging.DEBUG) -> logging.Logger:
    """
    Create and return a logger that writes to both console and a log file.

    Args:
        name  : Logger name (typically the module name, e.g. __name__)
        level : Minimum log level (default: DEBUG for file, INFO for console)

    Returns:
        Configured logging.Logger instance
    """
    logger = logging.getLogger(name)

    # Prevent adding duplicate handlers if get_logger is called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # ── File handler (captures everything: DEBUG and above) ───────────────
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh.setFormatter(file_fmt)

    # ── Console handler (INFO and above for readability) ──────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(levelname)s] %(name)s — %(message)s"
    )
    ch.setFormatter(console_fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger
