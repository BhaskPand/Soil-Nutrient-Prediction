"""
utils/logger.py  —  Centralised logging for Soil Nitrogen ML
"""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def get_logger(
    name: str,
    log_level: str = "INFO",
    log_dir: str = "logs",
) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File
    try:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(
            os.path.join(log_dir, f"soil_nitrogen_{datetime.now().strftime('%Y%m%d')}.log"),
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception:
        pass

    logger.propagate = False
    return logger


def section(logger: logging.Logger, title: str) -> None:
    logger.info("=" * 55)
    logger.info(f"  {title}")
    logger.info("=" * 55)
