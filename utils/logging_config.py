"""Centralized logging setup for AMP-GEN. Every module should call
`get_logger(__name__)` instead of configuring logging itself.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from utils.config_loader import settings, resolve_path

_CONFIGURED = False


def _configure_root_logger():
    global _CONFIGURED
    if _CONFIGURED:
        return
    cfg = settings().get("logging", {})
    level = getattr(logging, cfg.get("level", "INFO").upper(), logging.INFO)
    fmt = cfg.get("format", "%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    logs_dir = resolve_path(settings()["paths"].get("logs_dir", "logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)

    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(logs_dir / "ampgen.log"),
    ]

    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure_root_logger()
    return logging.getLogger(name)
