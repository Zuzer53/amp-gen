"""Central YAML configuration loader for AMP-GEN.

Every module reads its configuration through this module rather than
hardcoding paths, weights, or thresholds. Config files live in config/.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


@functools.lru_cache(maxsize=None)
def load_yaml(filename: str) -> Dict[str, Any]:
    """Load and cache a YAML config file by filename (e.g. 'settings.yaml')."""
    path = CONFIG_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def settings() -> Dict[str, Any]:
    return load_yaml("settings.yaml")


def scoring_weights() -> Dict[str, Any]:
    return load_yaml("scoring_weights.yaml")


def safety_thresholds() -> Dict[str, Any]:
    return load_yaml("safety_thresholds.yaml")


def pathogen_registry() -> Dict[str, Any]:
    return load_yaml("pathogen_registry.yaml")


def resolve_path(relative_path: str) -> Path:
    """Resolve a path from settings.yaml relative to the project root."""
    p = Path(relative_path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def clear_cache():
    """Clear cached config (useful for tests or after live UI edits to weights)."""
    load_yaml.cache_clear()
