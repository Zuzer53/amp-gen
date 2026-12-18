"""Aggregation-tendency check -- lightweight TANGO/AGGRESCAN-style hydrophobic
stretch scan. Relevant both to synthesis feasibility and off-target membrane
effects.
"""
from __future__ import annotations

from safety.base import SafetyCheckBase, SafetyCheckResult
from feature_extraction.descriptors import compute_descriptors
from utils.config_loader import safety_thresholds
from utils.logging_config import get_logger

logger = get_logger(__name__)


class AggregationSafetyCheck(SafetyCheckBase):
    def evaluate(self, sequence: str) -> SafetyCheckResult:
        thresholds = safety_thresholds()["aggregation"]
        descriptors = compute_descriptors(sequence)
        if descriptors is None:
            return SafetyCheckResult("aggregation", 0.0, "high", True, "Invalid sequence.")

        stretch = descriptors.aggregation_stretch_length
        min_stretch = thresholds["min_stretch_length"]

        if stretch >= min_stretch * 2:
            score, category = 0.2, "high"
        elif stretch >= min_stretch:
            score, category = 0.5, "moderate"
        else:
            score, category = 0.85, "low"

        detail = f"[PROXY HEURISTIC] longest hydrophobic stretch = {stretch} residues"
        return SafetyCheckResult("aggregation", score, category, True, detail)
