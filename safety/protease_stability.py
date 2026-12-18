"""Protease stability estimation -- rule-based cleavage-site density proxy
(trypsin/chymotrypsin-like motifs). Not a safety gate on its own, but feeds
into the ranking engine as a stability-relevant signal.
"""
from __future__ import annotations

from safety.base import SafetyCheckBase, SafetyCheckResult
from feature_extraction.descriptors import compute_descriptors
from utils.config_loader import safety_thresholds
from utils.logging_config import get_logger

logger = get_logger(__name__)


class ProteaseStabilityCheck(SafetyCheckBase):
    def evaluate(self, sequence: str) -> SafetyCheckResult:
        thresholds = safety_thresholds()["protease_stability"]
        descriptors = compute_descriptors(sequence)
        if descriptors is None:
            return SafetyCheckResult("protease_stability", 0.0, "high", True, "Invalid sequence.")

        density = descriptors.protease_site_density
        max_acceptable = thresholds["max_acceptable_site_density"]
        score = max(0.0, min(1.0, 1.0 - (density / max(1e-6, max_acceptable * 3))))
        category = "low" if score >= 0.66 else ("moderate" if score >= 0.4 else "high")

        detail = f"[PROXY HEURISTIC] protease cleavage-site density = {density}"
        return SafetyCheckResult("protease_stability", round(score, 3), category, True, detail)
