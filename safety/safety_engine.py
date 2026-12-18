"""Aggregates all safety checks into one report + overall gate decision.

This is the module the ranking engine and the UI's Safety Report tab both
call. A candidate is only excluded from the DEFAULT ranked list if it fails
a check whose scoring_weights.yaml entry has `gate: true` (currently
hemolysis and toxicity) -- see ranking/scoring_engine.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from safety.aggregation import AggregationSafetyCheck
from safety.hemolysis import HemolysisSafetyCheck
from safety.phytotoxicity_proxy import PhytotoxicityProxyCheck
from safety.protease_stability import ProteaseStabilityCheck
from safety.toxicity import ToxicitySafetyCheck
from safety.base import SafetyCheckResult
from utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class SafetyReport:
    sequence: str
    results: Dict[str, SafetyCheckResult] = field(default_factory=dict)
    overall_risk_category: str = "low"
    recommended_action: str = ""


class SafetyEngine:
    def __init__(self):
        self.checks = {
            "hemolysis": HemolysisSafetyCheck(),
            "toxicity": ToxicitySafetyCheck(),
            "phytotoxicity_proxy": PhytotoxicityProxyCheck(),
            "aggregation": AggregationSafetyCheck(),
            "protease_stability": ProteaseStabilityCheck(),
        }

    def evaluate(self, sequence: str) -> SafetyReport:
        results = {name: check.evaluate(sequence) for name, check in self.checks.items()}

        categories = [r.risk_category for r in results.values()]
        if "high" in categories:
            overall = "high"
        elif "moderate" in categories:
            overall = "moderate"
        else:
            overall = "low"

        if overall == "high":
            action = "Reject -- fails one or more safety checks (see detail per check)."
        elif overall == "moderate":
            action = "Requires toxicity/hemolysis validation before synthesis."
        else:
            action = "Proceed to novelty/ranking stage; still requires experimental confirmation."

        return SafetyReport(sequence=sequence, results=results,
                             overall_risk_category=overall, recommended_action=action)
