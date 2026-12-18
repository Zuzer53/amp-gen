"""Configurable, multi-objective, gated scoring engine.

Replaces v1's hardcoded `0.5*antifungal + 0.3*novelty + 0.2*stability`.
Weights, directions, and gates are read from config/scoring_weights.yaml --
never hardcoded here. Every candidate's per-component scores are returned
alongside the composite so the Ranking Dashboard can show *why* a candidate
ranked where it did, and so weight changes are fully reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from utils.config_loader import scoring_weights
from utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class CandidateScoreBreakdown:
    sequence: str
    component_scores: Dict[str, float]     # normalized [0,1] per component
    composite_score: float                  # 0-100
    passed_gates: bool
    failed_gate_components: List[str] = field(default_factory=list)


class ScoringEngine:
    def __init__(self, config: Optional[dict] = None):
        self.config = (config or scoring_weights())["components"]

    def score(self, component_values: Dict[str, float]) -> CandidateScoreBreakdown:
        """`component_values` must contain a [0,1]-normalized value for every
        component named in config/scoring_weights.yaml (direction already
        applied to the caller's benefit -- e.g. pass 1 - instability_index/100
        for a "maximize stability" component, not the raw instability index).
        """
        failed_gates: List[str] = []
        weighted_sum = 0.0
        total_weight = 0.0

        for name, spec in self.config.items():
            value = component_values.get(name)
            if value is None:
                logger.warning("Missing component '%s' in candidate scoring input; treating as 0.", name)
                value = 0.0
            value = max(0.0, min(1.0, value))

            if spec.get("direction") == "minimize":
                effective = 1.0 - value
            else:
                effective = value

            if spec.get("gate", False):
                threshold = spec.get("threshold", 0.5)
                if effective < threshold:
                    failed_gates.append(name)

            weighted_sum += effective * spec["weight"]
            total_weight += spec["weight"]

        composite = 100.0 * weighted_sum / total_weight if total_weight > 0 else 0.0

        return CandidateScoreBreakdown(
            sequence=component_values.get("_sequence", ""),
            component_scores={k: component_values.get(k, 0.0) for k in self.config},
            composite_score=round(composite, 2),
            passed_gates=(len(failed_gates) == 0),
            failed_gate_components=failed_gates,
        )

    def rank(self, candidates: List[Dict[str, float]], include_gated_failures: bool = False
              ) -> List[CandidateScoreBreakdown]:
        scored = [self.score(c) for c in candidates]
        if not include_gated_failures:
            visible = [s for s in scored if s.passed_gates]
        else:
            visible = scored
        return sorted(visible, key=lambda s: s.composite_score, reverse=True)
