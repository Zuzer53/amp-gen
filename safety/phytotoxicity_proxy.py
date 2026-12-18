"""Plant (phyto)toxicity check.

HONESTY NOTE: as of this writing there is no mature, widely validated public
model for peptide phytotoxicity specifically (unlike hemolysis/general
toxicity, where HemoPI/ToxinPred exist). This module is ALWAYS a proxy flag
(extreme charge / extreme hydrophobicity => plausible non-specific plant
membrane disruption) and must always be reported with `is_proxy=True` and a
visible disclaimer -- never silently upgraded to look like a validated score.
"""
from __future__ import annotations

from safety.base import SafetyCheckBase, SafetyCheckResult
from feature_extraction.descriptors import compute_descriptors
from utils.config_loader import safety_thresholds
from utils.logging_config import get_logger

logger = get_logger(__name__)


class PhytotoxicityProxyCheck(SafetyCheckBase):
    def evaluate(self, sequence: str) -> SafetyCheckResult:
        thresholds = safety_thresholds()["phytotoxicity_proxy"]
        descriptors = compute_descriptors(sequence)
        if descriptors is None:
            return SafetyCheckResult("phytotoxicity_proxy", 0.0, "high", True, "Invalid sequence.")

        charge_flag = abs(descriptors.net_charge) >= thresholds["extreme_charge_threshold"]
        hydro_flag = descriptors.normalized_hydrophobicity >= thresholds["extreme_hydrophobicity_threshold"]

        if charge_flag and hydro_flag:
            score, category = 0.15, "high"
        elif charge_flag or hydro_flag:
            score, category = 0.45, "moderate"
        else:
            score, category = 0.75, "low"

        detail = (
            "[UNVALIDATED PROXY -- no mature public phytotoxicity model exists for "
            f"peptides at this time] net_charge={descriptors.net_charge}, "
            f"normalized_hydrophobicity={descriptors.normalized_hydrophobicity}"
        )
        return SafetyCheckResult("phytotoxicity_proxy", score, category, True, detail)
