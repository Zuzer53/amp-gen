"""Hemolysis risk check.

Default implementation is a transparent, documented PROXY heuristic (net
charge + hydrophobic moment), calibrated loosely against published trends
(high cationic charge + high hydrophobic moment => higher hemolytic risk;
Chaudhary et al. 2016, HemoPI). It is explicitly labeled `is_proxy=True`.

============================== SWAPPING IN A REAL MODEL ==============================
If a HemoPI / HemoPI2 trained model (or equivalent) is available, drop its
weights/artifact under:

    data/trained_models/hemolysis_model.joblib

and this module will load and use it automatically instead of the proxy
heuristic (see `_try_load_trained_model`).
========================================================================================
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from safety.base import SafetyCheckBase, SafetyCheckResult
from feature_extraction.descriptors import compute_descriptors
from utils.config_loader import safety_thresholds, settings, resolve_path
from utils.logging_config import get_logger

logger = get_logger(__name__)


class HemolysisSafetyCheck(SafetyCheckBase):
    def __init__(self):
        self.trained_model = self._try_load_trained_model()

    def _try_load_trained_model(self):
        path = resolve_path(settings()["paths"]["trained_models_dir"]) / "hemolysis_model.joblib"
        if path.exists():
            import joblib
            logger.info("Loaded trained hemolysis model from %s", path)
            return joblib.load(path)
        logger.info("No trained hemolysis model found at %s; using documented proxy heuristic.", path)
        return None

    def evaluate(self, sequence: str) -> SafetyCheckResult:
        thresholds = safety_thresholds()["hemolysis"]
        descriptors = compute_descriptors(sequence)
        if descriptors is None:
            return SafetyCheckResult("hemolysis", 0.0, "high", True, "Invalid sequence.")

        if self.trained_model is not None:
            # Real model path -- feature vector construction here should match
            # whatever the dropped-in model expects.
            score = float(self.trained_model.predict_proba([[descriptors.net_charge,
                                                               descriptors.hydrophobic_moment]])[0, 1])
            is_proxy = False
        else:
            charge_risk = min(1.0, abs(descriptors.net_charge) / thresholds["high_risk_charge_threshold"])
            hydro_risk = min(1.0, descriptors.normalized_hydrophobicity /
                              thresholds["high_risk_hydrophobicity_threshold"])
            risk = max(charge_risk, hydro_risk)
            score = max(thresholds["safe_score_floor"], 1.0 - risk)
            is_proxy = True

        if score >= 0.66:
            category = "low"
        elif score >= 0.4:
            category = "moderate"
        else:
            category = "high"

        detail = (
            f"{'[PROXY HEURISTIC] ' if is_proxy else '[TRAINED MODEL] '}"
            f"net_charge={descriptors.net_charge}, "
            f"hydrophobic_moment={descriptors.hydrophobic_moment} "
            f"({descriptors.hydrophobic_moment_method})"
        )
        return SafetyCheckResult("hemolysis", round(score, 3), category, is_proxy, detail)
