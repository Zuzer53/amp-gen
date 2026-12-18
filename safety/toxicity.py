"""General toxicity risk check -- proxy heuristic, swappable for a trained
ToxinPred/ToxinPred2 model. See hemolysis.py docstring for the same
swap-in pattern (data/trained_models/toxicity_model.joblib).
"""
from __future__ import annotations

from safety.base import SafetyCheckBase, SafetyCheckResult
from feature_extraction.descriptors import compute_descriptors
from utils.config_loader import safety_thresholds, settings, resolve_path
from utils.logging_config import get_logger

logger = get_logger(__name__)


class ToxicitySafetyCheck(SafetyCheckBase):
    def __init__(self):
        self.trained_model = self._try_load_trained_model()

    def _try_load_trained_model(self):
        path = resolve_path(settings()["paths"]["trained_models_dir"]) / "toxicity_model.joblib"
        if path.exists():
            import joblib
            logger.info("Loaded trained toxicity model from %s", path)
            return joblib.load(path)
        logger.info("No trained toxicity model found at %s; using documented proxy heuristic.", path)
        return None

    def evaluate(self, sequence: str) -> SafetyCheckResult:
        thresholds = safety_thresholds()["toxicity"]
        descriptors = compute_descriptors(sequence)
        if descriptors is None:
            return SafetyCheckResult("toxicity", 0.0, "high", True, "Invalid sequence.")

        if self.trained_model is not None:
            score = float(self.trained_model.predict_proba([[descriptors.normalized_hydrophobicity,
                                                               descriptors.aromaticity]])[0, 1])
            is_proxy = False
        else:
            hydro_risk = min(1.0, descriptors.normalized_hydrophobicity /
                              thresholds["high_risk_hydrophobicity_threshold"])
            score = max(thresholds["safe_score_floor"], 1.0 - hydro_risk)
            is_proxy = True

        category = "low" if score >= 0.66 else ("moderate" if score >= 0.4 else "high")
        detail = (
            f"{'[PROXY HEURISTIC] ' if is_proxy else '[TRAINED MODEL] '}"
            f"normalized_hydrophobicity={descriptors.normalized_hydrophobicity}"
        )
        return SafetyCheckResult("toxicity", round(score, 3), category, is_proxy, detail)
