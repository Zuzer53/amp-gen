"""Builds the per-candidate Validation Readiness Report.

This is the single artifact that enforces the platform's core honesty rule:
every candidate is labeled with a STAGE, never with an unqualified claim like
"antifungal peptide". See STAGE_LABELS below.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from feature_extraction.descriptors import compute_descriptors, PeptideDescriptors
from novelty.novelty_engine import CombinedNoveltyReport
from ranking.scoring_engine import CandidateScoreBreakdown
from safety.safety_engine import SafetyReport
from structure.esmfold_predictor import StructurePredictionResult
from utils.logging_config import get_logger

logger = get_logger(__name__)

STAGE_LABELS = {
    "computational_candidate": "Computational Candidate",
    "mechanistically_plausible": "Mechanistically Plausible Candidate (membrane simulation exported)",
    "structurally_stable": "Structurally Stable Candidate (MD exported)",
    "experimentally_active": "Experimentally Active Candidate (requires uploaded MIC assay data)",
    "field_validated": "Field-Validated Candidate (requires uploaded greenhouse/in-planta data)",
}


@dataclass
class ValidationReadinessReport:
    sequence: str
    conditioning_mode: str
    descriptors: Optional[PeptideDescriptors]
    safety_report: Optional[SafetyReport]
    novelty_report: Optional[CombinedNoveltyReport]
    score_breakdown: Optional[CandidateScoreBreakdown]
    structure_result: Optional[StructurePredictionResult]
    current_stage: str
    recommended_next_step: str
    disclaimers: list = field(default_factory=list)
    source_model: Optional[str] = None  # "esm2" or "protgpt2" -- which generator produced this candidate


def build_report(sequence: str,
                  conditioning_mode: str,
                  safety_report: SafetyReport,
                  novelty_report: CombinedNoveltyReport,
                  score_breakdown: CandidateScoreBreakdown,
                  structure_result: Optional[StructurePredictionResult] = None,
                  source_model: Optional[str] = None,
                  ) -> ValidationReadinessReport:

    descriptors = compute_descriptors(sequence)

    if safety_report.overall_risk_category == "high":
        stage = "computational_candidate"
        next_step = "Reject -- fails one or more safety gates. Do not proceed to synthesis."
    elif not score_breakdown.passed_gates:
        stage = "computational_candidate"
        next_step = "Reject -- did not pass configured ranking gates (see failed_gate_components)."
    elif safety_report.overall_risk_category == "moderate":
        stage = "computational_candidate"
        next_step = "Requires toxicity/hemolysis experimental validation before synthesis."
    elif structure_result and structure_result.success and (structure_result.mean_plddt or 0) < 50:
        stage = "computational_candidate"
        next_step = "Requires structural confirmation -- low ESMFold confidence (mean pLDDT < 50)."
    else:
        stage = "computational_candidate"
        next_step = "Proceed to synthesis for experimental MIC assay validation."

    disclaimers = [
        "This report reflects computational predictions only. No experimental "
        "antifungal activity has been measured for this candidate.",
    ]
    if conditioning_mode == "unconditioned_fallback":
        disclaimers.append(
            "Generation fell back to unconditioned mode: insufficient annotated "
            "reference peptides existed for the selected pathogen to support "
            "retrieval-conditioned generation. This candidate is NOT conditioned "
            "on pathogen-specific biology."
        )
    if any(r.is_proxy for r in safety_report.results.values()):
        disclaimers.append(
            "One or more safety scores are unvalidated heuristic proxies (see "
            "per-check 'detail' field) rather than trained, published models."
        )

    return ValidationReadinessReport(
        sequence=sequence,
        conditioning_mode=conditioning_mode,
        descriptors=descriptors,
        safety_report=safety_report,
        novelty_report=novelty_report,
        score_breakdown=score_breakdown,
        structure_result=structure_result,
        current_stage=STAGE_LABELS[stage],
        recommended_next_step=next_step,
        disclaimers=disclaimers,
        source_model=source_model,
    )


def report_to_dict(report: ValidationReadinessReport) -> Dict:
    """Flatten a report into a JSON/CSV-friendly dict for export."""
    d = {
        "sequence": report.sequence,
        "source_model": report.source_model,
        "conditioning_mode": report.conditioning_mode,
        "current_stage": report.current_stage,
        "recommended_next_step": report.recommended_next_step,
        "disclaimers": " | ".join(report.disclaimers),
    }
    if report.descriptors:
        d.update({f"descriptor_{k}": v for k, v in report.descriptors.__dict__.items() if k != "extra"})
    if report.safety_report:
        d["overall_safety_risk"] = report.safety_report.overall_risk_category
        for name, result in report.safety_report.results.items():
            d[f"safety_{name}_score"] = result.score
            d[f"safety_{name}_category"] = result.risk_category
    if report.novelty_report:
        d["novelty_identity_percent"] = report.novelty_report.identity_result.identity_percent
        d["novelty_closest_match"] = report.novelty_report.identity_result.closest_match_name
        d["novelty_overall_score"] = report.novelty_report.overall_novelty_score
        d["novelty_is_novel"] = report.novelty_report.overall_is_novel
    if report.score_breakdown:
        d["composite_score"] = report.score_breakdown.composite_score
        d["passed_gates"] = report.score_breakdown.passed_gates
    if report.structure_result:
        d["structure_success"] = report.structure_result.success
        d["structure_mean_plddt"] = report.structure_result.mean_plddt
    return d
