"""Secondary structure prediction, used to gate which physicochemical
descriptor formula is applied (helical vs non-helical) — see
feature_extraction/descriptors.py.

Two tiers, cheapest first:
  1. Chou-Fasman-style propensity heuristic (no network, no GPU, instant).
  2. If an ESMFold-predicted structure/pLDDT trace is available (structure
     module already computed one for this candidate), refine using per-residue
     confidence — kept here as `refine_with_esmfold_plddt` so the structure
     module can call back into this one without a circular import at load time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# Simplified Chou-Fasman propensity values (helix, sheet, coil) per residue.
# Source: classical Chou & Fasman (1978) propensity tables, abbreviated.
CF_PROPENSITY: Dict[str, Dict[str, float]] = {
    "A": {"H": 1.42, "E": 0.83, "C": 0.66}, "R": {"H": 0.98, "E": 0.93, "C": 0.95},
    "N": {"H": 0.67, "E": 0.89, "C": 1.56}, "D": {"H": 1.01, "E": 0.54, "C": 1.46},
    "C": {"H": 0.70, "E": 1.19, "C": 1.19}, "Q": {"H": 1.11, "E": 1.10, "C": 0.98},
    "E": {"H": 1.51, "E": 0.37, "C": 0.74}, "G": {"H": 0.57, "E": 0.75, "C": 1.56},
    "H": {"H": 1.00, "E": 0.87, "C": 0.95}, "I": {"H": 1.08, "E": 1.60, "C": 0.47},
    "L": {"H": 1.21, "E": 1.30, "C": 0.59}, "K": {"H": 1.16, "E": 0.74, "C": 1.01},
    "M": {"H": 1.45, "E": 1.05, "C": 0.60}, "F": {"H": 1.13, "E": 1.38, "C": 0.60},
    "P": {"H": 0.57, "E": 0.55, "C": 1.52}, "S": {"H": 0.77, "E": 0.75, "C": 1.43},
    "T": {"H": 0.83, "E": 1.19, "C": 0.96}, "W": {"H": 1.08, "E": 1.37, "C": 0.96},
    "Y": {"H": 0.69, "E": 1.47, "C": 1.14}, "V": {"H": 1.06, "E": 1.70, "C": 0.50},
}

VALID_CLASSES = ("helix", "sheet", "coil")


@dataclass
class SecondaryStructureResult:
    predicted_class: str          # "helix" | "sheet" | "coil"
    helix_fraction: float
    sheet_fraction: float
    coil_fraction: float
    method: str                   # "chou_fasman_heuristic" | "esmfold_plddt_refined"
    confidence: float             # 0-1, heuristic method caps around 0.6


def predict_secondary_structure(sequence: str) -> SecondaryStructureResult:
    """Lightweight, no-network secondary structure class prediction.

    This is a heuristic propensity scan, not a trained predictor. It is
    sufficient to gate descriptor choice (helical-wheel math should not be
    applied to a non-helical peptide) but should not be reported as a
    high-confidence structural claim. When ESMFold structure has already been
    computed for a candidate (top-N stage), call `refine_with_esmfold_plddt`
    afterwards for a stronger estimate.
    """
    seq = sequence.strip().upper()
    if not seq:
        return SecondaryStructureResult("coil", 0.0, 0.0, 1.0, "chou_fasman_heuristic", 0.0)

    totals = {"H": 0.0, "E": 0.0, "C": 0.0}
    for aa in seq:
        prop = CF_PROPENSITY.get(aa, {"H": 1.0, "E": 1.0, "C": 1.0})
        for k in totals:
            totals[k] += prop[k]

    n = len(seq)
    helix_frac, sheet_frac, coil_frac = totals["H"] / n, totals["E"] / n, totals["C"] / n
    total = helix_frac + sheet_frac + coil_frac
    helix_frac, sheet_frac, coil_frac = helix_frac / total, sheet_frac / total, coil_frac / total

    if helix_frac >= sheet_frac and helix_frac >= coil_frac:
        predicted = "helix"
    elif sheet_frac >= helix_frac and sheet_frac >= coil_frac:
        predicted = "sheet"
    else:
        predicted = "coil"

    return SecondaryStructureResult(
        predicted_class=predicted,
        helix_fraction=round(helix_frac, 3),
        sheet_fraction=round(sheet_frac, 3),
        coil_fraction=round(coil_frac, 3),
        method="chou_fasman_heuristic",
        confidence=0.55,  # heuristic ceiling — never report this as high confidence
    )


def refine_with_esmfold_plddt(base_result: SecondaryStructureResult,
                               per_residue_plddt: List[float],
                               mean_plddt_helix_prior: float = 70.0) -> SecondaryStructureResult:
    """Refine the heuristic class using ESMFold's per-residue pLDDT confidence,
    when available. High mean pLDDT peptides get their heuristic class trusted
    more; low-pLDDT peptides are downgraded toward 'coil' (disordered), which
    is the physically correct behaviour: low confidence often means the
    peptide really is intrinsically disordered rather than the model failing.
    """
    if not per_residue_plddt:
        return base_result
    mean_plddt = sum(per_residue_plddt) / len(per_residue_plddt)
    if mean_plddt < 50.0:
        return SecondaryStructureResult(
            predicted_class="coil",
            helix_fraction=min(base_result.helix_fraction, 0.2),
            sheet_fraction=min(base_result.sheet_fraction, 0.2),
            coil_fraction=max(base_result.coil_fraction, 0.6),
            method="esmfold_plddt_refined",
            confidence=0.75,
        )
    confidence = min(0.95, 0.5 + (mean_plddt / 200.0))
    return SecondaryStructureResult(
        predicted_class=base_result.predicted_class,
        helix_fraction=base_result.helix_fraction,
        sheet_fraction=base_result.sheet_fraction,
        coil_fraction=base_result.coil_fraction,
        method="esmfold_plddt_refined",
        confidence=round(confidence, 3),
    )
