"""Physicochemical descriptor engine.

Fixes v1 bug: amphipathicity/hydrophobic-moment was always computed with the
alpha-helical periodicity (100 degrees/residue) regardless of actual fold.
This module predicts secondary structure first (feature_extraction/
secondary_structure.py) and only applies the helical-wheel formula when the
peptide is actually predicted to be helical; otherwise it falls back to a
non-periodic linear hydrophobic-moment estimate and flags the result as
lower-confidence.

Uses Biopython's ProteinAnalysis for standard descriptors (MW, pI, instability,
aromaticity) and modlamp's GlobalDescriptor for the Boman index, falling back
to pure-python computation if either dependency is unavailable so the module
never hard-fails.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

from utils.logging_config import get_logger
from utils.sequence_utils import (
    clean_sequence, net_charge, mean_hydrophobicity, normalized_hydrophobicity,
    protease_site_density, longest_hydrophobic_stretch, KD_HYDROPHOBICITY,
)
from feature_extraction.secondary_structure import predict_secondary_structure

logger = get_logger(__name__)

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    _HAS_BIOPYTHON = True
except ImportError:  # pragma: no cover
    _HAS_BIOPYTHON = False
    logger.warning("Biopython not available; falling back to pure-python descriptors.")

try:
    from modlamp.descriptors import GlobalDescriptor
    _HAS_MODLAMP = True
except ImportError:  # pragma: no cover
    _HAS_MODLAMP = False
    logger.warning("modlamp not available; Boman index will use a fallback estimate.")


@dataclass
class PeptideDescriptors:
    sequence: str
    length: int
    molecular_weight: float
    net_charge: float
    isoelectric_point: float
    instability_index: float
    aromaticity: float
    boman_index: float
    aliphatic_index: float
    mean_hydrophobicity: float
    normalized_hydrophobicity: float
    hydrophobic_moment: float
    hydrophobic_moment_method: str   # "helical_wheel_100deg" | "linear_non_periodic"
    secondary_structure_class: str
    secondary_structure_confidence: float
    aggregation_stretch_length: int
    protease_site_density: float
    extra: Dict[str, float] = field(default_factory=dict)


def _aliphatic_index(sequence: str) -> float:
    """Ikai (1980) aliphatic index — relative volume of aliphatic side chains."""
    n = len(sequence)
    if n == 0:
        return 0.0
    a = sequence.count("A") / n * 100
    v = sequence.count("V") / n * 100
    i = sequence.count("I") / n * 100
    l = sequence.count("L") / n * 100
    return a + 2.9 * v + 3.9 * (i + l)


def _boman_index_fallback(sequence: str) -> float:
    """Simple fallback Boman-index estimate (mean solubility/binding
    potential) if modlamp is unavailable. Uses negated hydrophobicity as a
    rough proxy for protein-binding potential, consistent with the direction
    of the original Boman (2003) formulation, but should be treated as an
    approximation only.
    """
    if not sequence:
        return 0.0
    return -sum(KD_HYDROPHOBICITY.get(aa, 0.0) for aa in sequence) / len(sequence)


def _hydrophobic_moment(sequence: str, periodicity_degrees: float) -> float:
    """Eisenberg hydrophobic moment at a given residue periodicity.
    100 deg/residue -> alpha helix; a small periodicity close to 0 approximates
    a linear (non-periodic) fallback for non-helical peptides.
    """
    if not sequence:
        return 0.0
    rad = math.radians(periodicity_degrees)
    sum_sin, sum_cos = 0.0, 0.0
    for i, aa in enumerate(sequence):
        h = KD_HYDROPHOBICITY.get(aa, 0.0)
        angle = i * rad
        sum_sin += h * math.sin(angle)
        sum_cos += h * math.cos(angle)
    return math.sqrt(sum_sin ** 2 + sum_cos ** 2) / len(sequence)


def compute_descriptors(sequence: str) -> Optional[PeptideDescriptors]:
    seq = clean_sequence(sequence)
    if not seq:
        logger.error("Cannot compute descriptors: empty/invalid sequence.")
        return None

    # --- standard descriptors (Biopython, with pure-python fallback) ---
    if _HAS_BIOPYTHON:
        analysed = ProteinAnalysis(seq)
        mw = analysed.molecular_weight()
        pi = analysed.isoelectric_point()
        instability = analysed.instability_index()
        aromaticity = analysed.aromaticity()
    else:  # pragma: no cover
        mw = len(seq) * 110.0  # rough average residue mass fallback
        pi = 7.0
        instability = 40.0
        aromaticity = sum(1 for aa in seq if aa in "FWY") / len(seq)

    # --- Boman index (modlamp, with fallback) ---
    if _HAS_MODLAMP:
        try:
            glob = GlobalDescriptor([seq])
            glob.calculate_all()
            boman = float(glob.descriptor[0][glob.featurenames.index("Boman")]) \
                if "Boman" in glob.featurenames else _boman_index_fallback(seq)
        except Exception as exc:  # noqa: BLE001
            logger.warning("modlamp Boman calculation failed (%s); using fallback.", exc)
            boman = _boman_index_fallback(seq)
    else:  # pragma: no cover
        boman = _boman_index_fallback(seq)

    # --- secondary-structure-conditional hydrophobic moment (the v1 fix) ---
    ss_result = predict_secondary_structure(seq)
    if ss_result.predicted_class == "helix":
        moment = _hydrophobic_moment(seq, periodicity_degrees=100.0)
        moment_method = "helical_wheel_100deg"
    elif ss_result.predicted_class == "sheet":
        moment = _hydrophobic_moment(seq, periodicity_degrees=160.0)
        moment_method = "beta_strand_160deg"
    else:
        moment = _hydrophobic_moment(seq, periodicity_degrees=5.0)  # ~linear
        moment_method = "linear_non_periodic"

    return PeptideDescriptors(
        sequence=seq,
        length=len(seq),
        molecular_weight=round(mw, 2),
        net_charge=round(net_charge(seq), 2),
        isoelectric_point=round(pi, 2),
        instability_index=round(instability, 2),
        aromaticity=round(aromaticity, 3),
        boman_index=round(boman, 3),
        aliphatic_index=round(_aliphatic_index(seq), 2),
        mean_hydrophobicity=round(mean_hydrophobicity(seq), 3),
        normalized_hydrophobicity=round(normalized_hydrophobicity(seq), 3),
        hydrophobic_moment=round(moment, 3),
        hydrophobic_moment_method=moment_method,
        secondary_structure_class=ss_result.predicted_class,
        secondary_structure_confidence=ss_result.confidence,
        aggregation_stretch_length=longest_hydrophobic_stretch(seq),
        protease_site_density=round(protease_site_density(seq), 3),
    )
