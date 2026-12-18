"""Shared, dependency-light sequence utilities used across feature extraction,
novelty search, and safety modules.
"""
from __future__ import annotations

from typing import Dict, List

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# Kyte-Doolittle hydrophobicity scale
KD_HYDROPHOBICITY: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Approximate residue charge at physiological pH (simplified, side-chain based)
RESIDUE_CHARGE: Dict[str, float] = {
    "D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1,
}

# Simple protease (trypsin/chymotrypsin-like) cleavage-prone residues
PROTEASE_SITE_RESIDUES = set("KRFYWL")


def clean_sequence(sequence: str) -> str:
    """Uppercase and strip non-amino-acid characters."""
    return "".join(ch for ch in sequence.strip().upper() if ch in AMINO_ACIDS)


def is_valid_peptide(sequence: str, min_len: int = 5, max_len: int = 60) -> bool:
    seq = clean_sequence(sequence)
    return min_len <= len(seq) <= max_len and len(seq) == len(sequence.strip())


def net_charge(sequence: str) -> float:
    return sum(RESIDUE_CHARGE.get(aa, 0.0) for aa in sequence)


def mean_hydrophobicity(sequence: str) -> float:
    if not sequence:
        return 0.0
    return sum(KD_HYDROPHOBICITY.get(aa, 0.0) for aa in sequence) / len(sequence)


def normalized_hydrophobicity(sequence: str) -> float:
    """Rescale mean K-D hydrophobicity (~-4.5..4.5) to [0, 1] for use in scoring."""
    raw = mean_hydrophobicity(sequence)
    return max(0.0, min(1.0, (raw + 4.5) / 9.0))


def protease_site_density(sequence: str) -> float:
    if not sequence:
        return 0.0
    hits = sum(1 for aa in sequence if aa in PROTEASE_SITE_RESIDUES)
    return hits / len(sequence)


def longest_hydrophobic_stretch(sequence: str, threshold: float = 0.5, window: int = 5) -> int:
    """Length of the longest contiguous window whose mean hydrophobicity
    (rescaled 0-1) exceeds `threshold` — a lightweight aggregation-tendency proxy.
    """
    seq = clean_sequence(sequence)
    if len(seq) < window:
        return 0
    best = 0
    current = 0
    for i in range(len(seq) - window + 1):
        sub = seq[i:i + window]
        score = normalized_hydrophobicity(sub)
        if score >= threshold:
            current += 1
            best = max(best, current + window - 1)
        else:
            current = 0
    return best


def sequence_identity(seq_a: str, seq_b: str) -> float:
    """Simple ungapped best-offset identity percentage between two sequences.
    Lightweight fallback used when MMseqs2/BLASTP binaries are unavailable
    (see novelty/alignment_search.py for the full pairwise-alignment version).
    """
    a, b = clean_sequence(seq_a), clean_sequence(seq_b)
    if not a or not b:
        return 0.0
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    best = 0
    for offset in range(len(longer) - len(shorter) + 1):
        window = longer[offset:offset + len(shorter)]
        matches = sum(1 for x, y in zip(shorter, window) if x == y)
        best = max(best, matches)
    return 100.0 * best / len(shorter)
