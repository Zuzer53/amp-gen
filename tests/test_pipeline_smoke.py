"""End-to-end smoke test. Uses the pure-python fallback paths in the
generator/classifier (no network/model-weight download required), so this
test can run in any environment, including fully offline CI.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from novelty.novelty_engine import NoveltyEngine
from database.reference_db import ReferencePeptideDatabase
from generation.esm2_generator import ESM2Generator
from ranking.scoring_engine import ScoringEngine
from safety.safety_engine import SafetyEngine
from feature_extraction.descriptors import compute_descriptors


def test_full_wiring_without_network():
    """Every module should be importable and callable even if the ESM-2
    transformer weights fail to download (offline sandbox) -- generation and
    embedding fall back to deterministic, dependency-free implementations.
    """
    sequence = "GIGKFLHSAKKFGKAFVGEIMNS"

    descriptors = compute_descriptors(sequence)
    assert descriptors is not None

    safety_report = SafetyEngine().evaluate(sequence)
    assert safety_report.overall_risk_category in ("low", "moderate", "high")

    ref_db = ReferencePeptideDatabase()
    embedder = ESM2Generator()
    novelty_report = NoveltyEngine(ref_db, embedder).evaluate(sequence)
    assert 0.0 <= novelty_report.overall_novelty_score <= 1.0

    engine = ScoringEngine()
    values = {
        "_sequence": sequence,
        "antifungal_probability": 0.5,
        "novelty_score": novelty_report.overall_novelty_score,
        "stability_score": 0.7,
        "hydrophobic_moment_fit": 0.5,
        "structure_confidence": 0.5,
        "hemolysis_safety": safety_report.results["hemolysis"].score,
        "toxicity_safety": safety_report.results["toxicity"].score,
        "aggregation_penalty": 1 - safety_report.results["aggregation"].score,
    }
    breakdown = engine.score(values)
    assert 0 <= breakdown.composite_score <= 100
