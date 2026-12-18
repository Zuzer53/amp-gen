import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranking.scoring_engine import ScoringEngine


def _full_component_values(sequence="TEST", **overrides):
    base = {
        "_sequence": sequence,
        "antifungal_probability": 0.8,
        "novelty_score": 0.7,
        "stability_score": 0.9,
        "hydrophobic_moment_fit": 0.5,
        "structure_confidence": 0.6,
        "hemolysis_safety": 0.8,
        "toxicity_safety": 0.8,
        "aggregation_penalty": 0.1,
    }
    base.update(overrides)
    return base


def test_scoring_engine_produces_0_100_composite():
    engine = ScoringEngine()
    result = engine.score(_full_component_values())
    assert 0 <= result.composite_score <= 100


def test_gate_failure_excludes_from_default_ranking():
    engine = ScoringEngine()
    values = _full_component_values(hemolysis_safety=0.1)  # below default 0.5 gate threshold
    result = engine.score(values)
    assert result.passed_gates is False
    assert "hemolysis_safety" in result.failed_gate_components


def test_rank_excludes_gate_failures_by_default():
    engine = ScoringEngine()
    good = _full_component_values(sequence="GOOD")
    bad = _full_component_values(sequence="BAD", toxicity_safety=0.05)
    ranked = engine.rank([good, bad])
    sequences = [r.sequence for r in ranked]
    assert "GOOD" in sequences
    assert "BAD" not in sequences


def test_rank_can_include_gate_failures_when_requested():
    engine = ScoringEngine()
    bad = _full_component_values(sequence="BAD", toxicity_safety=0.05)
    ranked = engine.rank([bad], include_gated_failures=True)
    assert len(ranked) == 1
    assert ranked[0].passed_gates is False
