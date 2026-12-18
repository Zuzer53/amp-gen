import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from safety.safety_engine import SafetyEngine


def test_safety_engine_runs_all_checks():
    engine = SafetyEngine()
    report = engine.evaluate("GIGKFLHSAKKFGKAFVGEIMNS")
    expected_checks = {"hemolysis", "toxicity", "phytotoxicity_proxy", "aggregation", "protease_stability"}
    assert set(report.results.keys()) == expected_checks
    assert report.overall_risk_category in ("low", "moderate", "high")


def test_phytotoxicity_always_flagged_as_proxy():
    engine = SafetyEngine()
    report = engine.evaluate("GIGKFLHSAKKFGKAFVGEIMNS")
    assert report.results["phytotoxicity_proxy"].is_proxy is True


def test_extreme_charge_flagged_higher_risk():
    engine = SafetyEngine()
    safe = engine.evaluate("AAAAAAAAAAAAAAAA")
    risky = engine.evaluate("KKKKKKKKKKKKKKKK")
    # highly charged homopolymer should not score safer than a neutral one on hemolysis
    assert risky.results["hemolysis"].score <= safe.results["hemolysis"].score
