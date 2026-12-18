import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.sequence_utils import (clean_sequence, net_charge, mean_hydrophobicity,
                                   sequence_identity, protease_site_density)
from feature_extraction.descriptors import compute_descriptors
from feature_extraction.secondary_structure import predict_secondary_structure


def test_clean_sequence():
    assert clean_sequence("gikflh123!!") == "GIKFLH"


def test_net_charge_basic():
    assert net_charge("KKKK") == 4.0
    assert net_charge("DDDD") == -4.0
    assert net_charge("AAAA") == 0.0


def test_sequence_identity_identical():
    assert sequence_identity("GIGKFLHS", "GIGKFLHS") == 100.0


def test_sequence_identity_different():
    assert sequence_identity("AAAAAAAA", "KKKKKKKK") == 0.0


def test_protease_site_density_range():
    d = protease_site_density("KRFYWLAAAA")
    assert 0.0 <= d <= 1.0


def test_compute_descriptors_returns_result():
    result = compute_descriptors("GIGKFLHSAKKFGKAFVGEIMNS")
    assert result is not None
    assert result.length == 23
    assert result.hydrophobic_moment_method in (
        "helical_wheel_100deg", "beta_strand_160deg", "linear_non_periodic")


def test_compute_descriptors_invalid_sequence():
    assert compute_descriptors("") is None


def test_secondary_structure_prediction_shape():
    result = predict_secondary_structure("GIGKFLHSAKKFGKAFVGEIMNS")
    assert result.predicted_class in ("helix", "sheet", "coil")
    assert abs(result.helix_fraction + result.sheet_fraction + result.coil_fraction - 1.0) < 1e-6
