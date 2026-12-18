import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifiers.dataset_builder import build_dataset, identity_aware_split, _cluster_sequences


def test_build_dataset_has_both_classes():
    dataset = build_dataset()
    assert 1 in dataset.labels
    assert 0 in dataset.labels


def test_no_negative_is_a_scramble_of_a_positive():
    """Direct regression guard for the v1 bug: negatives must never be
    composition-identical (scrambled) versions of any positive sequence."""
    dataset = build_dataset()
    positives = [s for s, l in zip(dataset.sequences, dataset.labels) if l == 1]
    negatives = [s for s, l in zip(dataset.sequences, dataset.labels) if l == 0]
    for neg in negatives:
        for pos in positives:
            assert not (sorted(neg) == sorted(pos) and neg != pos), (
                f"Negative '{neg}' is a scramble of positive '{pos}'"
            )


def test_identity_aware_split_no_cluster_overlap():
    dataset = build_dataset()
    train_idx, test_idx = identity_aware_split(dataset, test_fraction=0.3)
    train_clusters = {dataset.cluster_ids[i] for i in train_idx}
    test_clusters = {dataset.cluster_ids[i] for i in test_idx}
    assert train_clusters.isdisjoint(test_clusters)


def test_clustering_groups_identical_sequences():
    seqs = ["AAAAAAAAAA", "AAAAAAAAAA", "KKKKKKKKKK"]
    clusters = _cluster_sequences(seqs, identity_threshold_pct=90.0)
    assert clusters[0] == clusters[1]
    assert clusters[2] != clusters[0]
