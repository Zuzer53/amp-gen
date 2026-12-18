"""Builds the labeled train/test dataset for the activity classifier.

THE CORE FIX vs v1: negatives are real, curated non-antimicrobial peptides
(database/negative_db.py) — never `random.sample(list(seq), len(seq))`
scrambles of the positives. Scrambling is explicitly forbidden; see the
assertion in `build_dataset`.

Also fixes the silent train/test leakage risk: splitting is identity-aware
(sequences are clustered by pairwise identity first, then whole clusters are
assigned to train or test) so near-duplicate peptides can't appear on both
sides of the split and inflate reported accuracy.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from database.reference_db import ReferencePeptideDatabase
from database.negative_db import NegativePeptideDatabase
from utils.config_loader import settings
from utils.logging_config import get_logger
from utils.sequence_utils import sequence_identity

logger = get_logger(__name__)


@dataclass
class LabeledDataset:
    sequences: List[str]
    labels: List[int]        # 1 = AMP, 0 = real non-AMP
    cluster_ids: List[int]   # identity-based cluster id, used for splitting


def _cluster_sequences(sequences: List[str], identity_threshold_pct: float) -> List[int]:
    """Greedy single-linkage clustering by pairwise identity. O(n^2) — fine
    for the dataset sizes this platform bundles/expects (hundreds to a few
    thousand). For very large datasets, replace with a real MMseqs2/CD-HIT
    clustering call (see novelty/README_TOOLS.md for the same swap-in point).
    """
    n = len(sequences)
    cluster_ids = [-1] * n
    next_cluster = 0
    for i in range(n):
        if cluster_ids[i] != -1:
            continue
        cluster_ids[i] = next_cluster
        for j in range(i + 1, n):
            if cluster_ids[j] != -1:
                continue
            if sequence_identity(sequences[i], sequences[j]) >= identity_threshold_pct:
                cluster_ids[j] = next_cluster
        next_cluster += 1
    return cluster_ids


def build_dataset() -> LabeledDataset:
    cfg = settings()["classifier"]
    identity_threshold_pct = cfg["identity_cluster_threshold"] * 100.0

    positives = ReferencePeptideDatabase().all_sequences()
    negatives = NegativePeptideDatabase().all_sequences()

    # --- hard guard against the v1 bug reappearing ---
    for neg in negatives:
        for pos in positives:
            if sorted(neg) == sorted(pos) and neg != pos:
                raise ValueError(
                    f"Negative sequence '{neg}' looks like a scrambled version of "
                    f"positive '{pos}' (same composition, different order). "
                    "Scrambled negatives are forbidden in this codebase — use "
                    "database/negative_db.py real non-AMP sources instead."
                )

    sequences = positives + negatives
    labels = [1] * len(positives) + [0] * len(negatives)
    cluster_ids = _cluster_sequences(sequences, identity_threshold_pct)

    logger.info(
        "Built dataset: %d positives, %d negatives, %d identity clusters (>=%.0f%% identity).",
        len(positives), len(negatives), len(set(cluster_ids)), identity_threshold_pct,
    )
    return LabeledDataset(sequences=sequences, labels=labels, cluster_ids=cluster_ids)


def identity_aware_split(dataset: LabeledDataset, test_fraction: float = 0.2,
                          seed: int = 42) -> Tuple[List[int], List[int]]:
    """Split by whole identity-cluster, never splitting a cluster across
    train/test. Returns (train_indices, test_indices).
    """
    rng = random.Random(seed)
    clusters = sorted(set(dataset.cluster_ids))
    rng.shuffle(clusters)
    n_test_clusters = max(1, int(len(clusters) * test_fraction))
    test_clusters = set(clusters[:n_test_clusters])

    train_idx, test_idx = [], []
    for idx, cid in enumerate(dataset.cluster_ids):
        (test_idx if cid in test_clusters else train_idx).append(idx)
    return train_idx, test_idx
