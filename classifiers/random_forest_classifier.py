"""Random Forest activity classifier trained on ESM-2 embeddings.

Fixes the v1 bug completely: negatives come from classifiers/dataset_builder.py
(real curated non-AMP peptides), never from scrambling positives. Evaluation
uses an identity-aware train/test split so near-duplicate sequences cannot
leak between splits and inflate the reported accuracy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier as SklearnRF
from sklearn.metrics import (accuracy_score, roc_auc_score, average_precision_score,
                              f1_score, precision_score, recall_score)

from classifiers.base import ActivityClassifierBase
from classifiers.dataset_builder import build_dataset, identity_aware_split
from generation.esm2_generator import ESM2Generator
from utils.config_loader import settings, resolve_path
from utils.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingDimensionMismatch(RuntimeError):
    """Raised when a loaded classifier's expected feature count doesn't match
    the current embedder's output dimension -- almost always means the saved
    model was trained against a different embedder (e.g. the 20-dim
    dependency-free fallback vs. real ESM-2 embeddings). See pipeline.py's
    load_or_train_classifier, which catches this and retrains automatically.
    """


class RandomForestActivityClassifier(ActivityClassifierBase):
    def __init__(self, embedder: Optional[ESM2Generator] = None):
        self.embedder = embedder or ESM2Generator()
        self.model: Optional[SklearnRF] = None
        self.last_eval_metrics: dict = {}

    def train(self) -> "RandomForestActivityClassifier":
        self.embedder.load_models()
        dataset = build_dataset()
        train_idx, test_idx = identity_aware_split(dataset, test_fraction=0.2)

        logger.info("Embedding %d sequences for classifier training...", len(dataset.sequences))
        X = np.array([self.embedder.embed(s) for s in dataset.sequences])
        y = np.array(dataset.labels)

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        self.embedding_dim = int(X.shape[1])
        self.model = SklearnRF(n_estimators=300, max_depth=None, class_weight="balanced", random_state=42)
        self.model.fit(X_train, y_train)

        if len(set(y_test)) > 1:
            probs = self.model.predict_proba(X_test)[:, 1]
            preds = (probs >= 0.5).astype(int)
            self.last_eval_metrics = {
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "average_precision": round(float(average_precision_score(y_test, probs)), 4),
                "f1": round(float(f1_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "split_method": "identity_aware_cluster_split",
                "embedding_dim": self.embedding_dim,
            }
        else:
            self.last_eval_metrics = {
                "warning": "Test set contained only one class -- dataset is too small/imbalanced "
                           "for a meaningful held-out evaluation. Add more reference/negative "
                           "peptides (see database/reference_db.py and database/negative_db.py).",
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "embedding_dim": self.embedding_dim,
            }

        logger.info("Classifier trained. Held-out evaluation metrics: %s", self.last_eval_metrics)
        return self

    def predict_proba(self, sequence: str) -> float:
        if self.model is None:
            raise RuntimeError("Classifier has not been trained or loaded yet.")
        vec = self.embedder.embed(sequence).reshape(1, -1)
        expected = getattr(self.model, "n_features_in_", None)
        if expected is not None and vec.shape[1] != expected:
            raise EmbeddingDimensionMismatch(
                f"Loaded classifier expects {expected}-dim embeddings but the current "
                f"embedder produced {vec.shape[1]} dims. This usually means the saved "
                f".joblib was trained in a different environment (e.g. one without "
                f"torch/transformers, which uses a 20-dim fallback embedding, vs. one "
                f"with them, which uses real ESM-2 embeddings). Delete the stale model "
                f"file under data/trained_models/ and retrain (see pipeline.py, which "
                f"auto-retrains on this exact error)."
            )
        return float(self.model.predict_proba(vec)[0, 1])

    def save(self, path: Optional[str] = None) -> None:
        if self.model is None:
            raise RuntimeError("Nothing to save -- train the classifier first.")
        out_dir = resolve_path(settings()["paths"]["trained_models_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = Path(path) if path else out_dir / "random_forest_classifier.joblib"
        joblib.dump(self.model, model_path)
        metrics_path = model_path.with_suffix(".metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(self.last_eval_metrics, f, indent=2)
        logger.info("Saved classifier to %s and metrics to %s", model_path, metrics_path)

    def load(self, path: Optional[str] = None) -> "RandomForestActivityClassifier":
        out_dir = resolve_path(settings()["paths"]["trained_models_dir"])
        model_path = Path(path) if path else out_dir / "random_forest_classifier.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"No saved model at {model_path}. Run training first.")
        self.model = joblib.load(model_path)
        metrics_path = model_path.with_suffix(".metrics.json")
        if metrics_path.exists():
            with open(metrics_path) as f:
                self.last_eval_metrics = json.load(f)
        logger.info("Loaded classifier from %s", model_path)
        return self
