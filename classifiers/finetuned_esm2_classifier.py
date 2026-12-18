"""Stronger alternative to the Random Forest baseline: a small logistic-
regression/MLP head trained on top of frozen ESM-2 embeddings. Selected via
config/settings.yaml -> classifier.model_type: "finetuned_esm2".

This is deliberately NOT a full transformer fine-tune (too expensive for a
competition/dev environment) -- it is a lightweight head on frozen embeddings,
which is a legitimate and common "fine-tuning" strategy for small peptide
datasets and avoids catastrophic overfitting on a few hundred sequences.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, average_precision_score,
                              f1_score, precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

from classifiers.base import ActivityClassifierBase
from classifiers.dataset_builder import build_dataset, identity_aware_split
from generation.esm2_generator import ESM2Generator
from utils.config_loader import settings, resolve_path
from utils.logging_config import get_logger

logger = get_logger(__name__)


class FinetunedESM2Classifier(ActivityClassifierBase):
    def __init__(self, embedder: Optional[ESM2Generator] = None):
        self.embedder = embedder or ESM2Generator()
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[MLPClassifier] = None
        self.last_eval_metrics: dict = {}

    def train(self) -> "FinetunedESM2Classifier":
        self.embedder.load_models()
        dataset = build_dataset()
        train_idx, test_idx = identity_aware_split(dataset, test_fraction=0.2)

        X = np.array([self.embedder.embed(s) for s in dataset.sequences])
        y = np.array(dataset.labels)

        self.scaler = StandardScaler().fit(X[train_idx])
        X_train = self.scaler.transform(X[train_idx])
        X_test = self.scaler.transform(X[test_idx])
        y_train, y_test = y[train_idx], y[test_idx]

        self.embedding_dim = int(X.shape[1])
        self.model = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2,
                                    max_iter=2000, random_state=42)
        self.model.fit(X_train, y_train)

        if len(set(y_test)) > 1:
            probs = self.model.predict_proba(X_test)[:, 1]
            preds = (probs >= 0.5).astype(int)
            self.last_eval_metrics = {
                "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "average_precision": round(float(average_precision_score(y_test, probs)), 4),
                "f1": round(float(f1_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "split_method": "identity_aware_cluster_split",
                "model": "MLP head on frozen ESM-2 embeddings",
            }
        else:
            self.last_eval_metrics = {"warning": "Test set single-class; dataset too small.",
                                       "n_train": int(len(train_idx)), "n_test": int(len(test_idx))}

        logger.info("Fine-tuned-head classifier trained. Metrics: %s", self.last_eval_metrics)
        return self

    def predict_proba(self, sequence: str) -> float:
        if self.model is None or self.scaler is None:
            raise RuntimeError("Classifier has not been trained or loaded yet.")
        raw = self.embedder.embed(sequence).reshape(1, -1)
        expected = getattr(self.scaler, "n_features_in_", None)
        if expected is not None and raw.shape[1] != expected:
            from classifiers.random_forest_classifier import EmbeddingDimensionMismatch
            raise EmbeddingDimensionMismatch(
                f"Loaded classifier expects {expected}-dim embeddings but the current "
                f"embedder produced {raw.shape[1]} dims (stale model from a different "
                f"embedder environment -- see pipeline.py auto-retrain handling)."
            )
        vec = self.scaler.transform(raw)
        return float(self.model.predict_proba(vec)[0, 1])

    def save(self, path: Optional[str] = None) -> None:
        out_dir = resolve_path(settings()["paths"]["trained_models_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = Path(path) if path else out_dir / "finetuned_esm2_classifier.joblib"
        joblib.dump({"model": self.model, "scaler": self.scaler}, model_path)
        with open(model_path.with_suffix(".metrics.json"), "w") as f:
            json.dump(self.last_eval_metrics, f, indent=2)
        logger.info("Saved fine-tuned-head classifier to %s", model_path)

    def load(self, path: Optional[str] = None) -> "FinetunedESM2Classifier":
        out_dir = resolve_path(settings()["paths"]["trained_models_dir"])
        model_path = Path(path) if path else out_dir / "finetuned_esm2_classifier.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"No saved model at {model_path}. Run training first.")
        blob = joblib.load(model_path)
        self.model, self.scaler = blob["model"], blob["scaler"]
        metrics_path = model_path.with_suffix(".metrics.json")
        if metrics_path.exists():
            with open(metrics_path) as f:
                self.last_eval_metrics = json.load(f)
        return self
