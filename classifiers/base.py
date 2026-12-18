"""Abstract interface every activity classifier must implement, so the
pipeline can swap random_forest_classifier.py for finetuned_esm2_classifier.py
(or any future model) purely via config/settings.yaml -> classifier.model_type.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class ActivityClassifierBase(ABC):
    @abstractmethod
    def train(self) -> "ActivityClassifierBase":
        """Fit the model on the dataset from classifiers/dataset_builder.py
        and return self. Must also compute and log held-out evaluation metrics.
        """
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, sequence: str) -> float:
        """Return P(sequence is an antimicrobial/antifungal-active peptide)."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self, path: str) -> "ActivityClassifierBase":
        raise NotImplementedError
