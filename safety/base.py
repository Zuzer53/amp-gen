"""Shared result type and base interface for all safety checks."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class SafetyCheckResult:
    check_name: str
    score: float          # 0-1, higher = safer
    risk_category: str    # "low" | "moderate" | "high"
    is_proxy: bool        # True if this is a heuristic proxy, not a trained/validated model
    detail: str


class SafetyCheckBase(ABC):
    @abstractmethod
    def evaluate(self, sequence: str) -> SafetyCheckResult:
        raise NotImplementedError
