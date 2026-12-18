"""Shared novelty-search result type and base interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class NoveltyResult:
    query_sequence: str
    closest_match_name: Optional[str]
    closest_match_sequence: Optional[str]
    identity_percent: float
    coverage_percent: float
    database_source: Optional[str]
    method: str                # "biopython_pairwise" | "faiss_embedding" | "mmseqs2" | "blastp"
    novelty_score: float       # 0-1, higher = more novel
    is_novel: bool


class NoveltySearchBase(ABC):
    @abstractmethod
    def search(self, sequence: str) -> NoveltyResult:
        raise NotImplementedError
