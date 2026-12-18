"""Combined novelty engine: reports BOTH identity-based (alignment) and
embedding-based nearest neighbors side by side, as recommended in the
architecture review -- neither one alone is a defensible "novelty" claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from database.reference_db import ReferencePeptideDatabase
from generation.esm2_generator import ESM2Generator
from novelty.alignment_search import AlignmentNoveltySearch
from novelty.embedding_search import EmbeddingNoveltySearch
from novelty.base import NoveltyResult
from utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class CombinedNoveltyReport:
    identity_result: NoveltyResult
    embedding_result: NoveltyResult
    overall_novelty_score: float   # min of the two novelty scores (conservative)
    overall_is_novel: bool         # novel only if BOTH methods agree


class NoveltyEngine:
    def __init__(self, reference_db: Optional[ReferencePeptideDatabase] = None,
                 embedder: Optional[ESM2Generator] = None):
        self.reference_db = reference_db or ReferencePeptideDatabase()
        self.embedder = embedder or ESM2Generator()
        self.alignment_search = AlignmentNoveltySearch(self.reference_db)
        self.embedding_search = EmbeddingNoveltySearch(self.reference_db, self.embedder)

    def evaluate(self, sequence: str) -> CombinedNoveltyReport:
        identity_result = self.alignment_search.search(sequence)
        embedding_result = self.embedding_search.search(sequence)

        overall_score = min(identity_result.novelty_score, embedding_result.novelty_score)
        overall_novel = identity_result.is_novel and embedding_result.is_novel

        return CombinedNoveltyReport(
            identity_result=identity_result,
            embedding_result=embedding_result,
            overall_novelty_score=round(overall_score, 3),
            overall_is_novel=overall_novel,
        )
