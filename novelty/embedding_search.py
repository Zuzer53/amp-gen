"""FAISS embedding-based novelty / nearest-neighbor search.

Complements alignment_search.py: catches semantically/structurally similar
peptides that fall below strict sequence-identity thresholds. This is
explicitly a SECONDARY signal (see database docstrings) -- report both
identity-based and embedding-based closest neighbors, never one alone.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from database.reference_db import ReferencePeptideDatabase
from generation.esm2_generator import ESM2Generator
from novelty.base import NoveltyResult, NoveltySearchBase
from utils.config_loader import settings
from utils.logging_config import get_logger
from utils.sequence_utils import clean_sequence

logger = get_logger(__name__)

try:
    import faiss
    _HAS_FAISS = True
except ImportError:  # pragma: no cover
    _HAS_FAISS = False
    logger.warning("faiss not installed; embedding novelty search will use a "
                    "pure-numpy cosine-similarity fallback (fine for small "
                    "reference DBs, install faiss-cpu for large-scale use).")


class EmbeddingNoveltySearch(NoveltySearchBase):
    def __init__(self, reference_db: Optional[ReferencePeptideDatabase] = None,
                 embedder: Optional[ESM2Generator] = None):
        self.reference_db = reference_db or ReferencePeptideDatabase()
        self.embedder = embedder or ESM2Generator()
        self._index = None
        self._names = []
        self._sequences = []
        self._sources = []
        self._build_index()

    def _build_index(self):
        # load_models() is idempotent (checks self._loaded) but calling it here
        # during __init__ forces an extra log message and model-load path even
        # when the same ESM2Generator instance is already loaded upstream.
        # The guard below avoids redundant initialization when the shared
        # embedder (injected from pipeline.py) is already warm.
        if not self.embedder._loaded:
            self.embedder.load_models()
        vectors = []
        for _, row in self.reference_db.df.iterrows():
            vectors.append(self.embedder.embed(row["sequence"]))
            self._names.append(row["name"])
            self._sequences.append(row["sequence"])
            self._sources.append(row["source"])

        if not vectors:
            logger.warning("Reference database is empty; embedding novelty search disabled.")
            return

        matrix = np.array(vectors, dtype="float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms  # normalize for cosine similarity via inner product

        if _HAS_FAISS:
            self._index = faiss.IndexFlatIP(matrix.shape[1])
            self._index.add(matrix)
        else:
            self._index = matrix  # fallback: dense matrix, brute-force search

    def search(self, sequence: str) -> NoveltyResult:
        seq = clean_sequence(sequence)
        threshold = settings()["novelty"]["embedding_similarity_threshold"]

        if self._index is None:
            return NoveltyResult(seq, None, None, 0.0, 0.0, None, "faiss_embedding", 1.0, True)

        query_vec = self.embedder.embed(seq).astype("float32").reshape(1, -1)
        qnorm = np.linalg.norm(query_vec)
        if qnorm > 0:
            query_vec = query_vec / qnorm

        if _HAS_FAISS:
            similarities, indices = self._index.search(query_vec, 1)
            best_sim = float(similarities[0][0])
            best_idx = int(indices[0][0])
        else:
            sims = (self._index @ query_vec.T).flatten()
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

        novelty_score = max(0.0, 1.0 - best_sim)
        is_novel = best_sim < threshold

        return NoveltyResult(
            query_sequence=seq,
            closest_match_name=self._names[best_idx],
            closest_match_sequence=self._sequences[best_idx],
            identity_percent=round(best_sim * 100, 2),  # cosine similarity, reported as %, not true identity
            coverage_percent=100.0,
            database_source=self._sources[best_idx],
            method="faiss_embedding" if _HAS_FAISS else "numpy_cosine_fallback",
            novelty_score=round(novelty_score, 3),
            is_novel=is_novel,
        )
