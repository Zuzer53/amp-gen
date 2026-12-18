"""Abstract interface every generative engine must implement."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional


class PeptideGeneratorBase(ABC):
    @abstractmethod
    def load_models(self) -> None:
        """Lazily load underlying transformer weights. Must be safe to call
        more than once (no-op if already loaded).
        """
        raise NotImplementedError

    @abstractmethod
    def generate(self, num_candidates: int, min_length: int, max_length: int,
                 context_sequences: Optional[List[str]] = None) -> List[str]:
        """Generate `num_candidates` peptide sequences. If `context_sequences`
        is provided (from generation/retrieval_conditioner.py), the generator
        should condition on them (e.g. as masked-sampling seeds or as a
        few-shot prompt prefix) rather than on a hardcoded pathogen motif.
        """
        raise NotImplementedError

    @abstractmethod
    def embed(self, sequence: str):
        """Return a fixed-length embedding vector for `sequence`, used by the
        classifier and the FAISS novelty search.
        """
        raise NotImplementedError
