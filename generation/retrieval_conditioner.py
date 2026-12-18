"""Retrieval-based pathogen conditioner.

THIS IS THE DIRECT REPLACEMENT for v1's `pathogen -> hardcoded seed motif`
dict. Instead of inventing a short motif and claiming pathogen specificity,
this module retrieves REAL, annotated peptides from the reference database
(database/reference_db.py) whose organism_tags match the selected pathogen,
and hands those to the generator as `context_sequences`.

If too few annotated peptides exist for the chosen pathogen (below
generation.min_annotated_peptides_for_conditioning in settings.yaml), the
conditioner returns an empty context and a flag indicating fallback to
unconditioned generation -- the UI must display this flag to the user rather
than silently proceeding as if conditioning happened.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from database.reference_db import ReferencePeptideDatabase
from utils.config_loader import settings, pathogen_registry
from utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ConditioningResult:
    pathogen_key: str
    display_name: str
    context_sequences: List[str]
    conditioning_mode: str   # "retrieval_conditioned" | "unconditioned_fallback"
    num_matches: int


class RetrievalConditioner:
    def __init__(self, reference_db: ReferencePeptideDatabase):
        self.reference_db = reference_db

    def get_context(self, pathogen_key: str) -> ConditioningResult:
        registry = pathogen_registry()["pathogens"]
        min_required = settings()["generation"]["min_annotated_peptides_for_conditioning"]

        if pathogen_key not in registry:
            logger.warning("Unknown pathogen key '%s'; falling back to unconditioned generation.", pathogen_key)
            return ConditioningResult(pathogen_key, pathogen_key, [], "unconditioned_fallback", 0)

        entry = registry[pathogen_key]
        matches = self.reference_db.filter_by_organism_tags(entry["organism_tags"])
        sequences = matches["sequence"].tolist()

        if len(sequences) < min_required:
            logger.info(
                "Only %d annotated peptides found for '%s' (need >=%d) -- "
                "falling back to unconditioned generation. This is expected "
                "behaviour, not a bug: it prevents a false pathogen-specificity claim.",
                len(sequences), entry["display_name"], min_required,
            )
            return ConditioningResult(pathogen_key, entry["display_name"], [], "unconditioned_fallback", len(sequences))

        return ConditioningResult(pathogen_key, entry["display_name"], sequences, "retrieval_conditioned", len(sequences))
