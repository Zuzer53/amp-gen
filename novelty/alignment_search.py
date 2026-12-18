"""Alignment-based novelty search using Biopython's pairwise aligner.

This is the in-Python fallback for BLASTP/MMseqs2 when those binaries are not
installed in the deployment environment (this sandbox has no package-manager
access to bioinformatics binaries). It gives real local-alignment identity
and coverage, just without BLASTP/MMseqs2's speed at very large scale.

============================ SWAPPING IN REAL MMSEQS2/BLASTP ============================
If MMseqs2 or BLASTP are available on your deployment machine, replace this
module's `search()` body with a subprocess call:

    MMseqs2 (recommended - fast, scales to the full APD3+dbAMP+DRAMP merge):
        mmseqs easy-search query.fasta reference_db.fasta result.m8 tmp/
        # parse result.m8: columns = query,target,identity,alnlen,mismatch,
        #                   gapopen,qstart,qend,tstart,tend,evalue,bitscore

    BLASTP (slower, fine for a final top-N confirmation pass):
        makeblastdb -in reference_db.fasta -dbtype prot
        blastp -query query.fasta -db reference_db -outfmt 6 -out result.tsv

Both produce the same identity/coverage/closest-hit fields this module
returns, so `novelty/novelty_engine.py` does not need to change.
==========================================================================================
"""
from __future__ import annotations

from typing import Optional

from Bio import Align

from database.reference_db import ReferencePeptideDatabase
from novelty.base import NoveltyResult, NoveltySearchBase
from utils.config_loader import settings
from utils.logging_config import get_logger
from utils.sequence_utils import clean_sequence

logger = get_logger(__name__)


class AlignmentNoveltySearch(NoveltySearchBase):
    def __init__(self, reference_db: Optional[ReferencePeptideDatabase] = None):
        self.reference_db = reference_db or ReferencePeptideDatabase()
        self.aligner = Align.PairwiseAligner()
        self.aligner.mode = "local"
        self.aligner.open_gap_score = -10
        self.aligner.extend_gap_score = -0.5

    def search(self, sequence: str) -> NoveltyResult:
        seq = clean_sequence(sequence)
        threshold = settings()["novelty"]["identity_threshold_percent"]

        best = {"name": None, "sequence": None, "identity": 0.0, "coverage": 0.0, "source": None}
        for _, row in self.reference_db.df.iterrows():
            ref_seq = row["sequence"]
            if not seq or not ref_seq:
                continue
            alignments = self.aligner.align(seq, ref_seq)
            if not alignments:
                continue
            alignment = alignments[0]
            # alignment.aligned is a numpy array of shape (2, N_blocks, 2):
            #   aligned[0] = query blocks [[start, end], ...]
            #   aligned[1] = target blocks [[start, end], ...]
            # Using bool() or `not` on a multi-element numpy array raises ValueError,
            # so we guard with .size == 0 instead.
            if alignment.aligned.size == 0:
                continue
            query_blocks = alignment.aligned[0]   # shape (N_blocks, 2)
            aligned_len = int(query_blocks[-1][1]) - int(query_blocks[0][0])
            # alignment.score = number of matched residues for this local aligner
            # (gap penalties are negative, so score ≈ matches for short peptides).
            match_score = max(0.0, float(alignment.score))
            identity = 100.0 * match_score / max(1, min(len(seq), len(ref_seq)))
            coverage = 100.0 * aligned_len / max(1, len(seq))
            if identity > best["identity"]:
                best = {"name": row["name"], "sequence": ref_seq, "identity": identity,
                        "coverage": coverage, "source": row["source"]}

        novelty_score = max(0.0, 1.0 - best["identity"] / 100.0)
        is_novel = best["identity"] < threshold

        return NoveltyResult(
            query_sequence=seq,
            closest_match_name=best["name"],
            closest_match_sequence=best["sequence"],
            identity_percent=round(best["identity"], 2),
            coverage_percent=round(best["coverage"], 2),
            database_source=best["source"],
            method="biopython_pairwise",
            novelty_score=round(novelty_score, 3),
            is_novel=is_novel,
        )
