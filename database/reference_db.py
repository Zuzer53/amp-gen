"""Reference AMP database loader.

This replaces the old hardcoded 4-peptide panel. It loads ALL fasta/csv files
found under data/reference_peptides/ and merges them into one in-memory
dataframe used by the novelty engine, the classifier's positive class, and
the retrieval-conditioner.

============================== DATASET PLACEMENT ==============================
This repository does NOT ship the full APD3 / dbAMP / DRAMP databases (they
are large, license-gated downloads, and this environment has no network
access to those hosts). A small, hand-curated bundled panel is provided so
the platform is runnable out of the box, but for a scientifically credible
novelty search and classifier you MUST download the full databases yourself
and drop them in:

    data/reference_peptides/apd3.csv
    data/reference_peptides/dbamp.csv
    data/reference_peptides/dramp.csv

Expected CSV columns (case-insensitive, extra columns are ignored):
    name, sequence, organism_tags, activity_tag, source

Where:
    organism_tags  -> comma-separated tags, e.g. "fusarium,fungal"
    activity_tag   -> e.g. "antifungal", "antibacterial"
    source         -> "APD3" | "dbAMP" | "DRAMP" | "bundled_sample"

Sources:
    APD3  : https://aps.unmc.edu/
    dbAMP : https://awi.cuhk.edu.cn/dbAMP/
    DRAMP : http://dramp.cpu-bioinfor.org/
================================================================================
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional

import pandas as pd

from utils.config_loader import settings, resolve_path
from utils.logging_config import get_logger
from utils.sequence_utils import clean_sequence, sequence_identity

logger = get_logger(__name__)

_REQUIRED_COLUMNS = ["name", "sequence", "organism_tags", "activity_tag", "source"]

_BUNDLED_SAMPLE = [
    # A small, well-characterized, clearly-licensed-for-illustration panel.
    # This is NOT a substitute for the full APD3/dbAMP/DRAMP databases —
    # see module docstring above.
    {"name": "Magainin 2", "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
     "organism_tags": "fungal,bacterial", "activity_tag": "antifungal", "source": "bundled_sample"},
    {"name": "Cecropin A", "sequence": "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
     "organism_tags": "bacterial", "activity_tag": "antibacterial", "source": "bundled_sample"},
    {"name": "Melittin", "sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ",
     "organism_tags": "fungal,bacterial", "activity_tag": "antifungal", "source": "bundled_sample"},
    {"name": "LL-37", "sequence": "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
     "organism_tags": "bacterial,fungal", "activity_tag": "antifungal", "source": "bundled_sample"},
    {"name": "Histatin 5", "sequence": "DSHAKRHHGYKRKFHEKHHSHRGY",
     "organism_tags": "candida,fungal", "activity_tag": "antifungal", "source": "bundled_sample"},
    {"name": "Aurein 1.2", "sequence": "GLFDIIKKIAESF",
     "organism_tags": "fungal,bacterial", "activity_tag": "antifungal", "source": "bundled_sample"},
    {"name": "Dermaseptin B2", "sequence": "GLWSKIKEVGKEAAKAAAKAAGKAALGAVSEAV",
     "organism_tags": "fungal,bacterial", "activity_tag": "antifungal", "source": "bundled_sample"},
    {"name": "Thanatin", "sequence": "GSKKPVPIIYCNRRTGKCQRM",
     "organism_tags": "fungal,bacterial", "activity_tag": "antifungal", "source": "bundled_sample"},
    {"name": "Plectasin", "sequence": "GFGCNGPWDEDDMQCHNHCKSIKGYKGGYCAKGGFVCKCY",
     "organism_tags": "bacterial", "activity_tag": "antibacterial", "source": "bundled_sample"},
    {"name": "Psd1", "sequence": "KTCENLADTYRGPCFATGSCDDHCKNKEHLLSGRCRDDVRCWCTRNC",
     "organism_tags": "fungal", "activity_tag": "antifungal", "source": "bundled_sample"},
]


class ReferencePeptideDatabase:
    """Loads and merges all positive/reference AMP sequence sources."""

    def __init__(self):
        self.df: pd.DataFrame = self._load_all()

    def _bundled_sample_df(self) -> pd.DataFrame:
        return pd.DataFrame(_BUNDLED_SAMPLE)

    def _load_all(self) -> pd.DataFrame:
        ref_dir = resolve_path(settings()["paths"]["reference_peptides_dir"])
        ref_dir.mkdir(parents=True, exist_ok=True)
        frames = [self._bundled_sample_df()]

        csv_files = list(ref_dir.glob("*.csv"))
        if not csv_files:
            logger.warning(
                "No external reference peptide CSVs found in %s. Using only the "
                "%d bundled sample peptides. Novelty search and classifier "
                "training will be scientifically weak until APD3/dbAMP/DRAMP "
                "exports are placed there (see database/reference_db.py docstring).",
                ref_dir, len(_BUNDLED_SAMPLE),
            )
        for path in csv_files:
            try:
                df = pd.read_csv(path)
                df.columns = [c.strip().lower() for c in df.columns]
                missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
                if missing:
                    logger.error("Skipping %s: missing columns %s", path.name, missing)
                    continue
                df["sequence"] = df["sequence"].astype(str).map(clean_sequence)
                df = df[df["sequence"].str.len() > 0]
                frames.append(df[_REQUIRED_COLUMNS])
                logger.info("Loaded %d peptides from %s", len(df), path.name)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to load %s: %s", path.name, exc)

        merged = pd.concat(frames, ignore_index=True)
        merged = merged.drop_duplicates(subset="sequence").reset_index(drop=True)
        logger.info("Reference database ready: %d unique peptides total.", len(merged))
        return merged

    def all_sequences(self) -> List[str]:
        return self.df["sequence"].tolist()

    def filter_by_organism_tags(self, tags: List[str]) -> pd.DataFrame:
        """Return rows whose organism_tags intersect with `tags` (used by the
        retrieval-conditioner to build a pathogen-relevant generation context).
        """
        tags = {t.lower() for t in tags}

        def _match(cell: str) -> bool:
            cell_tags = {t.strip().lower() for t in str(cell).split(",")}
            return bool(cell_tags & tags)

        return self.df[self.df["organism_tags"].map(_match)]

    def closest_match(self, sequence: str) -> Optional[dict]:
        """Fast fallback closest-identity search (pure Python). For anything
        beyond a few thousand reference sequences, prefer
        novelty/embedding_search.py (FAISS) or a real MMseqs2/BLASTP install
        — see novelty/README_TOOLS.md.
        """
        best = {"name": None, "identity": 0.0, "source": None}
        for _, row in self.df.iterrows():
            identity = sequence_identity(sequence, row["sequence"])
            if identity > best["identity"]:
                best = {"name": row["name"], "identity": identity, "source": row["source"]}
        return best
