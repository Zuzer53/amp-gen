"""Real non-AMP negative-class database.

THIS MODULE IS THE DIRECT FIX for the v1 bug where the classifier was trained
on "real AMP" vs "scrambled version of the same AMP" (same composition,
destroyed motif). Scrambled negatives are never used anywhere in this
codebase — see classifiers/dataset_builder.py.

============================== DATASET PLACEMENT ==============================
Bundled here is a small set of real, non-antimicrobial reference peptide
fragments (illustrative only). For a scientifically defensible classifier,
download and place under data/negative_peptides/:

    data/negative_peptides/swissprot_non_amp_fragments.csv
    data/negative_peptides/ampscanner_negative_benchmark.csv   (Veltri et al. 2018)
    data/negative_peptides/ampep_negative_benchmark.csv        (Bhadra et al. 2018)

Expected CSV columns: name, sequence, source, note

Recommended construction procedure for swissprot_non_amp_fragments.csv:
    1. Download reviewed (Swiss-Prot) entries from UniProt REST API.
    2. Exclude any entry with a GO term related to antimicrobial/antifungal/
       defense response, or keyword "Antimicrobial"/"Fungicide".
    3. Extract random tryptic-length (10-50 aa) windows from the remaining
       sequences.
    4. Deduplicate at 90% identity against both the positive AMP set and
       against each other.
================================================================================
"""
from __future__ import annotations

from typing import List

import pandas as pd

from utils.config_loader import settings, resolve_path
from utils.logging_config import get_logger
from utils.sequence_utils import clean_sequence

logger = get_logger(__name__)

_REQUIRED_COLUMNS = ["name", "sequence", "source", "note"]

# Illustrative real (non-scrambled) non-AMP peptide fragments: short windows
# from ordinary cytosolic / structural proteins with no antimicrobial
# annotation. These are real natural sequences, NOT shuffles of AMPs.
_BUNDLED_SAMPLE = [
    {"name": "Human serum albumin fragment", "sequence": "DAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQ",
     "source": "bundled_sample_swissprot_fragment", "note": "domain I helix, transport protein, no AMP annotation"},
    {"name": "Human hemoglobin beta fragment", "sequence": "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWT",
     "source": "bundled_sample_swissprot_fragment", "note": "oxygen transport, no AMP annotation"},
    {"name": "Human actin fragment", "sequence": "DDDIAALVVDNGSGMCKAGFAGDDAPRAVFPSIVGRPR",
     "source": "bundled_sample_swissprot_fragment", "note": "cytoskeletal protein, no AMP annotation"},
    {"name": "Human GAPDH fragment", "sequence": "VKVGVNGFGRIGRLVTRAAFNSGKVDIVAINDPFIDLNYMVYMFQ",
     "source": "bundled_sample_swissprot_fragment", "note": "glycolytic enzyme, no AMP annotation"},
    {"name": "Human ubiquitin", "sequence": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
     "source": "bundled_sample_swissprot_fragment", "note": "protein degradation tag, no AMP annotation"},
    {"name": "Human cytochrome c fragment", "sequence": "GDVEKGKKIFVQKCAQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSY",
     "source": "bundled_sample_swissprot_fragment", "note": "electron transport, no AMP annotation"},
    {"name": "Human myoglobin fragment", "sequence": "GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHL",
     "source": "bundled_sample_swissprot_fragment", "note": "oxygen storage, no AMP annotation"},
    {"name": "Yeast enolase fragment", "sequence": "AVPSGASTGIYEALELRDGDKSKWMGKGVLHAVKNVNDVIAPAFVKANI",
     "source": "bundled_sample_swissprot_fragment", "note": "glycolytic enzyme, no AMP annotation"},
    {"name": "Human lysozyme signal fragment", "sequence": "MRSLLILVLCFLPLAALGKVFERCELARTLKRLGMDGYRGISLANWMCL",
     "source": "bundled_sample_swissprot_fragment", "note": "note: lysozyme itself has some antibacterial activity via enzymatic action, not membrane disruption - included only as a compositionally cationic hard-negative example, flag for review before production use"},
    {"name": "Random cationic linker (synthetic, non-natural, non-AMP)", "sequence": "GSGKSGSGKSGSGKSGSG",
     "source": "bundled_sample_synthetic_hard_negative", "note": "cationic but not amphipathic; hard negative for composition-only classifiers"},
]


class NegativePeptideDatabase:
    """Loads and merges all real (non-scrambled) non-AMP negative sequences."""

    def __init__(self):
        self.df: pd.DataFrame = self._load_all()

    def _bundled_sample_df(self) -> pd.DataFrame:
        return pd.DataFrame(_BUNDLED_SAMPLE)

    def _load_all(self) -> pd.DataFrame:
        neg_dir = resolve_path(settings()["paths"]["negative_peptides_dir"])
        neg_dir.mkdir(parents=True, exist_ok=True)
        frames = [self._bundled_sample_df()]

        csv_files = list(neg_dir.glob("*.csv"))
        if not csv_files:
            logger.warning(
                "No external negative-peptide CSVs found in %s. Using only %d "
                "bundled sample negatives. Classifier training will be weak "
                "until real curated negative sets are placed there (see "
                "database/negative_db.py docstring).",
                neg_dir, len(_BUNDLED_SAMPLE),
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
                logger.info("Loaded %d negative peptides from %s", len(df), path.name)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to load %s: %s", path.name, exc)

        merged = pd.concat(frames, ignore_index=True)
        merged = merged.drop_duplicates(subset="sequence").reset_index(drop=True)
        logger.info("Negative database ready: %d unique real non-AMP peptides.", len(merged))
        return merged

    def all_sequences(self) -> List[str]:
        return self.df["sequence"].tolist()
