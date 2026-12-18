"""ESMFold structure prediction via the public ESMFold Atlas API.

Improvements over v1:
  - Disk caching keyed by sequence (avoids re-hitting the API for repeats).
  - Graceful failure handling (timeouts, non-200s) with a clear status field
    instead of returning None and letting the UI crash.
  - Confidence metric extraction (mean pLDDT from the B-factor column of the
    returned PDB, which is how ESMFold reports per-residue confidence).
  - Downloadable PDB file writer.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import requests

from utils.config_loader import settings, resolve_path
from utils.logging_config import get_logger
from utils.sequence_utils import clean_sequence

logger = get_logger(__name__)


@dataclass
class StructurePredictionResult:
    sequence: str
    success: bool
    pdb_text: Optional[str]
    mean_plddt: Optional[float]
    per_residue_plddt: Optional[List[float]]
    error_message: Optional[str]
    from_cache: bool


class ESMFoldPredictor:
    def __init__(self):
        cfg = settings()["structure"]
        self.api_url = cfg["esmfold_api_url"]
        self.timeout = cfg["request_timeout_seconds"]
        self.cache_enabled = cfg["cache_predictions"]
        self.cache_dir = resolve_path(settings()["paths"]["cache_dir"]) / "structures"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, sequence: str) -> Path:
        key = hashlib.sha256(sequence.encode()).hexdigest()[:24]
        return self.cache_dir / f"{key}.pdb"

    def _extract_plddt(self, pdb_text: str) -> List[float]:
        """ESMFold reports per-residue pLDDT in the B-factor column of CA atoms."""
        values = []
        for line in pdb_text.splitlines():
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    values.append(float(line[60:66].strip()))
                except ValueError:
                    continue
        return values

    def predict(self, sequence: str) -> StructurePredictionResult:
        clean_seq = clean_sequence(sequence)
        if not clean_seq:
            return StructurePredictionResult(sequence, False, None, None, None,
                                              "No valid sequence provided.", False)

        cache_path = self._cache_path(clean_seq)
        if self.cache_enabled and cache_path.exists():
            pdb_text = cache_path.read_text()
            plddt = self._extract_plddt(pdb_text)
            mean_plddt = sum(plddt) / len(plddt) if plddt else None
            logger.info("Structure cache hit for sequence (len=%d).", len(clean_seq))
            return StructurePredictionResult(clean_seq, True, pdb_text, mean_plddt, plddt, None, True)

        # The ESM Atlas API requires Content-Type: text/plain and the sequence
        # posted as a plain-text body (no JSON wrapper, no form encoding).
        # Omitting this header causes the API to return 400/422 with an empty
        # or malformed body, which is the most common cause of structure
        # prediction failures in this pipeline.
        headers = {"Content-Type": "text/plain"}
        last_exc: Optional[str] = None
        response = None
        for attempt in range(1, 4):  # up to 3 retries for transient network errors
            try:
                response = requests.post(
                    self.api_url, data=clean_seq.encode(), headers=headers,
                    timeout=self.timeout,
                )
                if response.status_code == 200 and response.text.strip():
                    break  # success
                last_exc = (
                    f"ESMFold API returned HTTP {response.status_code} on attempt {attempt}"
                    + (f": {response.text[:200]}" if response.text else "")
                )
                logger.warning("%s", last_exc)
            except requests.RequestException as exc:
                last_exc = str(exc)
                logger.warning("ESMFold API request attempt %d failed: %s", attempt, exc)

        if response is None or response.status_code != 200 or not (response.text or "").strip():
            msg = last_exc or "ESMFold API: unknown failure after 3 attempts"
            logger.error("Structure prediction failed for sequence (len=%d): %s", len(clean_seq), msg)
            return StructurePredictionResult(clean_seq, False, None, None, None, msg, False)

        pdb_text = response.text
        if self.cache_enabled:
            cache_path.write_text(pdb_text)

        plddt = self._extract_plddt(pdb_text)
        mean_plddt = sum(plddt) / len(plddt) if plddt else None
        return StructurePredictionResult(clean_seq, True, pdb_text, mean_plddt, plddt, None, False)

    def save_pdb(self, result: StructurePredictionResult, out_path: str) -> Optional[str]:
        if not result.success or not result.pdb_text:
            logger.error("Cannot save PDB -- prediction was not successful.")
            return None
        Path(out_path).write_text(result.pdb_text)
        return out_path
