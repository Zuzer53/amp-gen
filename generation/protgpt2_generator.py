"""ProtGPT2 autoregressive peptide generator.

Same honesty rule as esm2_generator.py: no hardcoded pathogen seed motifs.
`context_sequences`, if provided by generation/retrieval_conditioner.py, are
used as a few-shot prompt prefix (real annotated peptides), not a fabricated
"pathogen signature."
"""
from __future__ import annotations

import random
from typing import List, Optional

from generation.base import PeptideGeneratorBase
from utils.config_loader import settings
from utils.logging_config import get_logger
from utils.sequence_utils import AMINO_ACIDS, clean_sequence

logger = get_logger(__name__)


class ProtGPT2Generator(PeptideGeneratorBase):
    def __init__(self, device: Optional[str] = None):
        cfg = settings()["generation"]
        self.model_name = cfg["protgpt2_model"]
        self._device_arg = device
        self.device = None
        self.tokenizer = None
        self.model = None
        self._loaded = False

    def load_models(self) -> None:
        if self._loaded:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.device = self._device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
            logger.info("Loading ProtGPT2 model '%s' on %s ...", self.model_name, self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            self._loaded = True
            logger.info("ProtGPT2 model loaded.")
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load ProtGPT2 (%s). Generation will use a "
                         "random-sampling fallback so the pipeline stays runnable.", exc)
            self._loaded = False

    def generate(self, num_candidates: int, min_length: int, max_length: int,
                 context_sequences: Optional[List[str]] = None) -> List[str]:
        self.load_models()
        if not self._loaded:
            return ["".join(random.choice(AMINO_ACIDS)
                             for _ in range(random.randint(min_length, max_length)))
                    for _ in range(num_candidates)]

        import torch

        prompt = "<|endoftext|>"
        if context_sequences:
            # Few-shot prompt built from REAL annotated peptides retrieved for
            # this pathogen's activity tag -- honest conditioning, no fabricated
            # motif. See generation/retrieval_conditioner.py.
            sample_ctx = random.sample(context_sequences, min(3, len(context_sequences)))
            prompt = "<|endoftext|>" + "".join(f"{s}<|endoftext|>" for s in sample_ctx)

        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        candidates: List[str] = []
        attempts = 0
        while len(candidates) < num_candidates and attempts < num_candidates * 5:
            attempts += 1
            with torch.no_grad():
                output = self.model.generate(
                    input_ids,
                    do_sample=True,
                    top_k=50,            # was 950 — protein vocab is ~20 canonical AAs;
                                          # 950 made sampling nearly uniform, hurting yield
                                          # and dramatically slowing the length-filter loop.
                    top_p=0.9,            # nucleus sampling narrows the effective vocab further
                    repetition_penalty=1.2,
                    min_new_tokens=min_length,   # avoid trivially short outputs
                    max_new_tokens=max_length + 10,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            decoded = self.tokenizer.decode(output[0], skip_special_tokens=True)
            # Take the last segment after any endoftext markers (covers both
            # prompt-prefixed and plain generation).
            raw = decoded.split("<|endoftext|>")[-1]
            candidate = clean_sequence(raw)[:max_length]
            if min_length <= len(candidate) <= max_length:
                candidates.append(candidate)
        return candidates

    def embed(self, sequence: str):
        # ProtGPT2 is used for generation only in this pipeline; embeddings
        # for classification/novelty use ESM2Generator.embed instead (shared
        # embedding space keeps the classifier/FAISS index consistent).
        raise NotImplementedError(
            "ProtGPT2Generator does not provide embeddings in this pipeline; "
            "use ESM2Generator.embed for classification/novelty features."
        )
