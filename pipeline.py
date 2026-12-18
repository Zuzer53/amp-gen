"""AMP-GEN v2 pipeline orchestrator.

Wires every module together via their abstract interfaces so any stage can be
swapped independently (see config/settings.yaml -> classifier.model_type for
one concrete example of this modularity in action).

Flow (matches the architecture review):
  generation -> feature extraction -> safety (gate) -> novelty ->
  activity classifier -> configurable ranking -> structure prediction (top N)
  -> validation readiness report
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from classifiers.base import ActivityClassifierBase
from classifiers.random_forest_classifier import RandomForestActivityClassifier
from classifiers.finetuned_esm2_classifier import FinetunedESM2Classifier
from database.reference_db import ReferencePeptideDatabase
from feature_extraction.descriptors import compute_descriptors
from generation.esm2_generator import ESM2Generator
from generation.protgpt2_generator import ProtGPT2Generator
from generation.retrieval_conditioner import RetrievalConditioner
from novelty.novelty_engine import NoveltyEngine
from ranking.scoring_engine import ScoringEngine
from safety.safety_engine import SafetyEngine
from structure.esmfold_predictor import ESMFoldPredictor
from utils.config_loader import settings
from utils.logging_config import get_logger
from validation.report_generator import build_report, ValidationReadinessReport

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    reports: List[ValidationReadinessReport]
    conditioning_mode: str
    num_generated: int
    num_passed_safety_and_gates: int
    num_generated_by_source: Optional[dict] = None


class AmpGenPipeline:
    def __init__(self):
        self.reference_db = ReferencePeptideDatabase()
        self.esm2_generator = ESM2Generator()
        self.protgpt2_generator = ProtGPT2Generator()
        self.conditioner = RetrievalConditioner(self.reference_db)
        self.safety_engine = SafetyEngine()
        self.novelty_engine = NoveltyEngine(self.reference_db, self.esm2_generator)
        self.scoring_engine = ScoringEngine()
        self.structure_predictor = ESMFoldPredictor()
        self.classifier: Optional[ActivityClassifierBase] = None

    def load_or_train_classifier(self) -> ActivityClassifierBase:
        model_type = settings()["classifier"]["model_type"]
        cls = FinetunedESM2Classifier if model_type == "finetuned_esm2" else RandomForestActivityClassifier
        clf = cls(embedder=self.esm2_generator)

        need_training = False
        try:
            clf.load()
            logger.info("Loaded pre-trained %s classifier.", model_type)
            # Sanity-check the loaded model against the CURRENT embedder before
            # trusting it -- catches the case where the .joblib was trained in a
            # different environment (e.g. no torch -> 20-dim fallback embedding)
            # than the one running now (e.g. torch available -> real ESM-2
            # embeddings), which otherwise crashes mid-batch instead of at load time.
            self.esm2_generator.load_models()
            probe_dim = len(self.esm2_generator.embed("ACDEFGHIK"))
            saved_dim = clf.last_eval_metrics.get("embedding_dim")
            if saved_dim is not None and saved_dim != probe_dim:
                logger.warning(
                    "Loaded %s classifier was trained on %d-dim embeddings but the "
                    "current embedder produces %d-dim embeddings (environment changed "
                    "-- e.g. torch/transformers now available). Retraining automatically "
                    "so results stay consistent.", model_type, saved_dim, probe_dim,
                )
                need_training = True
            elif saved_dim is None:
                # Older saved model, predates the embedding_dim metric -- do a
                # direct probe call instead so we still catch the mismatch.
                try:
                    clf.predict_proba("ACDEFGHIK")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Loaded %s classifier failed a sanity-check prediction (%s). "
                        "Retraining automatically.", model_type, exc,
                    )
                    need_training = True
        except FileNotFoundError:
            logger.info("No pre-trained %s classifier found; training a new one now.", model_type)
            need_training = True

        if need_training:
            clf.train()
            clf.save()

        self.classifier = clf
        return clf

    def run(self, pathogen_key: str, engine: str = "both",
            num_candidates: int = 10, min_length: int = 12, max_length: int = 40,
            run_structure_on_top_n: int = 3) -> PipelineResult:
        """`engine` is one of "esm2", "protgpt2", or "both" (default).

        Both generative engines feed into the SAME downstream pipeline
        (feature extraction -> safety -> novelty -> classification -> ranking
        -> structure prediction -> reporting): no stage below generation is
        allowed to special-case a model. Each candidate carries a
        `source_model` tag (preserved end-to-end into the report/export) so
        results can be filtered or compared by generator, but no scoring
        component depends on which generator produced the sequence.
        """
        if self.classifier is None:
            self.load_or_train_classifier()

        conditioning = self.conditioner.get_context(pathogen_key)

        if engine == "both":
            engines_to_run = [("esm2", self.esm2_generator), ("protgpt2", self.protgpt2_generator)]
        elif engine == "esm2":
            engines_to_run = [("esm2", self.esm2_generator)]
        elif engine == "protgpt2":
            engines_to_run = [("protgpt2", self.protgpt2_generator)]
        else:
            raise ValueError(f"Unknown engine '{engine}'; expected 'esm2', 'protgpt2', or 'both'.")

        # tagged_candidates preserves provenance through the whole pipeline;
        # every downstream stage below only ever sees (seq, source_model)
        # pairs and treats them identically regardless of source_model.
        tagged_candidates: List[tuple] = []
        num_generated_by_source: dict = {}
        for source_model, generator in engines_to_run:
            generator.load_models()
            try:
                seqs = generator.generate(
                    num_candidates=num_candidates, min_length=min_length, max_length=max_length,
                    context_sequences=conditioning.context_sequences or None,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Generation itself failed (engine=%s). If this is an IndexError from "
                    "PyTorch (e.g. 'index out of range in self'), it usually means a "
                    "tokenizer/model vocab mismatch during masked resampling or "
                    "autoregressive generation -- try the other engine, or reduce "
                    "min_length/max_length, and check that the transformers version "
                    "matches what the model checkpoint expects.", source_model,
                )
                # One engine failing should not sink a "both" run -- record
                # zero candidates for this source and continue with the rest.
                num_generated_by_source[source_model] = 0
                continue
            num_generated_by_source[source_model] = len(seqs)
            tagged_candidates.extend((seq, source_model) for seq in seqs)

        logger.info("Generated %d raw candidates across engines %s (%s).",
                    len(tagged_candidates), [e for e, _ in engines_to_run], conditioning.conditioning_mode)

        scored_inputs = []
        aux_data = {}
        source_by_seq = {}
        skipped = 0
        for seq, source_model in tagged_candidates:
            try:
                descriptors = compute_descriptors(seq)
                if descriptors is None:
                    skipped += 1
                    continue
                safety_report = self.safety_engine.evaluate(seq)
                novelty_report = self.novelty_engine.evaluate(seq)
                antifungal_prob = self.classifier.predict_proba(seq)

                stability_score = 1.0 if descriptors.instability_index < 40 else \
                    max(0.0, (80 - descriptors.instability_index) / 40.0)

                component_values = {
                    "_sequence": seq,
                    "antifungal_probability": antifungal_prob,
                    "novelty_score": novelty_report.overall_novelty_score,
                    "stability_score": max(0.0, min(1.0, stability_score)),
                    "hydrophobic_moment_fit": min(1.0, descriptors.hydrophobic_moment),
                    # Structure prediction (ESMFold) is expensive and only run
                    # on the top-N post-ranking (see below), so it cannot feed
                    # this first-pass composite score -- neutral 0.5 by design,
                    # not an oversight. The FINAL structure confidence for
                    # top-N candidates is reported separately via
                    # structure_result.mean_plddt in the Validation Report.
                    "structure_confidence": 0.5,
                    "hemolysis_safety": safety_report.results["hemolysis"].score,
                    "toxicity_safety": safety_report.results["toxicity"].score,
                    "aggregation_penalty": 1.0 - safety_report.results["aggregation"].score,
                }
                scored_inputs.append(component_values)
                aux_data[seq] = (descriptors, safety_report, novelty_report)
                source_by_seq[seq] = source_model
            except Exception as exc:  # noqa: BLE001
                # A single candidate failing (e.g. a downstream model quirk on
                # an unusual sequence) should not take down the whole batch --
                # log it with full context and continue with the rest.
                skipped += 1
                logger.exception("Skipping candidate '%s' (source=%s) after processing error: %s",
                                  seq, source_model, exc)

        if skipped:
            logger.warning("Skipped %d/%d candidates due to processing errors (see traceback above per candidate).",
                            skipped, len(tagged_candidates))

        ranked = self.scoring_engine.rank(scored_inputs, include_gated_failures=True)
        num_passed = sum(1 for r in ranked if r.passed_gates)

        # Structure prediction is applied to the top-N candidates OVERALL
        # (ranked across both generators together, not top-N-per-model) so
        # neither generator gets preferential treatment in this expensive
        # downstream stage.
        reports: List[ValidationReadinessReport] = []
        for i, breakdown in enumerate(ranked):
            seq = breakdown.sequence
            descriptors, safety_report, novelty_report = aux_data[seq]

            structure_result = None
            if i < run_structure_on_top_n:
                # Run structure prediction on the top-N overall, regardless of
                # passed_gates.  The original guard (only predicting for gate-passing
                # candidates) caused a silent failure when engine="both" and no
                # candidate cleared all gates: zero structures were predicted,
                # leaving the Structure Viewer tab completely empty with no error.
                # Structure confidence is now always reported; gate failures are
                # already clearly visible in the score breakdown.
                structure_result = self.structure_predictor.predict(seq)

            report = build_report(
                sequence=seq,
                conditioning_mode=conditioning.conditioning_mode,
                safety_report=safety_report,
                novelty_report=novelty_report,
                score_breakdown=breakdown,
                structure_result=structure_result,
                source_model=source_by_seq.get(seq),
            )
            reports.append(report)

        return PipelineResult(
            reports=reports,
            conditioning_mode=conditioning.conditioning_mode,
            num_generated=len(tagged_candidates),
            num_passed_safety_and_gates=num_passed,
            num_generated_by_source=num_generated_by_source,
        )
