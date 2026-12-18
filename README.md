# AMP-GEN — Computational Peptide Prioritization Platform

Protein language models can propose candidate antimicrobial peptides far faster
than any lab can test them, so the real problem is deciding which candidates
deserve a bench slot. AMP-GEN generates peptides with ProtGPT2 and ESM-2, then
puts every candidate through safety screening, novelty assessment against
reference databases, an activity classifier, configurable multi-objective
ranking and ESMFold structure prediction — and reports each one with an explicit
validation-readiness stage rather than an activity claim.

Built for Biothon 2026. Python, Gradio UI, 20 tests that run fully offline.

**Contents:** [Quick start](#1-quick-start) · [Layout](#3-repository-layout) ·
[Offline behaviour](#4-runs-without-torchtransformersfaiss-important-for-gradingoffline-use) ·
[Datasets](#5-datasets-you-need-to-add-for-a-scientifically-credible-submission) ·
[Honesty guarantees](#8-honesty-guarantees-enforced-in-code-not-just-in-docs)

---


> AMP-GEN prioritizes computationally promising antifungal peptide candidates
> for downstream experimental validation. It does not discover drugs, does
> not prove antifungal activity, and does not generate pathogen-specific
> peptides. All outputs are hypotheses for wet-lab testing.

This README describes the code as actually implemented in this repository.

---

## 1. Quick start

```bash
pip install -r requirements.txt --break-system-packages   # if using system Python
python run_app.py
```

The Gradio app opens with tabs: **Overview, Design Studio, Candidate
Explorer, Ranking Dashboard, Safety Report, Novelty Report, Structure
Viewer, Validation Reports, Downloads/Export**.

To train (or retrain) the activity classifier directly:

```bash
python train_classifier.py --model random_forest      # or: --model finetuned_esm2
```

To run the automated test suite:

```bash
pytest tests/ -v
```

All 20 bundled tests pass without any network access or GPU (they exercise
the dependency-free fallback paths -- see "Runs without torch/transformers"
below).

---

## 2. What changed vs. the original notebook, in one paragraph

The original notebook trained its classifier on real AMPs vs. **scrambled
versions of the same AMPs** (same composition, shuffled order) -- this taught
the model to detect motif order, not antimicrobial activity. It also claimed
"pathogen-specific" generation from a 3-6 residue hardcoded seed motif, used
a novelty check against only 4 reference peptides, and combined scores with
a fixed, hardcoded 50/30/20 formula with no safety gate. Every one of these
issues is fixed in this codebase; the rationale for each fix is documented in
the module docstrings, and the guards that keep the bugs from reappearing are
listed in section 8 below.

---

## 3. Repository layout

```
ampgen/
├── run_app.py                  # launches the Gradio app
├── train_classifier.py         # CLI to train/retrain the activity classifier
├── pipeline.py                 # orchestrates all stages end-to-end
├── requirements.txt
├── config/
│   ├── settings.yaml           # paths, model names, thresholds -- no hardcoded values in code
│   ├── scoring_weights.yaml    # configurable multi-objective ranking weights + gates
│   ├── safety_thresholds.yaml  # safety-proxy thresholds
│   └── pathogen_registry.yaml  # pathogen -> organism tags used for retrieval-conditioning
├── database/
│   ├── reference_db.py         # positive AMP database loader (bundled sample + your CSVs)
│   └── negative_db.py          # REAL non-AMP negative database (fixes the scrambled-negative bug)
├── generation/
│   ├── base.py                 # PeptideGeneratorBase interface
│   ├── esm2_generator.py       # ESM-2 masked-resampling generator + embedder
│   ├── protgpt2_generator.py   # ProtGPT2 autoregressive generator
│   └── retrieval_conditioner.py# replaces v1's hardcoded seed motifs
├── feature_extraction/
│   ├── secondary_structure.py  # Chou-Fasman heuristic + ESMFold-pLDDT refinement
│   └── descriptors.py          # SS-conditional physicochemical descriptor engine
├── classifiers/
│   ├── base.py
│   ├── dataset_builder.py      # builds identity-clustered train/test split; forbids scrambled negatives
│   ├── random_forest_classifier.py
│   └── finetuned_esm2_classifier.py
├── novelty/
│   ├── base.py
│   ├── alignment_search.py     # Biopython pairwise alignment (BLASTP/MMseqs2 fallback -- see docstring)
│   ├── embedding_search.py     # FAISS nearest-neighbor on ESM-2 embeddings
│   └── novelty_engine.py       # combines both, conservative (AND) novelty decision
├── safety/
│   ├── base.py
│   ├── hemolysis.py            # gated; documented proxy, swappable for a real HemoPI model
│   ├── toxicity.py             # gated; documented proxy, swappable for a real ToxinPred model
│   ├── phytotoxicity_proxy.py  # always proxy -- no mature public model exists for this yet
│   ├── aggregation.py
│   ├── protease_stability.py
│   └── safety_engine.py        # aggregates all checks into one report + overall gate decision
├── ranking/
│   └── scoring_engine.py       # configurable, gated, multi-objective composite scoring
├── structure/
│   ├── esmfold_predictor.py    # ESMFold API + disk caching + pLDDT extraction
│   └── membrane_simulation.py  # docking advisory + MARTINI/GROMACS input EXPORT (never auto-executes)
├── validation/
│   └── report_generator.py     # per-candidate Validation Readiness Report + stage labeling
├── ui/
│   ├── theme.py
│   ├── app.py                  # Blocks composition only
│   └── tabs/                   # one file per tab
├── tests/                      # pytest suite, 20 tests, all offline-safe
└── data/
    ├── reference_peptides/     # DROP APD3/dbAMP/DRAMP CSV exports here (see database/reference_db.py)
    ├── negative_peptides/      # DROP curated non-AMP negative sets here (see database/negative_db.py)
    ├── trained_models/         # saved classifier + optional real safety models
    ├── cache/                  # ESMFold structure prediction cache
    └── exports/                # CSV/JSON/FASTA export output
```

Every module directory listed above exposes an abstract base class so any
stage (generator, classifier, safety check, novelty method, scoring
component) can be replaced by writing a new subclass and pointing the
relevant config file at it -- no changes needed to `pipeline.py` or the UI.

---

## 4. Runs without torch/transformers/faiss (important for grading/offline use)

This environment has no network access to huggingface.co, so ESM-2 and
ProtGPT2 model weights cannot be downloaded here. Every module that depends
on them fails **gracefully**, not silently or with a crash:

- `generation/esm2_generator.py` / `protgpt2_generator.py`: if model loading
  fails, generation falls back to random amino-acid sampling and embedding
  falls back to a deterministic composition histogram. The pipeline keeps
  running end-to-end.
- `classifiers/*`: train and predict against whichever embedding function is
  available (real ESM-2 embeddings if torch/transformers are installed and
  weights can download; fallback composition-histogram embeddings otherwise).
- `novelty/embedding_search.py`: uses FAISS if installed, otherwise a
  pure-numpy cosine-similarity fallback.
- `safety/*`: always run (they never depend on transformer models) -- proxy
  heuristics or real trained models if you drop them into
  `data/trained_models/` (see each module's docstring for exact filenames).

**On a machine with internet access to huggingface.co**, install
`torch` + `transformers`, and the same code paths will automatically use the
real ESM-2/ProtGPT2 models instead of the fallbacks -- no code changes
required.

---

## 5. Datasets you need to add for a scientifically credible submission

The bundled sample data (10 positive AMPs, 10 real non-AMP negatives) is
**illustrative only** and exists so the platform is runnable out of the box.
For real results:

| Drop this file | Into this directory | Format |
|---|---|---|
| APD3 export | `data/reference_peptides/apd3.csv` | `name, sequence, organism_tags, activity_tag, source` |
| dbAMP export | `data/reference_peptides/dbamp.csv` | same |
| DRAMP export | `data/reference_peptides/dramp.csv` | same |
| Swiss-Prot non-AMP fragments | `data/negative_peptides/swissprot_non_amp_fragments.csv` | `name, sequence, source, note` |
| AMPScanner/AmPEP negative benchmark | `data/negative_peptides/*.csv` | same |

Full construction instructions are in the module docstrings of
`database/reference_db.py` and `database/negative_db.py`.

---

## 6. Trained models

- `data/trained_models/random_forest_classifier.joblib` (+ `.metrics.json`)
  -- produced by `train_classifier.py --model random_forest`.
- `data/trained_models/finetuned_esm2_classifier.joblib` (+ `.metrics.json`)
  -- produced by `train_classifier.py --model finetuned_esm2` (MLP head on
  frozen ESM-2 embeddings).
- Optional, not included: `data/trained_models/hemolysis_model.joblib` and
  `toxicity_model.joblib` -- if you obtain real HemoPI/ToxinPred model
  artifacts, drop them here and `safety/hemolysis.py` / `safety/toxicity.py`
  will use them automatically instead of the documented proxy heuristics.

---

## 7. Dependencies added

See `requirements.txt`: gradio, pandas, numpy, scikit-learn, joblib,
biopython, modlamp, faiss-cpu, requests, pyyaml, plotly, torch, transformers,
pytest. Torch/transformers/faiss-cpu are optional at runtime (graceful
fallback, see §4) but required for full scientific fidelity.

---

## 8. Honesty guarantees enforced in code (not just in docs)

- `classifiers/dataset_builder.py::build_dataset` raises a `ValueError` if it
  ever detects a negative sequence that is a scrambled composition-match of a
  positive -- the v1 bug cannot silently reappear.
- `generation/retrieval_conditioner.py` returns
  `conditioning_mode="unconditioned_fallback"` whenever fewer than
  `generation.min_annotated_peptides_for_conditioning` (default 10)
  annotated peptides exist for the chosen pathogen, and the UI displays this
  explicitly rather than proceeding silently.
- `safety/phytotoxicity_proxy.py` always returns `is_proxy=True` -- it cannot
  be mistaken for a validated model.
- `validation/report_generator.py` labels every candidate with a stage from a
  fixed vocabulary (`Computational Candidate`, `Mechanistically Plausible
  Candidate`, etc.) and never emits the unqualified phrase "antifungal
  peptide".
