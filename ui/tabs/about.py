import gradio as gr


def build_about_tab():
    with gr.Tab("ℹ️ About"):

        gr.HTML("""
        <div class="card">
            <h2 style="margin-bottom:8px;">AMP-GEN</h2>
            <p class="card-subtitle">
                <b>AMP-GEN</b> is an AI-powered platform for discovering and prioritizing
                antimicrobial peptide (AMP) candidates for downstream experimental validation.
                The platform integrates state-of-the-art protein language models, structural
                prediction, safety screening, novelty assessment, and multi-objective ranking
                into a transparent and reproducible computational workflow.
            </p>
        </div>

        <div class="card">
            <span class="section-label">🧬 Generation Strategy</span>

            <p class="card-subtitle" style="margin-top:10px;">
                • Uses <b>pathogen-conditioned generation</b> whenever sufficient experimentally
                annotated reference peptides exist for the selected pathogen.
            </p>

            <p class="card-subtitle">
                • Automatically switches to <b>unconditioned generation</b> when reference
                data are insufficient. This is an expected design choice rather than a system failure.
            </p>
        </div>

        <div class="card">
            <span class="section-label">⚙️ Computational Pipeline</span>

            <ul class="card-subtitle" style="margin-top:10px;padding-left:20px;line-height:1.8;">
                <li><b>Sequence Generation</b> – ESM-2 masked resampling and ProtGPT2 autoregressive generation.</li>

                <li><b>Safety Screening</b> – Hemolysis prediction, toxicity prediction, and heuristic phytotoxicity estimation.</li>

                <li><b>Novelty Analysis</b> – Sequence identity alignment (Biopython) combined with semantic similarity search using FAISS over ESM-2 embeddings.</li>

                <li><b>Candidate Ranking</b> – Transparent weighted composite scoring defined in
                <code>config/scoring_weights.yaml</code>.</li>

                <li><b>Structure Prediction</b> – ESMFold with residue-wise pLDDT confidence estimation.</li>
            </ul>
        </div>

        <div class="card">
            <span class="section-label">📊 Validation Philosophy</span>

            <p class="card-subtitle" style="margin-top:10px;">
                Every generated peptide is assigned a
                <b>Validation Readiness Stage</b>, allowing users to clearly distinguish
                computational predictions from experimentally supported evidence.
            </p>

            <p class="card-subtitle">
                The platform emphasizes transparency by explicitly reporting the confidence,
                limitations, and validation status of every prediction.
            </p>
        </div>

        <div class="card">
            <span class="section-label">⚠️ Important Disclaimer</span>

            <p class="card-subtitle" style="margin-top:10px;">
                AMP-GEN provides computational predictions only.
                Generated candidates should be considered hypotheses for laboratory evaluation.
                The platform does <b>not</b> claim experimentally verified antimicrobial,
                antifungal, phytotoxic, or pathogen-specific activity.
                Biological conclusions require appropriate validation, including MIC assays,
                cytotoxicity testing, structural verification, and (where applicable)
                plant-based efficacy studies.
            </p>
        </div>

        <div id="footer-note">
            AMP-GEN is intended to accelerate antimicrobial peptide discovery by supporting
            researchers with transparent, reproducible, and interpretable computational analyses.
        </div>
        """)