import gradio as gr
import pandas as pd

WORKFLOW_STEPS = ["Input", "Generate", "Evaluate", "Rank", "Structure", "Export"]

FEATURES = [
    ("dna", "Dual generative engines", "ESM-2 masked resampling and ProtGPT2 autoregressive "
     "generation, run independently or combined, seeded from curated reference peptides."),
    ("shield", "Built-in safety gating", "Every candidate is screened for hemolytic potential and "
     "general toxicity before it reaches your ranked list."),
    ("search", "Novelty screening", "Sequence-identity alignment and embedding-space nearest-neighbor "
     "search agree before a candidate is called novel."),
    ("bar-chart", "Transparent ranking", "Composite scores are built from configurable, auditable "
     "component weights — never a black box."),
    ("cube", "Structure prediction", "ESMFold structure prediction with per-residue pLDDT confidence, "
     "viewable in an interactive 3D viewer."),
    ("file", "Validation-ready reporting", "Each candidate carries a clear readiness stage so results "
     "are always presented at the right level of confidence."),
]

QUICK_START = [
    "Open <b>Design Studio</b> and choose a target pathogen and generative engine.",
    "Run the pipeline to generate, screen, and rank candidate peptides.",
    "Explore results in <b>Candidate Explorer</b> and <b>Ranking Dashboard</b>.",
    "Review structure predictions and export a validation-ready PDF report.",
]

ICONS = {
    "dna": "🧬", "shield": "🛡️", "search": "🔎",
    "bar-chart": "📊", "cube": "🧩", "file": "📄",
}


def _workflow_html():
    nodes = "".join(
        f'<div class="workflow-node">{step}</div>' +
        ('<div class="workflow-arrow">→</div>' if i < len(WORKFLOW_STEPS) - 1 else "")
        for i, step in enumerate(WORKFLOW_STEPS)
    )
    return f'<div class="workflow-strip">{nodes}</div>'


def _feature_cards_html():
    cards = "".join(
        f'<div class="feature-card">'
        f'<div class="feature-icon">{ICONS[key]}</div>'
        f'<p class="feature-title">{title}</p>'
        f'<p class="feature-desc">{desc}</p>'
        f'</div>'
        for key, title, desc in FEATURES
    )
    return f'<div class="grid-3">{cards}</div>'


def _quick_start_html():
    steps = "".join(
        f'<div class="qs-step"><div class="qs-num">{i + 1}</div><div class="qs-text">{text}</div></div>'
        for i, text in enumerate(QUICK_START)
    )
    return steps


def _recent_summary(state):
    if not state:
        return (
            '<div class="card">'
            '<span class="section-label">Recent Generation</span>'
            '<p class="card-subtitle" style="margin-top:8px;">No candidates generated yet in this session. '
            'Run the Design Studio to see a summary here.</p>'
            '</div>'
        )
    df = pd.DataFrame(state)
    n_total = len(df)
    n_passed = int(df["passed_gates"].sum()) if "passed_gates" in df.columns else n_total
    top_score = f'{df["composite_score"].max():.1f}' if "composite_score" in df.columns and n_total else "—"
    n_novel = int(df["novelty_is_novel"].sum()) if "novelty_is_novel" in df.columns else "—"
    return (
        '<div class="card">'
        '<span class="section-label">Recent Generation</span>'
        '<div class="grid-3" style="margin-top:8px;">'
        f'<div><div class="cand-score">{n_total}</div><div class="cand-label">Candidates generated</div></div>'
        f'<div><div class="cand-score">{n_passed}</div><div class="cand-label">Passed all gates</div></div>'
        f'<div><div class="cand-score">{top_score}</div><div class="cand-label">Top composite score</div></div>'
        '</div>'
        f'<p class="card-subtitle" style="margin-top:14px;">{n_novel} candidate(s) flagged as novel relative to '
        'known reference peptides. Open Candidate Explorer to filter and review.</p>'
        '</div>'
    )


def build_overview_tab(shared_state: gr.State):
    with gr.Tab("Overview"):
        with gr.Column():
            gr.HTML(
                '<div class="card">'
                '<span class="section-label">Platform</span>'
                '<p class="card-title" style="font-size:19px;">Computational peptide prioritization, '
                'end to end</p>'
                '<p class="card-subtitle">AMP-GEN generates candidate peptide sequences with protein '
                'language models, then screens, scores, and ranks them so your wet-lab team spends time '
                'only on the most promising candidates.</p>'
                f'{_workflow_html()}'
                '</div>'
            )

            recent_html = gr.HTML(_recent_summary(shared_state.value))
            shared_state.change(fn=_recent_summary, inputs=[shared_state], outputs=[recent_html])

            gr.HTML(
                '<div style="margin-top:4px; margin-bottom:8px;">'
                '<span class="section-label">Capabilities</span>'
                '</div>'
            )
            gr.HTML(_feature_cards_html())

            with gr.Row():
                gr.HTML(
                    '<div class="card">'
                    '<span class="section-label">Quick Start</span>'
                    f'<div style="margin-top:10px;">{_quick_start_html()}</div>'
                    '</div>'
                )

            gr.HTML(
                '<div id="footer-note">Every candidate is labeled with a validation-readiness stage '
                '(see the About tab for methodology, scope, and current scientific limitations) so results '
                'are never presented as more advanced than they are.</div>'
            )
