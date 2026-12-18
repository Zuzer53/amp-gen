import gradio as gr
import pandas as pd

from ui.components import empty_state_html, bool_badge

LABELS = {
    "sequence": "Sequence",
    "novelty_identity_percent": "Identity %",
    "novelty_closest_match": "Closest match",
    "novelty_overall_score": "Novelty score",
    "novelty_is_novel": "Novel",
}


def _batch_view(state):
    if not state:
        return empty_state_html("No batch yet — generate candidates in Design Studio first."), pd.DataFrame()
    df = pd.DataFrame(state)
    cols = [c for c in df.columns if c.startswith("novelty_") or c == "sequence"]
    view = df[cols].copy() if cols else df.copy()
    if "novelty_is_novel" in view.columns:
        view["novelty_is_novel"] = view["novelty_is_novel"].apply(lambda v: bool_badge(v, "Novel", "Not novel"))
    if "novelty_overall_score" in view.columns:
        view = view.sort_values("novelty_overall_score", ascending=False)
    view.columns = [LABELS.get(c, c) for c in view.columns]
    return "", view


def build_novelty_report_tab(shared_state: gr.State):
    with gr.Tab("Novelty Report"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Novelty Screening</span>'
            '<p class="card-subtitle">Novelty is evaluated two ways and combined conservatively — a candidate '
            'is only called novel when both signals agree:</p>'
            '<div class="grid-2" style="margin-top:6px;">'
            '<div class="feature-card"><p class="feature-title">Identity-based</p>'
            '<p class="feature-desc">Pairwise alignment against known reference peptides.</p></div>'
            '<div class="feature-card"><p class="feature-title">Embedding-based</p>'
            '<p class="feature-desc">Nearest-neighbor search over ESM-2 embeddings, catching semantically '
            'similar peptides below the identity threshold.</p></div>'
            '</div>'
            '</div>'
        )
        refresh_btn = gr.Button("Refresh", variant="primary")
        empty_html = gr.HTML()
        table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown")
        refresh_btn.click(fn=_batch_view, inputs=[shared_state], outputs=[empty_html, table])
