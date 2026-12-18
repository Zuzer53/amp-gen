import gradio as gr
import pandas as pd

from ui.components import empty_state_html, risk_badge, bool_badge, score_bar

DISPLAY_COLUMNS = ["sequence", "composite_score", "overall_safety_risk", "novelty_is_novel", "current_stage"]
COLUMN_LABELS = {
    "sequence": "Sequence",
    "composite_score": "Score",
    "overall_safety_risk": "Safety",
    "novelty_is_novel": "Novel",
    "current_stage": "Stage",
}


def _filter(state, min_score, only_novel, only_safe, search):
    if not state:
        return empty_state_html("No candidates yet. Generate a batch in Design Studio, then filter it here."), pd.DataFrame()

    df = pd.DataFrame(state)
    if "composite_score" in df.columns:
        df = df[df["composite_score"] >= min_score]
    if only_novel and "novelty_is_novel" in df.columns:
        df = df[df["novelty_is_novel"] == True]  # noqa: E712
    if only_safe and "overall_safety_risk" in df.columns:
        df = df[df["overall_safety_risk"] != "high"]
    if search and "sequence" in df.columns:
        df = df[df["sequence"].str.contains(search.strip().upper(), na=False)]

    if df.empty:
        return empty_state_html("No candidates match the current filters. Try loosening them."), pd.DataFrame()

    if "composite_score" in df.columns:
        df = df.sort_values("composite_score", ascending=False)

    count_html = (
        f'<div class="card" style="padding:12px 18px;">'
        f'<span class="section-label">{len(df)} matching candidate(s)</span></div>'
    )

    view = df[[c for c in DISPLAY_COLUMNS if c in df.columns]].copy()
    if "overall_safety_risk" in view.columns:
        view["overall_safety_risk"] = view["overall_safety_risk"].apply(risk_badge)
    if "novelty_is_novel" in view.columns:
        view["novelty_is_novel"] = view["novelty_is_novel"].apply(lambda v: bool_badge(v, "Novel", "Not novel"))
    if "composite_score" in view.columns:
        view["composite_score"] = view["composite_score"].apply(score_bar)
    view.columns = [COLUMN_LABELS.get(c, c) for c in view.columns]
    return count_html, view


def build_candidate_explorer_tab(shared_state: gr.State):
    with gr.Tab("Candidate Explorer"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Filter</span>'
            '<p class="card-subtitle">Search and filter the candidates generated in Design Studio.</p>'
            '</div>'
        )
        with gr.Row():
            search_box = gr.Textbox(label="Search sequence", placeholder="e.g. GIGK")
            min_score = gr.Slider(0, 100, value=0, step=1, label="Minimum composite score")
        with gr.Row():
            only_novel = gr.Checkbox(label="Only show novel candidates", value=False)
            only_safe = gr.Checkbox(label="Exclude high safety risk", value=True)
        filter_btn = gr.Button("Apply filters", variant="primary")

        count_html = gr.HTML()
        table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown")

        filter_btn.click(fn=_filter, inputs=[shared_state, min_score, only_novel, only_safe, search_box],
                          outputs=[count_html, table])
