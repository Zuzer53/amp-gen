import gradio as gr
import pandas as pd

from ui.components import empty_state_html, stage_badge, score_bar, risk_badge

# End-user-facing columns only. Internal/developer fields (conditioning_mode,
# recommended_next_step, raw disclaimers text, etc.) are intentionally left
# out of the default view and are only available in the Advanced Details
# panel below, for anyone who wants the full record.
DISPLAY_COLUMNS = ["sequence", "current_stage", "composite_score", "overall_safety_risk", "novelty_is_novel"]
LABELS = {
    "sequence": "Sequence",
    "current_stage": "Readiness stage",
    "composite_score": "Score",
    "overall_safety_risk": "Safety",
    "novelty_is_novel": "Novel",
}


def _reports_view(state):
    if not state:
        return empty_state_html("No validation reports yet — generate candidates in Design Studio first."), pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame(state)
    view = df[[c for c in DISPLAY_COLUMNS if c in df.columns]].copy()
    if "composite_score" in view.columns:
        view = view.sort_values("composite_score", ascending=False)
        view["composite_score"] = view["composite_score"].apply(score_bar)
    if "current_stage" in view.columns:
        view["current_stage"] = view["current_stage"].apply(stage_badge)
    if "overall_safety_risk" in view.columns:
        view["overall_safety_risk"] = view["overall_safety_risk"].apply(risk_badge)
    if "novelty_is_novel" in view.columns:
        view["novelty_is_novel"] = view["novelty_is_novel"].apply(lambda v: "✅ Novel" if v else "— Not novel")
    view.columns = [LABELS.get(c, c) for c in view.columns]
    return "", view, df


def build_reports_tab(shared_state: gr.State):
    with gr.Tab("Validation Reports"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Validation Readiness</span>'
            '<p class="card-subtitle">Every candidate carries a readiness stage rather than an unqualified '
            'activity claim, so results are always shown at the right level of confidence.</p>'
            '</div>'
        )
        refresh_btn = gr.Button("Refresh", variant="primary")
        empty_html = gr.HTML()
        table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown")

        with gr.Accordion("Advanced details (full record, for developers/QA)", open=False):
            full_table = gr.Dataframe(interactive=False, wrap=True)

        refresh_btn.click(fn=_reports_view, inputs=[shared_state], outputs=[empty_html, table, full_table])
