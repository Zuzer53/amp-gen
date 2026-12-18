import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from ui.components import empty_state_html, score_bar

BREAKDOWN_LABELS = {
    "sequence": "Sequence",
    "composite_score": "Composite",
    "passed_gates": "Passed gates",
    "novelty_overall_score": "Novelty",
    "current_stage": "Stage",
}


def _build_chart(state):
    fig = go.Figure()
    if not state:
        fig.update_layout(height=380, plot_bgcolor="white", paper_bgcolor="white",
                           annotations=[dict(text="No data yet — run Design Studio first.",
                                              showarrow=False, font=dict(size=13, color="#94A3B8"))])
        return fig
    df = pd.DataFrame(state)
    if "sequence" not in df.columns or "composite_score" not in df.columns:
        return fig
    df = df.sort_values("composite_score", ascending=False).head(15)
    fig.add_trace(go.Bar(
        x=[s[:12] + "…" if len(s) > 12 else s for s in df["sequence"]],
        y=df["composite_score"],
        marker_color="#2563EB",
        marker_line_width=0,
    ))
    fig.update_layout(
        title="Top candidates by composite score",
        xaxis_title="Sequence (truncated)", yaxis_title="Composite score (0–100)",
        height=400, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, sans-serif", color="#2A3B52", size=12),
        margin=dict(t=48, l=48, r=24, b=64),
    )
    fig.update_xaxes(gridcolor="#EEF1F6")
    fig.update_yaxes(gridcolor="#EEF1F6")
    return fig


def _breakdown_table(state):
    if not state:
        return empty_state_html("No data yet — run Design Studio first."), pd.DataFrame()
    df = pd.DataFrame(state)
    cols = [c for c in df.columns if c.startswith("safety_") or c in
            ("sequence", "composite_score", "passed_gates", "novelty_overall_score", "current_stage")]
    view = df[cols].copy() if cols else df.copy()
    if "composite_score" in view.columns:
        view = view.sort_values("composite_score", ascending=False)
        view["composite_score"] = view["composite_score"].apply(score_bar)
    if "passed_gates" in view.columns:
        view["passed_gates"] = view["passed_gates"].apply(lambda v: "✅ Passed" if v else "⛔ Excluded")
    view.columns = [BREAKDOWN_LABELS.get(c, c.replace("safety_", "").replace("_", " ").title()) for c in view.columns]
    return "", view


def build_ranking_dashboard_tab(shared_state: gr.State):
    with gr.Tab("Ranking Dashboard"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Ranking</span>'
            '<p class="card-subtitle">Composite scores combine configurable component weights '
            '(<code>config/scoring_weights.yaml</code>). Every score can be audited below, not just trusted.</p>'
            '</div>'
        )
        refresh_btn = gr.Button("Refresh", variant="primary")
        chart = gr.Plot()
        empty_html = gr.HTML()
        breakdown = gr.Dataframe(interactive=False, wrap=True, datatype="markdown")

        refresh_btn.click(fn=_build_chart, inputs=[shared_state], outputs=[chart])
        refresh_btn.click(fn=_breakdown_table, inputs=[shared_state], outputs=[empty_html, breakdown])
