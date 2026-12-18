import gradio as gr
import pandas as pd

from safety.safety_engine import SafetyEngine
from ui.components import empty_state_html, risk_badge

_engine = None


def _get_engine() -> SafetyEngine:
    global _engine
    if _engine is None:
        _engine = SafetyEngine()
    return _engine


def _check_single_sequence(sequence: str):
    if not sequence or not sequence.strip():
        return empty_state_html("Enter a sequence above and run the safety checks."), pd.DataFrame()
    report = _get_engine().evaluate(sequence)
    rows = [{"Check": name.replace("_", " ").title(), "Score": r.score, "Risk": risk_badge(r.risk_category),
             "Proxy model": "Yes" if r.is_proxy else "No", "Detail": r.detail}
            for name, r in report.results.items()]
    summary = (
        '<div class="card">'
        f'{risk_badge(report.overall_risk_category)}'
        f'<p class="card-subtitle" style="margin-top:10px;">{report.recommended_action}</p>'
        '</div>'
    )
    return summary, pd.DataFrame(rows)


def _batch_view(state):
    if not state:
        return empty_state_html("No batch yet — generate candidates in Design Studio first."), pd.DataFrame()
    df = pd.DataFrame(state)
    cols = [c for c in df.columns if c.startswith("safety_") or c in ("sequence", "overall_safety_risk")]
    view = df[cols].copy() if cols else df.copy()
    if "overall_safety_risk" in view.columns:
        view["overall_safety_risk"] = view["overall_safety_risk"].apply(risk_badge)
    view.columns = [c.replace("safety_", "").replace("_", " ").title() if c != "sequence" else "Sequence"
                    for c in view.columns]
    return "", view


def build_safety_report_tab(shared_state: gr.State):
    with gr.Tab("Safety Report"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Safety Screening</span>'
            '<p class="card-subtitle">Hemolysis and general toxicity are gated checks — candidates that '
            'fail either are excluded from the default ranked list. Phytotoxicity is reported as an '
            'unvalidated heuristic proxy, since no mature public model exists for it yet.</p>'
            '</div>'
        )
        with gr.Row():
            seq_input = gr.Textbox(label="Check a single sequence", placeholder="e.g. GIGKFLHSAKKFGKAFVGEIMNS")
            check_btn = gr.Button("Run safety checks", variant="primary")
        single_summary = gr.HTML()
        single_table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown")
        check_btn.click(fn=_check_single_sequence, inputs=[seq_input], outputs=[single_summary, single_table])

        gr.HTML('<div style="margin: 18px 0 8px 0;"><span class="section-label">Current Batch</span></div>')
        batch_btn = gr.Button("Show batch safety results", variant="secondary")
        batch_empty = gr.HTML()
        batch_table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown")
        batch_btn.click(fn=_batch_view, inputs=[shared_state], outputs=[batch_empty, batch_table])
