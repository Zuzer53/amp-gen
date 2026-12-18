import gradio as gr
import pandas as pd

from pipeline import AmpGenPipeline
from utils.config_loader import pathogen_registry
from validation.report_generator import report_to_dict
from ui.components import candidate_cards_html, score_bar, risk_badge, bool_badge

_pipeline = None

# Columns shown in the main results table -- kept to the fields a bench
# scientist needs to make a go/no-go call. Everything else remains available
# in Candidate Explorer / Validation Reports for anyone who wants the detail.
DISPLAY_COLUMNS = ["sequence", "source_model", "composite_score", "overall_safety_risk",
                    "novelty_is_novel", "passed_gates", "current_stage"]
COLUMN_LABELS = {
    "sequence": "Sequence",
    "source_model": "Engine",
    "composite_score": "Score",
    "overall_safety_risk": "Safety",
    "novelty_is_novel": "Novel",
    "passed_gates": "Passed gates",
    "current_stage": "Stage",
}


def _get_pipeline() -> AmpGenPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = AmpGenPipeline()
    return _pipeline


def _pathogen_choices():
    registry = pathogen_registry()["pathogens"]
    return [(v["display_name"], k) for k, v in registry.items()]


def _display_table(rows):
    if not rows:
        return pd.DataFrame(columns=[COLUMN_LABELS[c] for c in DISPLAY_COLUMNS])
    df = pd.DataFrame(rows)
    cols = [c for c in DISPLAY_COLUMNS if c in df.columns]
    view = df[cols].copy()
    if "composite_score" in view.columns:
        view = view.sort_values("composite_score", ascending=False)
    if "overall_safety_risk" in view.columns:
        view["overall_safety_risk"] = view["overall_safety_risk"].apply(risk_badge)
    if "novelty_is_novel" in view.columns:
        view["novelty_is_novel"] = view["novelty_is_novel"].apply(lambda v: bool_badge(v, "Novel", "Not novel"))
    if "passed_gates" in view.columns:
        view["passed_gates"] = view["passed_gates"].apply(lambda v: bool_badge(v, "Passed", "Excluded"))
    if "composite_score" in view.columns:
        view["composite_score"] = view["composite_score"].apply(score_bar)
    view.columns = [COLUMN_LABELS.get(c, c) for c in view.columns]
    return view


def run_design(pathogen_key, engine, num_candidates, min_length, max_length, run_structure_on_top_n):
    import traceback
    pipeline = _get_pipeline()
    try:
        result = pipeline.run(
            pathogen_key=pathogen_key,
            engine=engine,
            num_candidates=int(num_candidates),
            min_length=int(min_length),
            max_length=int(max_length),
            run_structure_on_top_n=int(run_structure_on_top_n),
        )
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        error_html = (
            '<div class="card" style="border-color:var(--red-600);">'
            f'<p class="card-title" style="color:var(--red-600);">Run failed</p>'
            f'<p class="card-subtitle">{exc}</p>'
            '<p class="card-subtitle">Full traceback printed to the server console/terminal for diagnosis.</p>'
            '</div>'
        )
        return error_html, pd.DataFrame(), [], "<div></div>"

    mode_label = (
        "Pathogen-conditioned generation"
        if result.conditioning_mode == "retrieval_conditioned" else
        "Unconditioned generation"
    )
    mode_note = (
        "Real annotated reference peptides were used as generation context."
        if result.conditioning_mode == "retrieval_conditioned" else
        "Too few annotated reference peptides exist for this pathogen, so generation proceeded "
        "without pathogen-specific conditioning."
    )
    by_source = result.num_generated_by_source or {}
    source_note = " · ".join(f"{name}: {count}" for name, count in by_source.items()) or "n/a"

    summary_html = (
        '<div class="card">'
        f'<span class="badge badge-blue">{mode_label}</span>'
        f'<p class="card-subtitle" style="margin-top:10px;">{mode_note}</p>'
        '<div class="grid-3" style="margin-top:6px;">'
        f'<div><div class="cand-score">{result.num_generated}</div><div class="cand-label">Generated ({source_note})</div></div>'
        f'<div><div class="cand-score">{result.num_passed_safety_and_gates}</div><div class="cand-label">Passed safety + ranking gates</div></div>'
        '</div>'
        '</div>'
    )

    rows = [report_to_dict(r) for r in result.reports]
    return summary_html, _display_table(rows), rows, candidate_cards_html(rows)


def build_design_studio_tab(shared_state: gr.State):
    with gr.Tab("Design Studio"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Configure Run</span>'
            '<p class="card-subtitle">Choose a target and generative engine, then run the pipeline.</p>'
            '</div>'
        )
        with gr.Row():
            pathogen_dd = gr.Dropdown(choices=_pathogen_choices(), label="Target pathogen",
                                       value=_pathogen_choices()[0][1])
            engine_dd = gr.Dropdown(
                choices=[("Both (ESM-2 + ProtGPT2, recommended)", "both"),
                         ("ESM-2 only (masked resampling)", "esm2"),
                         ("ProtGPT2 only (autoregressive)", "protgpt2")],
                label="Generative engine", value="both")
        with gr.Row():
            num_candidates = gr.Slider(5, 50, value=15, step=1, label="Number of candidates")
            min_length = gr.Slider(8, 30, value=12, step=1, label="Min length")
            max_length = gr.Slider(15, 50, value=40, step=1, label="Max length")
        with gr.Row():
            run_structure_on_top_n = gr.Slider(
                0, 10, value=3, step=1, label="Structure prediction: top-N candidates",
                info="ESMFold will be run on this many top-ranked candidates. Set to 0 to skip structure prediction entirely (faster runs).",
            )

        run_btn = gr.Button("Run pipeline", variant="primary")
        summary_html = gr.HTML()

        gr.HTML('<div style="margin: 18px 0 8px 0;"><span class="section-label">Top Candidates</span></div>')
        cards_html = gr.HTML()

        gr.HTML('<div style="margin: 18px 0 8px 0;"><span class="section-label">Ranked Candidates</span></div>')
        results_table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown")

        run_btn.click(
            fn=run_design,
            inputs=[pathogen_dd, engine_dd, num_candidates, min_length, max_length, run_structure_on_top_n],
            outputs=[summary_html, results_table, shared_state, cards_html],
        )
