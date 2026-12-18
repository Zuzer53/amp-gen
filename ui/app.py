"""Gradio Blocks composition ONLY -- no pipeline/business logic lives here
(that lives in pipeline.py and the module packages). Each tab is its own
file under ui/tabs/ so any tab can be modified without touching the others.
"""
import gradio as gr

from ui.theme import CLINICAL_CSS, build_theme
from ui.tabs.overview import build_overview_tab
from ui.tabs.design_studio import build_design_studio_tab
from ui.tabs.candidate_explorer import build_candidate_explorer_tab
from ui.tabs.ranking_dashboard import build_ranking_dashboard_tab
from ui.tabs.safety_report import build_safety_report_tab
from ui.tabs.novelty_report import build_novelty_report_tab
from ui.tabs.structure_viewer import build_structure_viewer_tab
from ui.tabs.reports import build_reports_tab
from ui.tabs.export import build_export_tab
from ui.tabs.about import build_about_tab


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AMP-GEN | Peptide Prioritization Platform", theme=build_theme(), css=CLINICAL_CSS) as demo:
        with gr.Column(elem_id="app-header"):
            gr.Markdown(
                '<div id="brand-row">'
                '<p id="brand-mark">AMP<span>-GEN</span></p>'
                '</div>'
                '<p id="brand-tagline">Computational Peptide Prioritization Platform</p>'
            )

        shared_state = gr.State([])  # holds the last Design Studio run's candidate report rows

        with gr.Tabs():
            build_overview_tab(shared_state)
            build_design_studio_tab(shared_state)
            build_candidate_explorer_tab(shared_state)
            build_ranking_dashboard_tab(shared_state)
            build_safety_report_tab(shared_state)
            build_novelty_report_tab(shared_state)
            build_structure_viewer_tab()
            build_reports_tab(shared_state)
            build_export_tab(shared_state)
            build_about_tab()

    return demo


if __name__ == "__main__":
    try:
        import google.colab  # noqa: F401
        _on_colab = True
    except ImportError:
        _on_colab = False
    demo = build_ui()
    demo.launch(debug=True, share=_on_colab)
