import html
import tempfile
from pathlib import Path

import gradio as gr

from structure.esmfold_predictor import ESMFoldPredictor

_predictor = None


def _get_predictor() -> ESMFoldPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ESMFoldPredictor()
    return _predictor


def _render_viewer_html(pdb_text: str) -> str:
    escaped = html.escape(pdb_text)
    # Fix carried over from v1: Gradio's HTML component uses innerHTML, which
    # never executes injected <script> tags. Wrapping the viewer in an
    # iframe srcdoc gives the 3Dmol.js script its own document context.
    inner = f"""
    <div id="viewer" style="height: 460px; width: 100%; position: relative; background: white;"></div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js"></script>
    <script>
      const viewer = $3Dmol.createViewer("viewer", {{backgroundColor: "white"}});
      const pdbData = `{escaped}`;
      viewer.addModel(pdbData, "pdb");
      viewer.setStyle({{}}, {{cartoon: {{color: "spectrum"}}}});
      viewer.zoomTo();
      viewer.render();
    </script>
    """
    return (f'<div class="card" style="padding:0; overflow:hidden;">'
            f'<iframe srcdoc="{html.escape(inner)}" style="width:100%; height:480px; border:none; '
            f'display:block;"></iframe></div>')


def _confidence_badge(mean_plddt):
    if mean_plddt is None:
        return '<span class="badge badge-gray">pLDDT unavailable</span>'
    if mean_plddt >= 90:
        cls, label = "badge-green", "Very high confidence"
    elif mean_plddt >= 70:
        cls, label = "badge-blue", "Confident"
    elif mean_plddt >= 50:
        cls, label = "badge-amber", "Low confidence"
    else:
        cls, label = "badge-red", "Very low confidence"
    return f'<span class="badge {cls}">{label} · mean pLDDT {mean_plddt:.1f}</span>'


def _predict_and_render(sequence: str):
    if not sequence or not sequence.strip():
        return '<div class="card"><p class="card-subtitle">Enter a sequence above to predict its structure.</p></div>', "", None
    result = _get_predictor().predict(sequence)
    if not result.success:
        error_html = (
            '<div class="card" style="border-color:var(--red-600);">'
            f'<p class="card-subtitle">Prediction failed: {result.error_message}</p></div>'
        )
        return error_html, "", None

    cache_note = " · served from cache" if result.from_cache else ""
    summary = (
        '<div class="card">'
        f'{_confidence_badge(result.mean_plddt)}'
        f'<p class="card-subtitle" style="margin-top:8px;">Structure predicted with ESMFold{cache_note}.</p>'
        '</div>'
    )
    viewer_html = _render_viewer_html(result.pdb_text)

    # tempfile.gettempdir() rather than a hardcoded /tmp, which does not
    # exist on Windows and made the PDB download fail there.
    pdb_path = str(Path(tempfile.gettempdir()) / f"ampgen_{abs(hash(sequence))}.pdb")
    Path(pdb_path).write_text(result.pdb_text)

    return summary, viewer_html, pdb_path


def build_structure_viewer_tab():
    with gr.Tab("Structure Viewer"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Structure Prediction</span>'
            '<p class="card-subtitle">ESMFold prediction with per-residue pLDDT confidence, rendered in an '
            'interactive 3D viewer.</p>'
            '</div>'
        )
        seq_input = gr.Textbox(label="Sequence", placeholder="e.g. GIGKFLHSAKKFGKAFVGEIMNS")
        predict_btn = gr.Button("Predict structure", variant="primary")
        summary_html = gr.HTML()
        viewer_html = gr.HTML()
        download_file = gr.File(label="Download PDB")

        predict_btn.click(fn=_predict_and_render, inputs=[seq_input],
                           outputs=[summary_html, viewer_html, download_file])
