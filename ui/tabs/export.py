from pathlib import Path

import gradio as gr
import pandas as pd

from utils.config_loader import resolve_path
from ui.components import empty_state_html


def _export_dir() -> Path:
    d = resolve_path("data/exports")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _export_pdf(state):
    if not state:
        return empty_state_html("No candidates to export yet — generate a batch in Design Studio first."), None

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer

    df = pd.DataFrame(state)
    if "composite_score" in df.columns:
        df = df.sort_values("composite_score", ascending=False)

    path = _export_dir() / "amp-gen_candidate_report.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=letter,
                             topMargin=0.6 * inch, bottomMargin=0.6 * inch,
                             leftMargin=0.6 * inch, rightMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleBlue", parent=styles["Title"], textColor=colors.HexColor("#1D4ED8"))
    subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"], textColor=colors.HexColor("#5B6B84"),
                                     fontSize=10, spaceAfter=14)
    note_style = ParagraphStyle("Note", parent=styles["Normal"], textColor=colors.HexColor("#5B6B84"), fontSize=8)

    elements = [
        Paragraph("AMP-GEN Candidate Report", title_style),
        Paragraph("Computational Peptide Prioritization Platform &mdash; validation-readiness export", subtitle_style),
    ]

    cols = [c for c in ["sequence", "current_stage", "composite_score", "overall_safety_risk",
                         "novelty_is_novel", "source_model"] if c in df.columns]
    header_labels = {
        "sequence": "Sequence", "current_stage": "Readiness Stage", "composite_score": "Score",
        "overall_safety_risk": "Safety", "novelty_is_novel": "Novel", "source_model": "Engine",
    }
    table_data = [[header_labels.get(c, c) for c in cols]]
    for _, row in df.iterrows():
        rendered = []
        for c in cols:
            val = row.get(c)
            if c == "composite_score" and pd.notna(val):
                val = f"{float(val):.1f}"
            elif c == "novelty_is_novel":
                val = "Yes" if val else "No"
            rendered.append(Paragraph(str(val), styles["BodyText"]) if c == "sequence" else str(val))
        table_data.append(rendered)

    tbl = Table(table_data, repeatRows=1, colWidths=None)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F7F9FC")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#2A3B52")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E4E9F0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFBFD")]),
    ]))
    elements.append(tbl)
    elements.append(Spacer(1, 16))
    elements.append(Paragraph(
        "This report reflects computational predictions only. Readiness stages describe how far each "
        "candidate has progressed through in-silico screening; they are not a claim of measured biological "
        "activity. See the About tab for full methodology and scope.", note_style))

    doc.build(elements)
    return "", str(path)


def build_export_tab(shared_state: gr.State):
    with gr.Tab("Downloads / Export"):
        gr.HTML(
            '<div class="card">'
            '<span class="section-label">Export</span>'
            '<p class="card-subtitle">Generate a validation-ready PDF summary of the current ranked candidate '
            'batch. Per-candidate PDB structure files are exported from the Structure Viewer tab.</p>'
            '</div>'
        )
        export_btn = gr.Button("Generate PDF report", variant="primary")
        empty_html = gr.HTML()
        pdf_file = gr.File(label="PDF download")

        export_btn.click(fn=_export_pdf, inputs=[shared_state], outputs=[empty_html, pdf_file])
