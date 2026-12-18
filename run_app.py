"""Entry point: `python run_app.py` launches the AMP-GEN Gradio app.

On Google Colab, localhost isn't reachable from your browser, so this script
auto-detects Colab and launches with share=True (a public gradio.live URL)
instead. Locally, it launches normally on http://127.0.0.1:7860.
"""
from ui.app import build_ui

try:
    import google.colab  # noqa: F401
    _ON_COLAB = True
except ImportError:
    _ON_COLAB = False

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(debug=True, share=_ON_COLAB)
