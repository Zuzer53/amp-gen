"""Small, dependency-free HTML/markdown rendering helpers shared across tabs.
Kept separate so each tab file stays focused on its own layout and logic.

Both old-style imports (from ui.theme) and new-style imports (from ui.components)
are supported — helpers that live in theme.py are re-exported here so callers
don't need to care which file they came from.
"""
import pandas as pd

# Re-export theme helpers so tabs can use either import path without breaking.
from ui.theme import model_label, risk_badge, status_badge  # noqa: F401


# ---------------------------------------------------------------------------
# Bool / status badges
# ---------------------------------------------------------------------------

def bool_badge(value, true_label: str, false_label: str) -> str:
    if value is True:
        return f'<span class="badge badge-green">{true_label}</span>'
    if value is False:
        return f'<span class="badge badge-gray">{false_label}</span>'
    return '<span class="badge badge-gray">—</span>'


def stage_badge(stage: str) -> str:
    stage = stage or ""
    if "Field-Validated" in stage:
        cls = "badge-green"
    elif "Experimentally Active" in stage:
        cls = "badge-blue"
    elif "Structurally Stable" in stage or "Mechanistically Plausible" in stage:
        cls = "badge-amber"
    else:
        cls = "badge-gray"
    return f'<span class="badge {cls}">{stage}</span>'


# ---------------------------------------------------------------------------
# Score bar
# ---------------------------------------------------------------------------

def score_bar(score, max_value: float = 100.0) -> str:
    try:
        score = float(score)
    except (TypeError, ValueError):
        return "—"
    pct = max(0.0, min(100.0, (score / max_value) * 100))
    color = (
        "var(--green-600)" if pct >= 75
        else "var(--blue-500)" if pct >= 50
        else "var(--amber-600)"
    )
    return (
        f'<div style="display:flex; align-items:center; gap:8px; min-width:130px;">'
        f'<div class="pbar-track" style="flex:1; height:7px;">'
        f'<div class="pbar-fill" style="width:{pct:.0f}%; background:{color};"></div>'
        f'</div>'
        f'<span style="font-size:12px; font-weight:700; color:var(--ink-700); '
        f'min-width:28px; text-align:right;">{score:.1f}</span>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Sequence helpers
# ---------------------------------------------------------------------------

def truncate_seq(seq: str, n: int = 20) -> str:
    if not isinstance(seq, str):
        return ""
    return seq if len(seq) <= n else seq[:n] + "…"


# ---------------------------------------------------------------------------
# Empty / placeholder states
# ---------------------------------------------------------------------------

def empty_state_html(message: str, icon: str = "🔬") -> str:
    return (
        '<div class="card no-hover" style="text-align:center; padding:40px 24px;">'
        f'<div style="font-size:28px; margin-bottom:10px;">{icon}</div>'
        f'<p class="card-subtitle" style="margin:0; max-width:420px; margin:0 auto;">{message}</p>'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Candidate card grid (used on Overview tab)
# ---------------------------------------------------------------------------

def candidate_cards_html(rows, limit: int = 6) -> str:
    """Render the top `limit` candidates (by composite_score) as a card grid."""
    if not rows:
        return empty_state_html(
            "No candidates yet. Run the pipeline in Design Studio to see results here."
        )
    df = pd.DataFrame(rows)
    if "composite_score" in df.columns:
        df = df.sort_values("composite_score", ascending=False)
    df = df.head(limit)

    cards = []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        seq   = r.get("sequence", "")
        score = r.get("composite_score")
        risk  = r.get("overall_safety_risk")
        novel = r.get("novelty_is_novel")

        score_html = f'{float(score):.1f}' if (score is not None and pd.notna(score)) else "—"
        badge_html = risk_badge(str(risk or "")) + "&nbsp;" + bool_badge(novel, "Novel", "Not novel")

        cards.append(
            f'<div class="cand-card">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; '
            f'margin-bottom:8px;">'
            f'<span style="font-size:11px; font-weight:700; color:var(--ink-300); '
            f'text-transform:uppercase; letter-spacing:0.06em;">#{i}</span>'
            f'{badge_html}'
            f'</div>'
            f'<div class="cand-seq">{seq}</div>'
            f'<div class="cand-row">'
            f'<div><div class="cand-score">{score_html}</div>'
            f'<div class="cand-label">Composite score</div></div>'
            f'</div>'
            f'</div>'
        )

    grid_class = "grid-2" if len(cards) <= 2 else "grid-3"
    return f'<div class="{grid_class}">{"".join(cards)}</div>'