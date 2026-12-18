"""AMP-GEN design system — single source of truth for all visual tokens,
CSS utilities, and shared rendering helpers.

Kept separate from tab logic so the visual language can evolve without
touching any callback / business logic.
"""
import gradio as gr

CLINICAL_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ================================================================
   DESIGN TOKENS
   ================================================================ */
:root {
  /* Ink scale */
  --ink-900: #0F1A2B;
  --ink-700: #374151;
  --ink-500: #6B7280;
  --ink-300: #9CA3AF;

  /* Surfaces */
  --surface:     #FFFFFF;
  --surface-alt: #F8FAFC;
  --line:        #E5E7EB;
  --line-soft:   #F3F4F6;

  /* Blue accent */
  --blue-50:  #EFF6FF;
  --blue-100: #DBEAFE;
  --blue-500: #3B82F6;
  --blue-600: #2563EB;
  --blue-700: #1D4ED8;

  /* Semantic */
  --green-50:  #ECFDF5;
  --green-600: #059669;
  --amber-50:  #FFFBEB;
  --amber-600: #B45309;
  --red-50:    #FEF2F2;
  --red-600:   #DC2626;

  /* Shape */
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;

  /* Shadow */
  --shadow-sm: 0 1px 3px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
  --shadow-md: 0 4px 12px rgba(15,23,42,0.10), 0 1px 3px rgba(15,23,42,0.06);
}

/* ================================================================
   RESET / BASE
   ================================================================ */
* {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  box-sizing: border-box;
}
code, .mono, pre {
  font-family: 'JetBrains Mono', 'Fira Mono', monospace !important;
}
body, .gradio-container {
  background: var(--surface-alt) !important;
}
.gradio-container {
  max-width: 1360px !important;
  margin: 0 auto !important;
}
footer { display: none !important; }

/* ================================================================
   TOP HEADER
   ================================================================ */
#app-header {
  background: var(--surface);
  border-bottom: 1px solid var(--line);
  padding: 18px 28px 14px 28px;
  margin: -16px -16px 0 -16px;
}
#brand-row {
  display: flex;
  align-items: baseline;
  gap: 10px;
}
#brand-mark {
  font-size: 22px;
  font-weight: 800;
  color: var(--ink-900);
  letter-spacing: -0.025em;
  margin: 0;
}
#brand-mark span { color: var(--blue-600); }
#brand-tagline {
  font-size: 13px;
  color: var(--ink-500);
  margin: 3px 0 0 0;
  font-weight: 500;
  letter-spacing: 0.01em;
}

/* ================================================================
   NAVIGATION TABS  — always visible, Vercel/Linear style
   ================================================================ */
.tabs { border: none !important; background: transparent !important; }

.tab-nav, .tabs > .tab-nav {
  border-bottom: 1px solid var(--line) !important;
  background: var(--surface) !important;
  padding: 0 8px !important;
  gap: 0 !important;
  margin-top: 0 !important;
  flex-wrap: nowrap !important;
  overflow-x: auto !important;
}

/* ── INACTIVE ── always clearly readable */
.tab-nav button,
button[role="tab"] {
  font-weight: 600 !important;
  font-size: 13.5px !important;
  color: #374151 !important;           /* solid dark-gray — AA on white */
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  padding: 12px 15px 10px 15px !important;
  border-radius: 0 !important;
  cursor: pointer !important;
  transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease !important;
  white-space: nowrap !important;
}

/* ── HOVER ── subtle lift, not the primary visibility mechanism */
.tab-nav button:hover,
button[role="tab"]:hover {
  color: var(--ink-900) !important;
  background: var(--surface-alt) !important;
}

/* ── ACTIVE ── blue underline + tinted background */
.tab-nav button.selected,
button[role="tab"][aria-selected="true"] {
  color: var(--blue-600) !important;
  border-bottom: 2px solid var(--blue-600) !important;
  background: var(--blue-50) !important;
}

/* ================================================================
   CARDS
   ================================================================ */
.card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-lg);
  padding: 20px 24px;
  margin-bottom: 16px;
  box-shadow: var(--shadow-sm);
  transition: box-shadow 0.18s ease, transform 0.18s ease;
}
.card:hover {
  box-shadow: var(--shadow-md);
  transform: translateY(-1px);
}
/* Disable hover lift on info-only / static cards */
.card.no-hover:hover {
  box-shadow: var(--shadow-sm);
  transform: none;
}

.card-title {
  font-size: 14px;
  font-weight: 700;
  color: var(--ink-900);
  margin: 0 0 4px 0;
  letter-spacing: -0.01em;
}
.card-subtitle {
  font-size: 13px;
  color: var(--ink-500);
  margin: 0 0 14px 0;
  line-height: 1.6;
}
.card-subtitle:last-child { margin-bottom: 0; }

/* Backwards-compat aliases from old theme */
.ampgen-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-lg);
  padding: 20px 24px;
  margin-bottom: 16px;
  box-shadow: var(--shadow-sm);
}

/* ================================================================
   SECTION LABELS / TYPOGRAPHY HIERARCHY
   ================================================================ */
.section-label {
  font-size: 11px;
  font-weight: 700;
  color: var(--blue-700);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  margin-bottom: 8px;
  display: block;
}
/* Old alias */
.section-title {
  font-size: 11px;
  font-weight: 700;
  color: var(--ink-900);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin: 0 0 10px 0;
}
.section-sub {
  font-size: 13px;
  color: var(--ink-500);
  margin: -4px 0 14px 0;
  line-height: 1.6;
}

/* ================================================================
   STAT / METRIC DISPLAY
   ================================================================ */
.stat-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-md);
  padding: 16px 20px;
  box-shadow: var(--shadow-sm);
}
.stat-value {
  font-size: 26px;
  font-weight: 800;
  color: var(--ink-900);
  letter-spacing: -0.02em;
  line-height: 1;
}
.stat-label {
  font-size: 11.5px;
  color: var(--ink-500);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-top: 4px;
}

/* Large inline metric (used in overview cards) */
.cand-score {
  font-size: 28px;
  font-weight: 800;
  color: var(--blue-600);
  letter-spacing: -0.025em;
  line-height: 1;
}
.cand-label {
  font-size: 11px;
  color: var(--ink-300);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-top: 3px;
}
.cand-seq {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 12px;
  color: var(--ink-700);
  word-break: break-all;
  margin-bottom: 10px;
  line-height: 1.5;
}
.cand-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-md);
  padding: 16px 18px;
  box-shadow: var(--shadow-sm);
  transition: box-shadow 0.15s ease, transform 0.15s ease;
}
.cand-card:hover {
  box-shadow: var(--shadow-md);
  transform: translateY(-1px);
}
.cand-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}

/* ================================================================
   FEATURE CARDS
   ================================================================ */
.feature-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-md);
  padding: 18px 20px;
  box-shadow: var(--shadow-sm);
  transition: box-shadow 0.15s ease, transform 0.15s ease;
}
.feature-card:hover {
  box-shadow: var(--shadow-md);
  transform: translateY(-1px);
}
.feature-icon { font-size: 22px; margin-bottom: 10px; }
.feature-title {
  font-size: 13.5px;
  font-weight: 700;
  color: var(--ink-900);
  margin: 0 0 5px 0;
}
.feature-desc {
  font-size: 12.5px;
  color: var(--ink-500);
  line-height: 1.6;
  margin: 0;
}

/* Old aliases */
.feature-card .f-title { font-weight: 600; font-size: 13.5px; color: var(--ink-900); }
.feature-card .f-desc  { font-size: 12.5px; color: var(--ink-500); margin-top: 3px; }

/* ================================================================
   GRIDS (responsive)
   ================================================================ */
.grid-3 {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 14px;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 14px;
}
@media (max-width: 900px) {
  .grid-3 { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 600px) {
  .grid-3, .grid-2 { grid-template-columns: 1fr; }
}

/* ================================================================
   WORKFLOW STRIP
   ================================================================ */
.workflow-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px;
}
.workflow-node {
  flex: 1;
  min-width: 90px;
  text-align: center;
  background: var(--blue-50);
  border: 1px solid var(--blue-100);
  border-radius: var(--radius-md);
  padding: 12px 8px;
  color: var(--blue-700);
  font-weight: 700;
  font-size: 12.5px;
}
.workflow-arrow {
  color: var(--ink-300);
  font-size: 18px;
  padding: 0 2px;
}

/* ================================================================
   BADGES
   ================================================================ */
.badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.01em;
  line-height: 1.6;
}
/* New names */
.badge-green  { background: var(--green-50);  color: var(--green-600); }
.badge-amber  { background: var(--amber-50);  color: var(--amber-600); }
.badge-red    { background: var(--red-50);    color: var(--red-600);   }
.badge-blue   { background: var(--blue-50);   color: var(--blue-700);  }
.badge-gray   { background: var(--line-soft); color: var(--ink-500);   }
/* Old names (alias) */
.badge-high     { background: var(--green-50);  color: var(--green-600); }
.badge-medium   { background: var(--blue-50);   color: var(--blue-700);  }
.badge-low      { background: var(--amber-50);  color: var(--amber-600); }
.badge-filtered { background: var(--red-50);    color: var(--red-600);   }
.badge-neutral  { background: var(--line-soft); color: var(--ink-500);   }

/* ================================================================
   BUTTONS
   ================================================================ */
button.primary, .gr-button-primary {
  background: var(--blue-600) !important;
  border: 1px solid var(--blue-600) !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  border-radius: var(--radius-sm) !important;
  box-shadow: none !important;
  transition: background 0.15s ease !important;
}
button.primary:hover { background: var(--blue-700) !important; }

button.secondary {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  color: var(--ink-700) !important;
  font-weight: 600 !important;
  border-radius: var(--radius-sm) !important;
  transition: background 0.15s ease, border-color 0.15s ease !important;
}
button.secondary:hover {
  background: var(--surface-alt) !important;
  border-color: var(--ink-300) !important;
}

/* ================================================================
   INPUTS
   ================================================================ */
label span {
  font-size: 12.5px !important;
  font-weight: 600 !important;
  color: var(--ink-700) !important;
}
input, textarea, select {
  border-radius: var(--radius-sm) !important;
  border: 1px solid var(--line) !important;
  font-size: 13.5px !important;
  transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
input:focus, textarea:focus, select:focus {
  border-color: var(--blue-500) !important;
  box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
  outline: none !important;
}

/* ── CHECKBOXES — restyled as clean check cards ── */
.gr-checkbox-group, .gr-checkbox {
  border: none !important;
  background: transparent !important;
}
input[type="checkbox"] {
  accent-color: var(--blue-600) !important;
  width: 15px !important;
  height: 15px !important;
  border-radius: 4px !important;
}
.gr-checkbox label {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: var(--radius-sm) !important;
  padding: 8px 14px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  color: var(--ink-700) !important;
  cursor: pointer !important;
  transition: border-color 0.15s ease, background 0.15s ease !important;
}
.gr-checkbox input:checked + label,
.gr-checkbox label:has(input:checked) {
  border-color: var(--blue-500) !important;
  background: var(--blue-50) !important;
  color: var(--blue-700) !important;
}

/* ── SLIDERS ── */
input[type="range"] {
  accent-color: var(--blue-600) !important;
  height: 4px !important;
  border: none !important;
  box-shadow: none !important;
}

/* ================================================================
   TABLES
   ================================================================ */
.table-wrap {
  border: 1px solid var(--line) !important;
  border-radius: var(--radius-md) !important;
  overflow: hidden !important;
}
table.table { font-size: 13px !important; }
thead th {
  background: var(--surface-alt) !important;
  color: var(--ink-700) !important;
  font-weight: 700 !important;
  font-size: 11.5px !important;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 10px 14px !important;
  border-bottom: 1px solid var(--line) !important;
  position: sticky;
  top: 0;
  z-index: 1;
}
tbody tr { transition: background 0.1s ease; }
tbody tr:hover { background: var(--surface-alt) !important; }
tbody tr:nth-child(even) { background: var(--line-soft); }
tbody td { padding: 9px 14px !important; vertical-align: middle !important; }

/* ================================================================
   PROGRESS BAR
   ================================================================ */
.pbar-track {
  background: var(--line-soft);
  border-radius: 999px;
  height: 6px;
  width: 100%;
  overflow: hidden;
}
.pbar-fill {
  background: var(--blue-500);
  height: 100%;
  border-radius: 999px;
}

/* ================================================================
   QUICK-START STEPS
   ================================================================ */
.qs-step {
  display: flex;
  gap: 12px;
  align-items: flex-start;
  margin-bottom: 12px;
}
.qs-num {
  flex-shrink: 0;
  width: 22px;
  height: 22px;
  border-radius: 999px;
  background: var(--blue-600);
  color: #FFF;
  font-size: 11px;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
}
.qs-text {
  font-size: 13px;
  color: var(--ink-700);
  padding-top: 2px;
  line-height: 1.5;
}

/* ================================================================
   INFO NOTE
   ================================================================ */
.ampgen-note {
  background: var(--blue-50);
  border: 1px solid var(--blue-100);
  border-radius: var(--radius-sm);
  padding: 10px 14px;
  font-size: 12.5px;
  color: var(--blue-700);
  line-height: 1.5;
}

/* ================================================================
   FOOTER / ABOUT
   ================================================================ */
#footer-note {
  border-top: 1px solid var(--line);
  margin-top: 24px;
  padding: 14px 4px 4px 4px;
  font-size: 11.5px;
  color: var(--ink-300);
  line-height: 1.6;
}

/* ================================================================
   FADE-IN ANIMATION (tab content)
   ================================================================ */
.tabitem {
  animation: fadeSlideIn 0.18s ease both;
}
@keyframes fadeSlideIn {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0);   }
}
"""


def build_theme():
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
    ).set(
        body_background_fill="#F8FAFC",
        block_background_fill="#FFFFFF",
        block_border_color="#E5E7EB",
        block_radius="14px",
        button_primary_background_fill="#2563EB",
        button_primary_background_fill_hover="#1D4ED8",
        button_primary_text_color="#FFFFFF",
    )


# ---------------------------------------------------------------------------
# Shared rendering helpers — used across tabs; kept here for single import.
# Both old-style names (status_badge, risk_badge, model_label) and new-style
# names (from components.py) are provided so no tab needs to change its import.
# ---------------------------------------------------------------------------

def status_badge(row: dict) -> str:
    """Priority badge derived from backend fields."""
    safety_risk  = row.get("overall_safety_risk")
    passed_gates = row.get("passed_gates")
    score        = row.get("composite_score")

    if safety_risk == "high" or passed_gates is False:
        return '<span class="badge badge-filtered">Filtered</span>'
    if score is None:
        return '<span class="badge badge-neutral">Pending</span>'
    if score >= 75:
        return '<span class="badge badge-high">High Priority</span>'
    if score >= 50:
        return '<span class="badge badge-medium">Medium Priority</span>'
    return '<span class="badge badge-low">Low Priority</span>'


def risk_badge(category: str) -> str:
    mapping = {
        "low":      '<span class="badge badge-green">Low risk</span>',
        "moderate": '<span class="badge badge-amber">Moderate risk</span>',
        "high":     '<span class="badge badge-red">High risk</span>',
    }
    return mapping.get(
        (category or "").lower(),
        '<span class="badge badge-gray">Unknown</span>',
    )


def model_label(name: str) -> str:
    mapping = {"esm2": "ESM-2", "protgpt2": "ProtGPT2", "both": "ESM-2 + ProtGPT2"}
    return mapping.get((name or "").lower(), name or "—")