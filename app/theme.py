"""Design tokens and editorial audio-laboratory CSS aligned with docs/DESIGN_SYSTEM.md."""

from __future__ import annotations

COLORS: dict[str, str] = {
    "bg": "#0F1214",
    "surface": "#161A1D",
    "surface_raised": "#1E2327",
    "border": "#2A3136",
    "text_primary": "#ECE7DC",
    "text_secondary": "#B5B0A4",
    "text_muted": "#8F8A7F",
    "accent": "#C6E05E",
    "on_accent": "#0F1214",
    "warning": "#D9A441",
    "error": "#DF7A6B",
}

EMOTION_COLORS: dict[str, str] = {
    "neutral": "#A8A59E",
    "calm": "#7FB5A8",
    "happy": "#D8BE6B",
    "sad": "#7A9EC4",
    "angry": "#D97B6C",
    "fearful": "#B091C8",
    "disgust": "#8FAD6A",
    "surprised": "#DF9A68",
}

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

  :root {
    --ss-bg: #0F1214;
    --ss-surface: #161A1D;
    --ss-surface-raised: #1E2327;
    --ss-border: #2A3136;
    --ss-text-primary: #ECE7DC;
    --ss-text-secondary: #B5B0A4;
    --ss-text-muted: #8F8A7F;
    --ss-accent: #C6E05E;
    --ss-on-accent: #0F1214;
    --ss-warning: #D9A441;
    --ss-error: #DF7A6B;
  }

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--ss-text-primary);
    background-color: var(--ss-bg);
  }

  .stApp {
    background-color: var(--ss-bg);
  }

  /* Constrain max width and remove excess default Streamlit padding */
  .block-container {
    max-width: 1200px !important;
    padding-top: 3.25rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
  }

  /* Hide decorative header rainbow & default Streamlit footer; keep .ss-disclaimer visible */
  [data-testid="stDecoration"] {
    display: none;
  }
  header[data-testid="stHeader"] {
    background: rgba(15, 18, 20, 0.94);
    border-bottom: 1px solid var(--ss-border);
    height: 2.75rem;
  }
  [data-testid="stAppDeployButton"] {
    display: none;
  }
  footer:not(.ss-disclaimer) {
    visibility: hidden;
  }
  .ss-disclaimer {
    visibility: visible !important;
  }

  /* Editorial header */
  .ss-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 1rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--ss-border);
    flex-wrap: wrap;
  }
  .ss-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
  }
  .ss-brand-title {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1.15;
    color: var(--ss-text-primary);
  }
  .ss-brand-sub {
    margin: 0.15rem 0 0 0;
    font-size: 0.875rem;
    color: var(--ss-text-secondary);
    line-height: 1.35;
  }
  .ss-status-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.65rem;
    background: var(--ss-surface);
    border: 1px solid var(--ss-border);
    border-radius: 2px;
    font-family: 'IBM Plex Mono', 'Cascadia Mono', ui-monospace, monospace;
    font-size: 0.72rem;
    color: var(--ss-text-secondary);
    font-variant-numeric: tabular-nums;
  }
  .ss-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background: var(--ss-accent);
    display: inline-block;
  }

  /* Structural panels */
  .ss-panel {
    background: var(--ss-surface);
    border: 1px solid var(--ss-border);
    border-radius: 2px;
    padding: 1rem 1.125rem;
    margin-bottom: 1rem;
  }
  .ss-panel-label {
    font-family: 'IBM Plex Mono', 'Cascadia Mono', ui-monospace, monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ss-text-muted);
    margin: 0 0 0.55rem 0;
  }
  .ss-section-heading {
    font-size: 1rem;
    font-weight: 600;
    margin: 0 0 0.45rem 0;
    color: var(--ss-text-primary);
  }

  /* Metadata grid */
  .ss-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem 0.85rem;
    margin-top: 0.25rem;
  }
  .ss-meta-item {
    border-top: 1px solid var(--ss-border);
    padding-top: 0.45rem;
    min-width: 0;
  }
  .ss-meta-key {
    font-size: 0.72rem;
    color: var(--ss-text-muted);
    display: block;
    margin-bottom: 0.1rem;
  }
  .ss-meta-val {
    font-family: 'IBM Plex Mono', 'Cascadia Mono', ui-monospace, monospace;
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--ss-text-primary);
    font-variant-numeric: tabular-nums;
    display: block;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  /* Prediction hero readout */
  .ss-pred-box {
    background: var(--ss-surface);
    border: 1px solid var(--ss-border);
    border-left: 3px solid var(--ss-accent);
    border-radius: 2px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
  }
  .ss-pred-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
  }
  .ss-pred-emotion {
    font-size: 1.75rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ss-text-primary);
    line-height: 1.15;
    margin: 0;
  }
  .ss-pred-code {
    font-family: 'IBM Plex Mono', 'Cascadia Mono', ui-monospace, monospace;
    font-size: 0.78rem;
    color: var(--ss-text-muted);
    margin-left: 0.45rem;
    font-weight: 400;
  }
  .ss-pred-score {
    font-family: 'IBM Plex Mono', 'Cascadia Mono', ui-monospace, monospace;
    font-size: 1.45rem;
    font-weight: 500;
    color: var(--ss-accent);
    font-variant-numeric: tabular-nums;
  }
  .ss-pred-note {
    margin: 0.5rem 0 0 0;
    font-size: 0.83rem;
    color: var(--ss-text-secondary);
    line-height: 1.45;
    max-width: 72ch;
  }

  /* Notice banners */
  .ss-caution {
    background: var(--ss-surface-raised);
    border: 1px solid var(--ss-border);
    border-left: 3px solid var(--ss-warning);
    border-radius: 2px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.9rem;
    font-size: 0.82rem;
    color: var(--ss-text-secondary);
    line-height: 1.45;
  }
  .ss-error {
    background: var(--ss-surface-raised);
    border: 1px solid var(--ss-border);
    border-left: 3px solid var(--ss-error);
    border-radius: 2px;
    padding: 0.75rem 1rem;
    margin: 0.75rem 0;
    font-size: 0.85rem;
    color: var(--ss-text-primary);
    line-height: 1.45;
  }
  .ss-disclaimer {
    margin-top: 1.5rem;
    padding: 0.85rem 1rem;
    background: var(--ss-surface);
    border: 1px solid var(--ss-border);
    border-radius: 2px;
    font-size: 0.8rem;
    color: var(--ss-text-secondary);
    line-height: 1.5;
  }
  .ss-disclaimer strong {
    color: var(--ss-text-primary);
  }

  /* Empty workspace state */
  .ss-empty {
    background: var(--ss-surface);
    border: 1px dashed var(--ss-border);
    border-radius: 2px;
    padding: 2.5rem 1.75rem;
    text-align: left;
  }
  .ss-empty-title {
    font-size: 1.15rem !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    color: var(--ss-text-primary);
    margin: 0.75rem 0 0.4rem 0;
  }
  .ss-empty-copy {
    font-size: 0.9rem;
    color: var(--ss-text-secondary);
    line-height: 1.55;
    max-width: 62ch;
    margin: 0 0 1rem 0;
  }
  .ss-spec-list {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.5rem;
  }
  .ss-spec-chip {
    padding: 0.25rem 0.55rem;
    background: var(--ss-bg);
    border: 1px solid var(--ss-border);
    border-radius: 2px;
    font-family: 'IBM Plex Mono', 'Cascadia Mono', ui-monospace, monospace;
    font-size: 0.74rem;
    color: var(--ss-text-secondary);
  }

  /* Streamlit widgets tuned to design tokens */
  [data-testid="stFileUploader"] {
    background: var(--ss-surface);
    border: 1px solid var(--ss-border);
    border-radius: 4px;
    padding: 0.5rem;
  }
  [data-testid="stFileUploaderDropzone"] {
    background: var(--ss-bg);
    border: 1px dashed var(--ss-border);
    border-radius: 2px;
  }
  [data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--ss-accent);
  }

  button[kind="primary"] {
    background-color: var(--ss-accent) !important;
    color: var(--ss-on-accent) !important;
    border: 1px solid var(--ss-accent) !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
    min-height: 42px !important;
    transition: opacity 140ms cubic-bezier(0.2, 0, 0, 1);
  }
  button[kind="primary"]:hover {
    opacity: 0.9 !important;
  }
  button[kind="secondary"] {
    background-color: var(--ss-surface-raised) !important;
    color: var(--ss-text-primary) !important;
    border: 1px solid var(--ss-border) !important;
    border-radius: 4px !important;
    min-height: 40px !important;
  }
  button[kind="secondary"]:hover {
    border-color: var(--ss-accent) !important;
  }

  button:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 2px solid var(--ss-accent) !important;
    outline-offset: 2px !important;
  }

  /* Minimal underline radio navigation */
  div[data-testid="stRadio"] > div {
    flex-direction: row;
    gap: 0.5rem;
  }
  div[data-testid="stRadio"] label {
    background: var(--ss-surface);
    border: 1px solid var(--ss-border);
    border-radius: 4px;
    padding: 0.35rem 0.85rem;
    min-height: 38px;
    cursor: pointer;
    transition: border-color 140ms cubic-bezier(0.2, 0, 0, 1);
  }
  div[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--ss-accent);
    color: var(--ss-accent);
  }

  /* Expander frame */
  [data-testid="stExpander"] {
    background: var(--ss-surface);
    border: 1px solid var(--ss-border);
    border-radius: 2px;
  }

  /* Audio player spacing */
  audio {
    width: 100%;
    height: 40px;
  }

  /* Data table polish */
  table {
    font-variant-numeric: tabular-nums;
  }

  .ss-meta-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem 0.85rem;
    margin-top: 0.25rem;
  }

  /* Responsive tablet / mobile stacking */
  @media (max-width: 900px) {
    .ss-meta-grid-4 {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .block-container {
      padding-left: 1rem !important;
      padding-right: 1rem !important;
      padding-top: 3.6rem !important;
    }
    .ss-brand-title {
      font-size: 1.45rem;
    }
    .ss-pred-emotion {
      font-size: 1.4rem;
    }
    .ss-pred-score {
      font-size: 1.2rem;
    }
    button[kind="primary"], button[kind="secondary"] {
      min-height: 44px !important;
    }
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      transition: none !important;
      animation: none !important;
    }
  }
</style>
"""
