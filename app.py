"""Clinical Screening Web Application for Sleep Disorder Classifier.

Styled in Retro-OS Neo-Brutalism (high-contrast monochrome 90s desktop UI).
"""

from __future__ import annotations

import base64
import inspect
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from src.predict import DEMO_PATIENTS, get_web_form_schema, predict_patient

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="SLEEP_OS // Sleep Disorder Classifier",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Retro-OS SVG Assets (Rendered via base64 data-URI <img> so st.html keeps them)
# ---------------------------------------------------------------------------
def _svg_img(
    svg_markup: str,
    width: int,
    height: int,
    alt: str = "",
    cls: str = "",
) -> str:
    b64 = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    cls_attr = f' class="{cls}"' if cls else ""
    return (
        f'<img{cls_attr} src="data:image/svg+xml;base64,{b64}" '
        f'width="{width}" height="{height}" alt="{alt}" '
        'style="display:block; border:none !important; background:transparent !important; box-shadow:none !important;" />'
    )


SVG_WIREFRAME_GLOBE = _svg_img(
    '<svg width="26" height="26" viewBox="0 0 32 32" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="16" cy="16" r="14" stroke="#111111" stroke-width="2"/>'
    '<ellipse cx="16" cy="16" rx="7" ry="14" stroke="#111111" stroke-width="1.75"/>'
    '<line x1="2" y1="16" x2="30" y2="16" stroke="#111111" stroke-width="1.75"/>'
    '<path d="M4.5 9.5H27.5" stroke="#111111" stroke-width="1.5"/>'
    '<path d="M4.5 22.5H27.5" stroke="#111111" stroke-width="1.5"/>'
    '<line x1="16" y1="2" x2="16" y2="30" stroke="#111111" stroke-width="1.75"/>'
    "</svg>",
    width=26,
    height=26,
    alt="Wireframe Globe",
    cls="retro-globe",
)

SVG_PIXEL_CURSOR = _svg_img(
    '<svg width="30" height="30" viewBox="0 0 16 16" '
    'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="2" y="1" width="1" height="12" fill="#111111"/>'
    '<rect x="3" y="2" width="1" height="10" fill="#FFFFFF"/>'
    '<rect x="4" y="3" width="1" height="8" fill="#FFFFFF"/>'
    '<rect x="5" y="4" width="1" height="6" fill="#FFFFFF"/>'
    '<rect x="6" y="5" width="1" height="5" fill="#FFFFFF"/>'
    '<rect x="7" y="6" width="1" height="4" fill="#FFFFFF"/>'
    '<rect x="8" y="7" width="1" height="3" fill="#FFFFFF"/>'
    '<rect x="9" y="8" width="1" height="2" fill="#FFFFFF"/>'
    '<rect x="3" y="1" width="1" height="1" fill="#111111"/>'
    '<rect x="4" y="2" width="1" height="1" fill="#111111"/>'
    '<rect x="5" y="3" width="1" height="1" fill="#111111"/>'
    '<rect x="6" y="4" width="1" height="1" fill="#111111"/>'
    '<rect x="7" y="5" width="1" height="1" fill="#111111"/>'
    '<rect x="8" y="6" width="1" height="1" fill="#111111"/>'
    '<rect x="9" y="7" width="1" height="1" fill="#111111"/>'
    '<rect x="10" y="8" width="1" height="2" fill="#111111"/>'
    '<rect x="7" y="10" width="4" height="1" fill="#111111"/>'
    '<rect x="3" y="12" width="1" height="1" fill="#111111"/>'
    '<rect x="4" y="11" width="1" height="1" fill="#111111"/>'
    '<rect x="5" y="10" width="1" height="2" fill="#111111"/>'
    '<rect x="6" y="11" width="1" height="3" fill="#FFFFFF"/>'
    '<rect x="7" y="11" width="1" height="3" fill="#111111"/>'
    '<rect x="5" y="12" width="1" height="2" fill="#111111"/>'
    '<rect x="6" y="14" width="2" height="1" fill="#111111"/>'
    "</svg>",
    width=30,
    height=30,
    alt="Pixel Cursor",
    cls="pixel-cursor-svg",
)

SVG_PIXEL_PULSE = _svg_img(
    '<svg width="16" height="16" viewBox="0 0 16 16" shape-rendering="crispEdges" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<rect x="1" y="8" width="3" height="2" fill="#D4FF00"/>'
    '<rect x="4" y="5" width="2" height="5" fill="#D4FF00"/>'
    '<rect x="6" y="3" width="2" height="10" fill="#D4FF00"/>'
    '<rect x="8" y="8" width="2" height="5" fill="#D4FF00"/>'
    '<rect x="10" y="6" width="2" height="4" fill="#D4FF00"/>'
    '<rect x="12" y="8" width="3" height="2" fill="#D4FF00"/>'
    "</svg>",
    width=16,
    height=16,
    alt="Pulse Icon",
)

SVG_STARBURST_BETA = (
    '<div class="beta-sticker" title="Beta Release v2.4">'
    + _svg_img(
        '<svg width="92" height="92" viewBox="0 0 104 104" xmlns="http://www.w3.org/2000/svg">'
        '<polygon points="50,3 59,18 75,9 75,26 93,26 84,42 98,52 83,61 91,78 73,77 72,95 56,85 48,99 40,84 24,93 25,75 7,75 16,59 2,49 17,40 9,23 27,24 28,6 44,16" '
        'fill="#111111" transform="translate(4, 4)"/>'
        '<polygon points="50,3 59,18 75,9 75,26 93,26 84,42 98,52 83,61 91,78 73,77 72,95 56,85 48,99 40,84 24,93 25,75 7,75 16,59 2,49 17,40 9,23 27,24 28,6 44,16" '
        'fill="#D4FF00" stroke="#111111" stroke-width="2.5" stroke-linejoin="miter"/>'
        '<text x="50" y="55" text-anchor="middle" font-family="Impact, Arial Black, sans-serif" '
        'font-weight="900" font-size="19" fill="#111111" letter-spacing="1" transform="rotate(-10 50 50)">BETA</text>'
        "</svg>",
        width=92,
        height=92,
        alt="BETA Sticker",
    )
    + "</div>"
)

SVG_BARCODE = _svg_img(
    '<svg width="168" height="34" viewBox="0 0 168 34" shape-rendering="crispEdges" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<rect x="0" y="0" width="4" height="34" fill="#111111"/>'
    '<rect x="6" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="11" y="0" width="6" height="34" fill="#111111"/>'
    '<rect x="20" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="25" y="0" width="4" height="34" fill="#111111"/>'
    '<rect x="31" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="37" y="0" width="5" height="34" fill="#111111"/>'
    '<rect x="44" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="49" y="0" width="3" height="34" fill="#111111"/>'
    '<rect x="56" y="0" width="6" height="34" fill="#111111"/>'
    '<rect x="64" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="69" y="0" width="4" height="34" fill="#111111"/>'
    '<rect x="76" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="81" y="0" width="5" height="34" fill="#111111"/>'
    '<rect x="89" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="94" y="0" width="3" height="34" fill="#111111"/>'
    '<rect x="100" y="0" width="6" height="34" fill="#111111"/>'
    '<rect x="109" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="114" y="0" width="4" height="34" fill="#111111"/>'
    '<rect x="121" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="126" y="0" width="5" height="34" fill="#111111"/>'
    '<rect x="134" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="139" y="0" width="4" height="34" fill="#111111"/>'
    '<rect x="146" y="0" width="6" height="34" fill="#111111"/>'
    '<rect x="155" y="0" width="2" height="34" fill="#111111"/>'
    '<rect x="160" y="0" width="3" height="34" fill="#111111"/>'
    '<rect x="165" y="0" width="3" height="34" fill="#111111"/>'
    "</svg>",
    width=168,
    height=34,
    alt="System Barcode",
)

# ---------------------------------------------------------------------------
# Retro-OS Neo-Brutalism Global Stylesheet (injected via st.html)
# ---------------------------------------------------------------------------
RETRO_OS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo+Black&family=Space+Mono:ital,wght@0,400;0,700;1,400&display=swap');

:root {
    --os-bg: #ECECE8;
    --os-ink: #111111;
    --os-paper: #FFFFFF;
    --os-sec: #DCDCD8;
    --os-acid: #D4FF00;
    --os-border: 2px solid #111111;
    --os-shadow: 4px 4px 0px #111111;
    --font-display: 'Archivo Black', 'Impact', sans-serif;
    --font-mono: 'Space Mono', 'IBM Plex Mono', monospace;
}

/* Global monochrome paper background */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--os-bg) !important;
    color: var(--os-ink) !important;
    font-family: var(--font-mono) !important;
}

/* Subtle paper grain overlay (zero blur) */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.045;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}

[data-testid="stHeader"] {
    background-color: var(--os-bg) !important;
    border-bottom: 2px solid var(--os-ink) !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
    position: relative;
    z-index: 1;
    padding-top: 5rem !important;
    padding-bottom: 2.8rem !important;
    max-width: 1260px !important;
}

/* Force 0px sharp corners everywhere */
*, *::before, *::after {
    border-radius: 0px !important;
}

/* Typography (preserve Material Symbols icon spans) */
h1, h2, h3 {
    font-family: var(--font-display) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.02em !important;
    color: var(--os-ink) !important;
}

h4, h5, h6, p, label, button, input, select, textarea {
    font-family: var(--font-mono) !important;
}

[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined {
    font-family: "Material Symbols Rounded", "Material Symbols Outlined", sans-serif !important;
}

code {
    background-color: var(--os-sec) !important;
    color: var(--os-ink) !important;
    border: 1px solid var(--os-ink) !important;
    padding: 0.08rem 0.35rem !important;
    font-size: 0.85em !important;
}

hr, [data-testid="stDivider"] {
    border-color: var(--os-ink) !important;
    border-top-width: 2px !important;
    opacity: 1 !important;
}

/* -----------------------------------------------------------------------
   Top Retro OS Desktop Status Bar
   ----------------------------------------------------------------------- */
.os-desktop-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    background: var(--os-paper);
    border: var(--os-border);
    box-shadow: var(--os-shadow);
    padding: 0.55rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--os-ink);
}
.os-desktop-left {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.os-desktop-right {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}
.os-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.2rem 0.5rem;
    border: 2px solid var(--os-ink);
    background: var(--os-sec);
    color: var(--os-ink);
    font-size: 0.74rem;
    font-weight: 700;
}
.os-pill-acid {
    background: var(--os-acid);
    color: var(--os-ink);
}
.os-pill-ink {
    background: var(--os-ink);
    color: var(--os-paper);
}

/* -----------------------------------------------------------------------
   Classic 90s OS Window Frame (Standalone & Streamlit Containers)
   ----------------------------------------------------------------------- */
.os-window {
    background: var(--os-paper);
    border: var(--os-border);
    box-shadow: var(--os-shadow);
    margin-bottom: 0.25rem;
    position: relative;
}
.os-titlebar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--os-ink);
    color: var(--os-paper);
    padding: 0.45rem 0.75rem;
    border-bottom: var(--os-border);
    user-select: none;
}
.os-titlebar-left {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--os-paper);
}
.os-win-controls {
    display: flex;
    align-items: center;
    gap: 0.3rem;
}
.os-win-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 20px;
    height: 20px;
    background: var(--os-paper);
    color: var(--os-ink);
    border: 1.5px solid var(--os-paper);
    font-size: 0.75rem;
    font-weight: 700;
    line-height: 1;
}
.os-win-btn-close {
    background: var(--os-acid);
    color: var(--os-ink);
    border-color: var(--os-acid);
}
.os-window-body {
    padding: 1.35rem 1.5rem;
    background: var(--os-paper);
}

/* Streamlit bordered containers styled as OS Windows (Streamlit 1.65 compatible) */
[class*="st-key-win_"] {
    background-color: var(--os-paper) !important;
    border: 2px solid var(--os-ink) !important;
    box-shadow: 4px 4px 0px var(--os-ink) !important;
    padding: 0 1.15rem 1.15rem 1.15rem !important;
    margin-bottom: 1rem !important;
    overflow: visible !important;
}
[class*="st-key-win_"] > [data-testid="stVerticalBlockBorderWrapper"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
    overflow: visible !important;
}
.os-embedded-titlebar {
    margin: 0 -1.15rem 0.35rem -1.15rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--os-ink);
    color: var(--os-paper);
    padding: 0.45rem 0.8rem;
    border-bottom: 2px solid var(--os-ink);
}

/* -----------------------------------------------------------------------
   Hero Window Content
   ----------------------------------------------------------------------- */
.hero-grid {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 1.25rem;
    align-items: center;
}
.hero-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    background: var(--os-ink);
    color: var(--os-paper);
    padding: 0.25rem 0.6rem;
    margin-bottom: 0.75rem;
}
.hero-display-title {
    font-family: var(--font-display) !important;
    font-size: clamp(1.9rem, 3.6vw, 3rem);
    line-height: 1.04;
    text-transform: uppercase;
    color: var(--os-ink);
    margin: 0 0 0.7rem 0;
    letter-spacing: 0.01em;
}
.hero-subcopy {
    font-size: 0.9rem;
    line-height: 1.65;
    color: var(--os-ink);
    margin: 0;
    max-width: 780px;
}
.acid-mark {
    background: var(--os-acid);
    color: var(--os-ink);
    padding: 0.05rem 0.35rem;
    border: 1.5px solid var(--os-ink);
    font-weight: 700;
    white-space: nowrap;
}
.hero-right-cluster {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
    padding-right: 0.25rem;
}
.beta-sticker {
    display: inline-block;
    line-height: 0;
}

/* -----------------------------------------------------------------------
   Section Headings inside Forms & Insights
   ----------------------------------------------------------------------- */
.retro-section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--os-sec);
    border: 2px solid var(--os-ink);
    padding: 0.35rem 0.65rem;
    margin: 0.65rem 0 0.4rem 0;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--os-ink);
}
.retro-section-head-first {
    margin-top: 0;
}

/* -----------------------------------------------------------------------
   Streamlit Buttons (Primary = Solid Black + White Text; Secondary = #DCDCD8)
   ----------------------------------------------------------------------- */
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-primary"],
.stButton > button {
    border: 2px solid var(--os-ink) !important;
    box-shadow: 4px 4px 0px var(--os-ink) !important;
    font-family: var(--font-mono) !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    padding: 0.5rem 0.85rem !important;
    min-height: 42px !important;
    transition: transform 0.08s ease, box-shadow 0.08s ease, background-color 0.08s ease, color 0.08s ease !important;
}

/* Secondary Button */
button[data-testid="stBaseButton-secondary"] {
    background-color: var(--os-sec) !important;
    color: var(--os-ink) !important;
}
button[data-testid="stBaseButton-secondary"]:hover {
    background-color: var(--os-ink) !important;
    color: var(--os-paper) !important;
    transform: translate(-1px, -1px);
    box-shadow: 5px 5px 0px var(--os-ink) !important;
}
button[data-testid="stBaseButton-secondary"]:hover p,
button[data-testid="stBaseButton-secondary"]:hover span {
    color: var(--os-paper) !important;
}
button[data-testid="stBaseButton-secondary"]:active {
    transform: translate(2px, 2px);
    box-shadow: 2px 2px 0px var(--os-ink) !important;
}

/* Primary Button */
button[data-testid="stBaseButton-primary"] {
    background-color: var(--os-ink) !important;
    color: var(--os-paper) !important;
    border: 2px solid var(--os-ink) !important;
    box-shadow: 4px 4px 0px #555550 !important;
}
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primary"] span {
    color: var(--os-paper) !important;
}
button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--os-acid) !important;
    color: var(--os-ink) !important;
    border-color: var(--os-ink) !important;
    transform: translate(-1px, -1px);
    box-shadow: 5px 5px 0px var(--os-ink) !important;
}
button[data-testid="stBaseButton-primary"]:hover p,
button[data-testid="stBaseButton-primary"]:hover span {
    color: var(--os-ink) !important;
}
button[data-testid="stBaseButton-primary"]:active {
    transform: translate(2px, 2px);
    box-shadow: 2px 2px 0px var(--os-ink) !important;
}

/* -----------------------------------------------------------------------
   Tabs as Retro OS Navigation Bar (Inverted Contrast Hover & Active)
   ----------------------------------------------------------------------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.6rem !important;
    background: transparent !important;
    border-bottom: 2px solid var(--os-ink) !important;
    padding-bottom: 0 !important;
    margin-bottom: 1.1rem !important;
}
[data-testid="stTabs"] button[role="tab"] {
    background-color: var(--os-sec) !important;
    color: var(--os-ink) !important;
    border: 2px solid var(--os-ink) !important;
    border-bottom: none !important;
    padding: 0.55rem 1.15rem !important;
    font-family: var(--font-mono) !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    margin-bottom: -2px !important;
}
[data-testid="stTabs"] button[role="tab"]:hover {
    background-color: var(--os-ink) !important;
    color: var(--os-paper) !important;
}
[data-testid="stTabs"] button[role="tab"]:hover p {
    color: var(--os-paper) !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background-color: var(--os-ink) !important;
    color: var(--os-acid) !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
    color: var(--os-acid) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important;
}

/* -----------------------------------------------------------------------
   Selectbox & Dropdown Menu (Inverted Contrast Hover: Black bg / White text)
   ----------------------------------------------------------------------- */
[data-baseweb="select"] > div {
    background-color: var(--os-paper) !important;
    border: 2px solid var(--os-ink) !important;
    color: var(--os-ink) !important;
    box-shadow: 2px 2px 0px var(--os-ink) !important;
    min-height: 40px !important;
}
[data-baseweb="popover"] {
    border: 2px solid var(--os-ink) !important;
    box-shadow: 4px 4px 0px var(--os-ink) !important;
    background-color: var(--os-paper) !important;
}
[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: var(--os-paper) !important;
    padding: 0 !important;
}
[data-baseweb="menu"] li,
li[role="option"] {
    background-color: var(--os-paper) !important;
    color: var(--os-ink) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.84rem !important;
    border-bottom: 1px solid #DCDCD8 !important;
    padding: 0.5rem 0.75rem !important;
}
[data-baseweb="menu"] li:hover,
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: var(--os-ink) !important;
    color: var(--os-paper) !important;
}

/* Sliders */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: var(--os-ink) !important;
    border: 2px solid var(--os-ink) !important;
    width: 16px !important;
    height: 16px !important;
    box-shadow: 2px 2px 0px var(--os-acid) !important;
}
[data-testid="stSlider"] [data-testid="stThumbValue"] {
    font-family: var(--font-mono) !important;
    font-weight: 700 !important;
    color: var(--os-ink) !important;
    background: var(--os-acid) !important;
    border: 1.5px solid var(--os-ink) !important;
    padding: 0 4px !important;
}

/* Expanders */
[data-testid="stExpander"] {
    border: 2px solid var(--os-ink) !important;
    background: var(--os-paper) !important;
    box-shadow: 4px 4px 0px var(--os-ink) !important;
}
[data-testid="stExpander"] summary {
    background: var(--os-sec) !important;
    color: var(--os-ink) !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    font-size: 0.82rem !important;
}
[data-testid="stExpander"] summary:hover {
    background: var(--os-ink) !important;
    color: var(--os-paper) !important;
}

/* Streamlit Dialog Modal -> Stacked Windows Effect */
[data-testid="stDialog"] [role="dialog"] {
    background: var(--os-paper) !important;
    border: 2px solid var(--os-ink) !important;
    box-shadow:
        6px 6px 0px var(--os-paper),
        6px 6px 0px 2px var(--os-ink),
        12px 12px 0px var(--os-sec),
        12px 12px 0px 2px var(--os-ink) !important;
}

/* -----------------------------------------------------------------------
   Screening Result Card & Probability Bars (Strict Monochrome + Acid Lime)
   ----------------------------------------------------------------------- */
.result-panel {
    border: 2px solid var(--os-ink);
    background: var(--os-paper);
    box-shadow: 4px 4px 0px var(--os-ink);
    margin-bottom: 0.65rem;
}
.result-panel-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.45rem 0.75rem;
    border-bottom: 2px solid var(--os-ink);
    background: var(--os-sec);
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.result-status-tag {
    padding: 0.12rem 0.45rem;
    border: 1.5px solid var(--os-ink);
    font-size: 0.72rem;
    font-weight: 700;
}
.status-none {
    background: var(--os-paper);
    color: var(--os-ink);
}
.status-risk {
    background: var(--os-acid);
    color: var(--os-ink);
}
.status-critical {
    background: var(--os-ink);
    color: var(--os-acid);
}
.result-panel-body {
    padding: 1rem 1.1rem;
}
.result-headline {
    font-family: var(--font-display) !important;
    font-size: 1.45rem;
    line-height: 1.15;
    text-transform: uppercase;
    margin: 0 0 0.55rem 0;
    color: var(--os-ink);
}
.result-metrics-strip {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    border: 2px solid var(--os-ink);
    margin: 0.65rem 0 0.75rem 0;
    background: var(--os-bg);
}
.result-metric-cell {
    padding: 0.45rem 0.6rem;
    border-right: 2px solid var(--os-ink);
}
.result-metric-cell:last-child {
    border-right: none;
}
.result-metric-k {
    font-size: 0.68rem;
    text-transform: uppercase;
    font-weight: 700;
    color: #444440;
}
.result-metric-v {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--os-ink);
}
.result-summary {
    font-size: 0.84rem;
    line-height: 1.55;
    margin: 0;
}

/* Probability Bars */
.prob-block {
    margin-bottom: 0.55rem;
}
.prob-row-top {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.prob-track {
    width: 100%;
    height: 16px;
    background: var(--os-bg);
    border: 2px solid var(--os-ink);
    position: relative;
}
.prob-fill-primary {
    height: 100%;
    background: var(--os-ink);
}
.prob-fill-acid {
    height: 100%;
    background: var(--os-acid);
    border-right: 2px solid var(--os-ink);
}
.prob-fill-muted {
    height: 100%;
    background: #8C8C86;
}

/* Factor Chips */
.chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.2rem 0 0.4rem 0;
}
.retro-chip {
    display: inline-block;
    padding: 0.28rem 0.6rem;
    border: 2px solid var(--os-ink);
    box-shadow: 2px 2px 0px var(--os-ink);
    font-size: 0.76rem;
    font-weight: 700;
    line-height: 1.3;
}
.retro-chip-risk {
    background: #FF3B30;
    color: #FFFFFF;
}
.retro-chip-watch {
    background: #FFE600;
    color: #111111;
}
.retro-chip-good {
    background: #4ADE80;
    color: #111111;
}

/* -----------------------------------------------------------------------
   Stacked-Windows Notification / Disclaimer Box
   ----------------------------------------------------------------------- */
.stacked-notice-wrap {
    position: relative;
    padding: 0 14px 16px 0;
    margin-top: 0.4rem;
}
.stacked-notice {
    position: relative;
    background: var(--os-paper);
    border: 2px solid var(--os-ink);
    box-shadow:
        6px 6px 0px var(--os-paper),
        6px 6px 0px 2px var(--os-ink),
        12px 12px 0px var(--os-sec),
        12px 12px 0px 2px var(--os-ink);
}
.stacked-notice-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--os-ink);
    color: var(--os-paper);
    padding: 0.35rem 0.65rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.stacked-notice-body {
    padding: 0.8rem 0.9rem;
    font-size: 0.8rem;
    line-height: 1.55;
    color: var(--os-ink);
}

/* -----------------------------------------------------------------------
   KPI Stat Cards & Insight Notes (Tab 2)
   ----------------------------------------------------------------------- */
.kpi-card {
    background: var(--os-paper);
    border: 2px solid var(--os-ink);
    box-shadow: 4px 4px 0px var(--os-ink);
    padding: 0.85rem 1rem;
    margin-bottom: 0.5rem;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #444440;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-family: var(--font-display) !important;
    font-size: 1.65rem;
    line-height: 1.1;
    color: var(--os-ink);
    margin-bottom: 0.35rem;
}
.kpi-model {
    display: inline-block;
    background: var(--os-acid);
    border: 1.5px solid var(--os-ink);
    padding: 0.1rem 0.45rem;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
}

.retro-note {
    background: var(--os-bg);
    border: 2px solid var(--os-ink);
    border-left: 6px solid var(--os-ink);
    padding: 0.75rem 0.95rem;
    font-size: 0.83rem;
    line-height: 1.55;
}

/* Images framed cleanly */
[data-testid="stImage"] img {
    border: 2px solid var(--os-ink) !important;
    background: var(--os-paper) !important;
}

/* -----------------------------------------------------------------------
   Retro OS Footer with Barcode
   ----------------------------------------------------------------------- */
.os-footer {
    margin-top: 1.25rem;
    background: var(--os-paper);
    border: 2px solid var(--os-ink);
    box-shadow: 4px 4px 0px var(--os-ink);
    padding: 0.9rem 1.2rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    color: var(--os-ink);
}
.os-footer-meta {
    font-size: 0.75rem;
    line-height: 1.6;
    text-transform: uppercase;
}
.os-barcode-box {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.2rem;
}
.os-barcode-serial {
    font-size: 0.68rem;
    letter-spacing: 0.16em;
    font-weight: 700;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .hero-grid {
        grid-template-columns: 1fr;
    }
    .hero-right-cluster {
        flex-direction: row;
        justify-content: flex-start;
    }
    .result-metrics-strip {
        grid-template-columns: 1fr;
    }
    .result-metric-cell {
        border-right: none;
        border-bottom: 2px solid var(--os-ink);
    }
    .result-metric-cell:last-child {
        border-bottom: none;
    }
}
</style>
"""
st.html(RETRO_OS_CSS)

FIELD_KEYS = {
    "Gender": "input_gender",
    "Age": "input_age",
    "Occupation": "input_occupation",
    "Sleep Duration": "input_sleep_duration",
    "Quality of Sleep": "input_quality_of_sleep",
    "Physical Activity Level": "input_physical_activity",
    "Stress Level": "input_stress_level",
    "BMI Category": "input_bmi_category",
    "Systolic_BP": "input_systolic_bp",
    "Diastolic_BP": "input_diastolic_bp",
    "Heart Rate": "input_heart_rate",
    "Daily Steps": "input_daily_steps",
}

PRESET_SHORT_LABELS = [
    "01 // Healthy Adult",
    "02 // Apnea Risk",
    "03 // Stress Insomnia",
    "04 // Short-Sleep",
    "05 // Optimal Active",
]


@st.cache_data
def load_schema() -> Dict[str, Any]:
    return get_web_form_schema()


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def _window_titlebar_html(filename: str, tag: str = "", embedded: bool = True) -> str:
    """Return classic 90s OS black titlebar HTML with min/max/close controls."""
    cls = "os-embedded-titlebar" if embedded else "os-titlebar"
    tag_html = f'<span style="color:#D4FF00; margin-left:0.5rem;">[{tag}]</span>' if tag else ""
    return (
        f'<div class="{cls}">'
        f'<div class="os-titlebar-left">{SVG_PIXEL_PULSE}<span>{filename}</span>{tag_html}</div>'
        '<div class="os-win-controls" aria-hidden="true">'
        '<span class="os-win-btn">_</span>'
        '<span class="os-win-btn">□</span>'
        '<span class="os-win-btn os-win-btn-close">×</span>'
        "</div>"
        "</div>"
    )


def render_image(path: Path, caption: str) -> None:
    """Render an image cleanly across Streamlit versions."""
    if not path.exists():
        st.warning(f"Visualisasi tidak ditemukan: `{path.name}`")
        return
    params = inspect.signature(st.image).parameters
    kwargs: Dict[str, Any] = {"caption": caption}
    if "width" in params:
        kwargs["width"] = "stretch"
    if "alt" in params:
        kwargs["alt"] = caption
    st.image(str(path), **kwargs)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _parse_preset_to_values(
    preset: Dict[str, Any], schema: Dict[str, Any]
) -> Dict[str, Any]:
    bounds = schema["numeric_bounds"]
    s_bp, d_bp = str(preset["Blood Pressure"]).split("/")
    bmi = preset["BMI Category"]
    if bmi == "Normal Weight":
        bmi = "Normal"

    return {
        "Gender": preset["Gender"],
        "Age": int(_clamp(preset["Age"], bounds["Age"]["min"], bounds["Age"]["max"])),
        "Occupation": preset["Occupation"],
        "Sleep Duration": round(
            float(
                _clamp(
                    preset["Sleep Duration"],
                    bounds["Sleep Duration"]["min"],
                    bounds["Sleep Duration"]["max"],
                )
            ),
            1,
        ),
        "Quality of Sleep": int(
            _clamp(
                preset["Quality of Sleep"],
                bounds["Quality of Sleep"]["min"],
                bounds["Quality of Sleep"]["max"],
            )
        ),
        "Physical Activity Level": int(
            _clamp(
                preset["Physical Activity Level"],
                bounds["Physical Activity Level"]["min"],
                bounds["Physical Activity Level"]["max"],
            )
        ),
        "Stress Level": int(
            _clamp(
                preset["Stress Level"],
                bounds["Stress Level"]["min"],
                bounds["Stress Level"]["max"],
            )
        ),
        "BMI Category": bmi,
        "Systolic_BP": int(
            _clamp(
                float(s_bp),
                bounds["Systolic_BP"]["min"],
                bounds["Systolic_BP"]["max"],
            )
        ),
        "Diastolic_BP": int(
            _clamp(
                float(d_bp),
                bounds["Diastolic_BP"]["min"],
                bounds["Diastolic_BP"]["max"],
            )
        ),
        "Heart Rate": int(
            _clamp(
                preset["Heart Rate"],
                bounds["Heart Rate"]["min"],
                bounds["Heart Rate"]["max"],
            )
        ),
        "Daily Steps": int(
            _clamp(
                preset["Daily Steps"],
                bounds["Daily Steps"]["min"],
                bounds["Daily Steps"]["max"],
            )
        ),
    }


def init_session_state(schema: Dict[str, Any]) -> None:
    if "initialized" in st.session_state:
        return

    default_preset = DEMO_PATIENTS[0]
    initial_values = _parse_preset_to_values(default_preset, schema)
    for field, key in FIELD_KEYS.items():
        st.session_state[key] = initial_values[field]
    st.session_state["active_preset_name"] = default_preset["case_name"]
    st.session_state["initialized"] = True


def apply_preset(preset_index: int) -> None:
    schema = load_schema()
    preset = DEMO_PATIENTS[preset_index]
    values = _parse_preset_to_values(preset, schema)
    for field, key in FIELD_KEYS.items():
        st.session_state[key] = values[field]
    st.session_state["active_preset_name"] = preset["case_name"]


def reset_to_median() -> None:
    schema = load_schema()
    bounds = schema["numeric_bounds"]
    cat_opts = schema["categorical_options"]
    st.session_state[FIELD_KEYS["Gender"]] = cat_opts["Gender"][0]
    st.session_state[FIELD_KEYS["Occupation"]] = cat_opts["Occupation"][0]
    st.session_state[FIELD_KEYS["BMI Category"]] = (
        "Normal" if "Normal" in cat_opts["BMI Category"] else cat_opts["BMI Category"][0]
    )
    st.session_state[FIELD_KEYS["Age"]] = int(round(bounds["Age"]["default"]))
    st.session_state[FIELD_KEYS["Sleep Duration"]] = round(
        float(bounds["Sleep Duration"]["default"]), 1
    )
    st.session_state[FIELD_KEYS["Quality of Sleep"]] = int(
        round(bounds["Quality of Sleep"]["default"])
    )
    st.session_state[FIELD_KEYS["Physical Activity Level"]] = int(
        round(bounds["Physical Activity Level"]["default"])
    )
    st.session_state[FIELD_KEYS["Stress Level"]] = int(
        round(bounds["Stress Level"]["default"])
    )
    st.session_state[FIELD_KEYS["Systolic_BP"]] = int(
        round(bounds["Systolic_BP"]["default"])
    )
    st.session_state[FIELD_KEYS["Diastolic_BP"]] = int(
        round(bounds["Diastolic_BP"]["default"])
    )
    st.session_state[FIELD_KEYS["Heart Rate"]] = int(
        round(bounds["Heart Rate"]["default"])
    )
    st.session_state[FIELD_KEYS["Daily Steps"]] = int(
        round(bounds["Daily Steps"]["default"])
    )
    st.session_state["active_preset_name"] = "Custom / Median Baseline"


def collect_patient_profile() -> Dict[str, Any]:
    return {field: st.session_state[key] for field, key in FIELD_KEYS.items()}


def analyze_risk_factors(profile: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    """Return categorized (high_risk, watch_list, protective) clinical indicators."""
    high_risk: List[str] = []
    watch_list: List[str] = []
    protective: List[str] = []

    s_bp = profile["Systolic_BP"]
    d_bp = profile["Diastolic_BP"]
    if s_bp >= 140 or d_bp >= 90:
        high_risk.append(f"BP TINGGI ({s_bp}/{d_bp} mmHg)")
    elif s_bp >= 130 or d_bp >= 85:
        watch_list.append(f"BP MENINGKAT ({s_bp}/{d_bp} mmHg)")
    else:
        protective.append(f"BP NORMAL ({s_bp}/{d_bp} mmHg)")

    bmi = profile["BMI Category"]
    if bmi == "Obese":
        high_risk.append("BMI OBESE (RISIKO SLEEP APNEA)")
    elif bmi == "Overweight":
        watch_list.append("BMI OVERWEIGHT")
    else:
        protective.append("BMI NORMAL")

    sleep_dur = profile["Sleep Duration"]
    if sleep_dur < 6.5:
        high_risk.append(f"DURASI TIDUR SINGKAT ({sleep_dur:.1f} JAM)")
    elif sleep_dur < 7.0:
        watch_list.append(f"DURASI TIDUR SUB-IDEAL ({sleep_dur:.1f} JAM)")
    else:
        protective.append(f"DURASI TIDUR MEMADAI ({sleep_dur:.1f} JAM)")

    quality = profile["Quality of Sleep"]
    if quality <= 5:
        high_risk.append(f"KUALITAS TIDUR RENDAH ({quality}/10)")
    elif quality == 6:
        watch_list.append(f"KUALITAS TIDUR MODERAT ({quality}/10)")
    else:
        protective.append(f"KUALITAS TIDUR BAIK ({quality}/10)")

    stress = profile["Stress Level"]
    if stress >= 7:
        high_risk.append(f"STRES TINGGI ({stress}/10)")
    elif stress >= 5:
        watch_list.append(f"STRES SEDANG ({stress}/10)")
    else:
        protective.append(f"STRES TERKENDALI ({stress}/10)")

    hr = profile["Heart Rate"]
    if hr >= 80:
        watch_list.append(f"HEART RATE TINGGI ({hr} BPM)")
    elif hr <= 72:
        protective.append(f"HEART RATE STABIL ({hr} BPM)")

    steps = profile["Daily Steps"]
    activity = profile["Physical Activity Level"]
    if steps < 5000 or activity < 40:
        watch_list.append(f"AKTIVITAS RENDAH ({steps:,} STEPS)")
    elif steps >= 7500 and activity >= 60:
        protective.append(f"AKTIVITAS AKTIF ({steps:,} STEPS)")

    return high_risk, watch_list, protective


@st.dialog("SYSTEM_MANUAL.TXT // CLINICAL PROTOCOL")
def show_system_manual() -> None:
    st.html(
        '<div class="retro-note">'
        "<strong>SLEEP_OS CLINICAL SCREENING PROTOCOL v2.4</strong><br/>"
        "Aplikasi ini menjalankan model <strong>Random Forest (Tuned Pipeline)</strong> untuk skrining awal "
        '3 kelas gangguan tidur: <span class="acid-mark">NONE</span>, '
        '<span class="acid-mark">INSOMNIA</span>, dan <span class="acid-mark">SLEEP APNEA</span>.'
        "</div>"
    )
    st.markdown(
        """
- **Dataset**: 374 sampel profil tidur, gaya hidup, & pengukuran fisiologis.
- **Validasi**: Stratified Split 80:20, 5-Fold & Repeated 5×5 CV, Leakage-Free `ColumnTransformer`.
- **Audit Ketahanan**: Dilengkapi uji *Duplicate Profile Sensitivity* (374 vs 132 profil unik) & *Feature Ablation Study*.
- **Batasan Klinis**: Alat bantu skrining berbasis data, **bukan** pengganti diagnosis dokter atau Polisomnografi (PSG).
"""
    )
    if st.button("CLOSE WINDOW [×]", type="primary", width="stretch"):
        st.rerun()


def render_top_os_bar() -> None:
    bar_col, btn_col = st.columns([5.2, 1.1], vertical_alignment="center")
    with bar_col:
        st.html(
            '<div class="os-desktop-bar">'
            f'<div class="os-desktop-left">{SVG_WIREFRAME_GLOBE}'
            "<span>SLEEP_OS // v2.4</span>"
            '<span class="os-pill os-pill-ink">KERNEL: RF_TUNED</span>'
            "</div>"
            '<div class="os-desktop-right">'
            '<span class="os-pill">ACC: 93.33%</span>'
            '<span class="os-pill">F1: 0.9009</span>'
            '<span class="os-pill os-pill-acid">● STATUS: ONLINE</span>'
            "</div>"
            "</div>"
        )
    with btn_col:
        if st.button("MANUAL [?]", key="open_manual_btn", width="stretch"):
            show_system_manual()


def render_hero_window() -> None:
    hero_titlebar = _window_titlebar_html(
        r"C:\CLINICAL\SLEEP_DISORDER_CLASSIFIER.EXE",
        tag="ACTIVE",
        embedded=False,
    )
    st.html(
        '<div class="os-window">'
        f"{hero_titlebar}"
        '<div class="os-window-body">'
        '<div class="hero-grid">'
        "<div>"
        '<div class="hero-kicker"><span>SYS // CLINICAL DECISION SUPPORT PROTOTYPE</span></div>'
        '<h1 class="hero-display-title">SLEEP DISORDER CLASSIFIER</h1>'
        '<p class="hero-subcopy">'
        "Asisten skrining awal multi-kelas untuk deteksi risiko "
        '<span class="acid-mark">NONE</span>, '
        '<span class="acid-mark">INSOMNIA</span>, dan '
        '<span class="acid-mark">SLEEP APNEA</span> '
        "berbasis parameter fisiologis, demografi, dan kebiasaan tidur."
        "</p>"
        "</div>"
        '<div class="hero-right-cluster">'
        f"{SVG_STARBURST_BETA}"
        '<div style="display:flex; align-items:center; gap:0.35rem; font-size:0.72rem; font-weight:700;">'
        f"{SVG_PIXEL_CURSOR}"
        "<span>READY_INPUT</span>"
        "</div>"
        "</div>"
        "</div>"
        "</div>"
        "</div>"
    )


def render_screening_tab(schema: Dict[str, Any]) -> None:
    bounds = schema["numeric_bounds"]
    cat_opts = schema["categorical_options"]

    # Preset Bar Window
    with st.container(border=True, key="win_presets"):
        st.html(_window_titlebar_html("QUICK_PATIENT_PRESETS.BAT", tag="5 SCENARIOS"))
        active_name = st.session_state.get("active_preset_name", "Custom Input")
        st.html(
            '<div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem; font-size:0.8rem;">'
            "<span>Pilih profil skenario pasien untuk mengisi seluruh parameter secara otomatis:</span>"
            f'<span class="os-pill os-pill-acid">ACTIVE: {active_name}</span>'
            "</div>"
        )

        preset_cols = st.columns(len(DEMO_PATIENTS), gap="small")
        for idx, (col, patient) in enumerate(zip(preset_cols, DEMO_PATIENTS)):
            short_label = (
                PRESET_SHORT_LABELS[idx]
                if idx < len(PRESET_SHORT_LABELS)
                else f"0{idx + 1} // Preset"
            )
            with col:
                st.button(
                    short_label,
                    key=f"preset_btn_{idx}",
                    help=patient["case_name"],
                    on_click=apply_preset,
                    args=(idx,),
                    width="stretch",
                )

    # Main 2-Column Workspace Grid
    form_col, result_col = st.columns([1.12, 0.98], gap="medium")

    with form_col:
        with st.container(border=True, key="win_patient_form"):
            st.html(_window_titlebar_html("PATIENT_SCREENING_FORM.DAT", tag="INPUT"))

            # 1. Demografi
            st.html(
                '<div class="retro-section-head retro-section-head-first">'
                "<span>01 // DEMOGRAFI</span><span>[3 FIELDS]</span></div>"
            )
            d1, d2, d3 = st.columns(3)
            with d1:
                st.selectbox(
                    "Gender",
                    options=cat_opts["Gender"],
                    key=FIELD_KEYS["Gender"],
                )
            with d2:
                st.slider(
                    "Age (tahun)",
                    min_value=int(bounds["Age"]["min"]),
                    max_value=int(bounds["Age"]["max"]),
                    step=1,
                    key=FIELD_KEYS["Age"],
                )
            with d3:
                st.selectbox(
                    "Occupation",
                    options=cat_opts["Occupation"],
                    key=FIELD_KEYS["Occupation"],
                )

            # 2. Kebiasaan Tidur & Gaya Hidup
            st.html(
                '<div class="retro-section-head">'
                "<span>02 // KEBIASAAN TIDUR &amp; GAYA HIDUP</span><span>[5 FIELDS]</span></div>"
            )
            l1, l2 = st.columns(2)
            with l1:
                sleep_val = st.slider(
                    "Sleep Duration (jam/malam)",
                    min_value=float(bounds["Sleep Duration"]["min"]),
                    max_value=float(bounds["Sleep Duration"]["max"]),
                    step=0.1,
                    format="%.1f jam",
                    key=FIELD_KEYS["Sleep Duration"],
                )
                sleep_hours = int(sleep_val)
                sleep_minutes = int(round((sleep_val - sleep_hours) * 60))
                if sleep_minutes == 60:
                    sleep_hours += 1
                    sleep_minutes = 0
                st.caption(f"KONVERSI: {sleep_hours} JAM {sleep_minutes} MENIT")

                st.slider(
                    "Physical Activity Level (menit/hari)",
                    min_value=int(bounds["Physical Activity Level"]["min"]),
                    max_value=int(bounds["Physical Activity Level"]["max"]),
                    step=5,
                    key=FIELD_KEYS["Physical Activity Level"],
                )
            with l2:
                st.slider(
                    "Quality of Sleep (skala 1–10)",
                    min_value=int(bounds["Quality of Sleep"]["min"]),
                    max_value=int(bounds["Quality of Sleep"]["max"]),
                    step=1,
                    key=FIELD_KEYS["Quality of Sleep"],
                )
                st.slider(
                    "Stress Level (skala 1–10)",
                    min_value=int(bounds["Stress Level"]["min"]),
                    max_value=int(bounds["Stress Level"]["max"]),
                    step=1,
                    key=FIELD_KEYS["Stress Level"],
                )

            st.slider(
                "Daily Steps (langkah/hari)",
                min_value=int(bounds["Daily Steps"]["min"]),
                max_value=int(bounds["Daily Steps"]["max"]),
                step=100,
                key=FIELD_KEYS["Daily Steps"],
            )

            # 3. Pengukuran Fisiologis
            st.html(
                '<div class="retro-section-head">'
                "<span>03 // PENGUKURAN FISIOLOGIS</span><span>[4 FIELDS]</span></div>"
            )
            p1, p2 = st.columns(2)
            with p1:
                st.selectbox(
                    "BMI Category",
                    options=cat_opts["BMI Category"],
                    key=FIELD_KEYS["BMI Category"],
                )
                st.slider(
                    "Systolic BP (mmHg)",
                    min_value=int(bounds["Systolic_BP"]["min"]),
                    max_value=int(bounds["Systolic_BP"]["max"]),
                    step=1,
                    key=FIELD_KEYS["Systolic_BP"],
                )
            with p2:
                st.slider(
                    "Heart Rate (bpm)",
                    min_value=int(bounds["Heart Rate"]["min"]),
                    max_value=int(bounds["Heart Rate"]["max"]),
                    step=1,
                    key=FIELD_KEYS["Heart Rate"],
                )
                st.slider(
                    "Diastolic BP (mmHg)",
                    min_value=int(bounds["Diastolic_BP"]["min"]),
                    max_value=int(bounds["Diastolic_BP"]["max"]),
                    step=1,
                    key=FIELD_KEYS["Diastolic_BP"],
                )

            b1, b2 = st.columns([2, 1], gap="small")
            with b1:
                st.button(
                    "RUN SCREENING ASSESSMENT  →",
                    type="primary",
                    width="stretch",
                )
            with b2:
                st.button(
                    "RESET MEDIAN",
                    on_click=reset_to_median,
                    width="stretch",
                )

    with result_col:
        with st.container(border=True, key="win_screening_result"):
            st.html(_window_titlebar_html("SCREENING_OUTPUT.LOG", tag="LIVE"))
            profile = collect_patient_profile()

            try:
                prediction = predict_patient(profile)
            except Exception as exc:
                st.error(f"Gagal menjalankan inferensi model: {exc}")
                return

            pred_class = prediction["predicted_class"]
            probs = prediction["probabilities_pct"]
            confidence = probs.get(pred_class, 0.0)

            card_meta = {
                "None": (
                    "status-none",
                    "LOW RISK // STABLE",
                    "NO SLEEP DISORDER DETECTED",
                    "Profil saat ini menunjukkan indikasi pola tidur dan parameter fisiologis yang relatif stabil.",
                ),
                "Insomnia": (
                    "status-risk",
                    "ELEVATED RISK // INSOMNIA",
                    "ELEVATED RISK: INSOMNIA",
                    "Profil menunjukkan pola yang konsisten dengan risiko gangguan memulai atau mempertahankan tidur.",
                ),
                "Sleep Apnea": (
                    "status-critical",
                    "HIGH ALERT // SLEEP APNEA",
                    "ELEVATED RISK: SLEEP APNEA",
                    "Profil menunjukkan indikasi risiko gangguan pernapasan saat tidur; disarankan evaluasi klinis lanjutan.",
                ),
            }
            status_cls, status_badge, headline, summary_text = card_meta.get(
                pred_class,
                ("status-none", "SCREENING RESULT", pred_class.upper(), "Hasil klasifikasi skrining awal."),
            )

            st.html(
                '<div class="result-panel">'
                '<div class="result-panel-top">'
                "<span>PREDICTED SCREENING CLASS</span>"
                f'<span class="result-status-tag {status_cls}">{status_badge}</span>'
                "</div>"
                '<div class="result-panel-body">'
                f'<div class="result-headline">{headline}</div>'
                '<div class="result-metrics-strip">'
                '<div class="result-metric-cell">'
                '<div class="result-metric-k">CONFIDENCE</div>'
                f'<div class="result-metric-v">{confidence:.2f}%</div>'
                "</div>"
                '<div class="result-metric-cell">'
                '<div class="result-metric-k">BLOOD PRESSURE</div>'
                f'<div class="result-metric-v">{profile["Systolic_BP"]}/{profile["Diastolic_BP"]} mmHg</div>'
                "</div>"
                '<div class="result-metric-cell">'
                '<div class="result-metric-k">BMI CATEGORY</div>'
                f'<div class="result-metric-v">{profile["BMI Category"]}</div>'
                "</div>"
                "</div>"
                f'<p class="result-summary">{summary_text}</p>'
                "</div>"
                "</div>"
            )

            # Probability Distribution Bars
            st.html(
                '<div class="retro-section-head">'
                "<span>CLASS PROBABILITY DISTRIBUTION</span><span>[3 CLASSES]</span></div>"
            )
            prob_blocks_html = ""
            for cls_name in schema["target_classes"]:
                pct = float(probs.get(cls_name, 0.0))
                clamped_pct = min(max(pct, 0.0), 100.0)
                if cls_name == pred_class:
                    fill_cls = "prob-fill-acid" if cls_name != "None" else "prob-fill-primary"
                    marker = " ◄ TOP"
                else:
                    fill_cls = "prob-fill-muted"
                    marker = ""

                prob_blocks_html += (
                    '<div class="prob-block">'
                    '<div class="prob-row-top">'
                    f"<span>{cls_name}{marker}</span>"
                    f"<span>{pct:.2f}%</span>"
                    "</div>"
                    '<div class="prob-track">'
                    f'<div class="{fill_cls}" style="width:{clamped_pct:.2f}%;"></div>'
                    "</div>"
                    "</div>"
                )
            st.html(prob_blocks_html)

            # Key Clinical Indicators
            high_risk, watch_list, protective = analyze_risk_factors(profile)
            st.html(
                '<div class="retro-section-head">'
                "<span>KEY CLINICAL INDICATORS</span><span>[RULE AUDIT]</span></div>"
            )
            chips_html = '<div class="chip-wrap">'
            for item in high_risk:
                chips_html += f'<span class="retro-chip retro-chip-risk">[!] {item}</span>'
            for item in watch_list:
                chips_html += f'<span class="retro-chip retro-chip-watch">[▲] {item}</span>'
            for item in protective:
                chips_html += f'<span class="retro-chip retro-chip-good">[✓] {item}</span>'
            chips_html += "</div>"
            st.html(chips_html)

            # Stacked-Windows Medical Disclaimer Notification
            st.html(
                '<div class="stacked-notice-wrap">'
                '<div class="stacked-notice">'
                '<div class="stacked-notice-bar">'
                "<span>⚠ ALERT_DISCLAIMER.MSG</span>"
                "<span>[NOTICE // 01]</span>"
                "</div>"
                '<div class="stacked-notice-body">'
                "<strong>MEDICAL DISCLAIMER:</strong> Sistem ini merupakan alat "
                "<em>skrining awal berbasis data</em> untuk membantu mengidentifikasi potensi "
                "risiko gangguan tidur secara cepat. Hasil prediksi "
                '<span class="acid-mark">BUKAN DIAGNOSIS MEDIS</span> dan tidak menggantikan '
                "konsultasi dokter atau pemeriksaan klinis standar seperti Polisomnografi (PSG)."
                "</div>"
                "</div>"
                "</div>"
            )


def render_insights_tab() -> None:
    metrics_df = load_csv(OUTPUTS_DIR / "metrics_summary.csv")
    dedup_df = load_csv(OUTPUTS_DIR / "dedup_sensitivity.csv")
    ablation_df = load_csv(OUTPUTS_DIR / "ablation_study.csv")

    # Benchmark Window
    with st.container(border=True, key="win_benchmark"):
        st.html(_window_titlebar_html("BENCHMARK_SUMMARY.CSV", tag="TUNED PIPELINE"))
        if metrics_df is not None and not metrics_df.empty:
            best_acc_row = metrics_df.loc[metrics_df["Test Accuracy"].idxmax()]
            best_f1_row = metrics_df.loc[metrics_df["Macro F1"].idxmax()]
            best_auc_row = metrics_df.loc[metrics_df["ROC-AUC (OvR)"].idxmax()]
            best_rep_row = metrics_df.loc[metrics_df["Rep-CV Accuracy Mean"].idxmax()]

            k1, k2, k3, k4 = st.columns(4, gap="small")
            kpi_items = [
                (k1, "BEST TEST ACCURACY", f"{best_acc_row['Test Accuracy'] * 100:.2f}%", best_acc_row["Model"]),
                (k2, "BEST MACRO F1", f"{best_f1_row['Macro F1']:.4f}", best_f1_row["Model"]),
                (k3, "BEST ROC-AUC (OVR)", f"{best_auc_row['ROC-AUC (OvR)']:.4f}", best_auc_row["Model"]),
                (k4, "BEST REPEATED CV (5×5)", f"{best_rep_row['Rep-CV Accuracy Mean'] * 100:.2f}%", best_rep_row["Model"]),
            ]
            for col, label, val, model_name in kpi_items:
                with col:
                    st.html(
                        '<div class="kpi-card">'
                        f'<div class="kpi-label">{label}</div>'
                        f'<div class="kpi-value">{val}</div>'
                        f'<span class="kpi-model">{model_name}</span>'
                        "</div>"
                    )

            try:
                table_data = metrics_df.style.format(
                    {
                        "CV Accuracy Mean": "{:.4f}",
                        "CV Accuracy Std": "{:.4f}",
                        "Rep-CV Accuracy Mean": "{:.4f}",
                        "Rep-CV Accuracy Std": "{:.4f}",
                        "Test Accuracy": "{:.4f}",
                        "Macro Precision": "{:.4f}",
                        "Macro Recall": "{:.4f}",
                        "Macro F1": "{:.4f}",
                        "Weighted F1": "{:.4f}",
                        "ROC-AUC (OvR)": "{:.4f}",
                    }
                ).highlight_max(
                    subset=[
                        "CV Accuracy Mean",
                        "Rep-CV Accuracy Mean",
                        "Test Accuracy",
                        "Macro F1",
                        "ROC-AUC (OvR)",
                    ],
                    color="#D4FF00",
                )
            except (AttributeError, ImportError):
                table_data = metrics_df.round(4)

            st.dataframe(
                table_data,
                hide_index=True,
                width="stretch",
            )
        else:
            st.warning("File `outputs/metrics_summary.csv` tidak ditemukan.")

    # 1. Pipeline Flowchart Window
    with st.container(border=True, key="win_pipeline"):
        st.html(_window_titlebar_html("01_PIPELINE_ARCHITECTURE.SYS", tag="LEAKAGE-FREE"))
        st.html(
            '<div class="retro-note">'
            "Alur sistem dirancang bebas kebocoran data (<em>leakage-free</em>): pembersihan label <code>None</code>, "
            "normalisasi <code>BMI Category</code>, pemecahan <code>Blood Pressure</code> menjadi sistolik &amp; diastolik, "
            "stratified split 80:20, transformasi fitur dalam <code>ColumnTransformer</code>, hingga pembandingan 5 model "
            "(4 model klasik + 1 pembanding neural network MLP) dengan hyperparameter tuning <code>GridSearchCV</code>."
            "</div>"
        )
        render_image(
            OUTPUTS_DIR / "pipeline_flowchart.png",
            "Arsitektur pipeline preprocessing, training, validasi, dan inferensi web.",
        )

    # 2. Model Comparison & Confusion Matrices
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, key="win_model_cmp"):
            st.html(_window_titlebar_html("02A_MODEL_COMPARISON.PNG", tag="5 MODELS"))
            st.html(
                '<div class="retro-note">'
                '<strong>Random Forest</strong> meraih Test Accuracy tertinggi (<span class="acid-mark">93.33%</span>) '
                "dan Macro F1 tertinggi (<code>0.9009</code>), sehingga dipilih sebagai model inferensi aktif. "
                "<strong>SVM (RBF)</strong> meraih ROC-AUC tertinggi (<code>0.9560</code>), sedangkan "
                "<strong>Logistic Regression</strong> paling stabil pada Repeated Stratified CV 5×5 (<code>91.37%</code>)."
                "</div>"
            )
            render_image(
                OUTPUTS_DIR / "model_comparison.png",
                "Perbandingan akurasi CV, Test Accuracy, Macro F1, dan ROC-AUC pada 5 model.",
            )

    with c2:
        with st.container(border=True, key="win_conf_mat"):
            st.html(_window_titlebar_html("02B_CONFUSION_MATRICES.PNG", tag="TEST SET"))
            st.html(
                '<div class="retro-note">'
                "Matriks konfusi memperlihatkan kemampuan skrining yang sangat bersih terhadap kelas sehat "
                "(<code>None</code>), dengan mayoritas kesalahan minor terjadi pada batas tumpang tindih antara "
                "<code>Insomnia</code> dan <code>Sleep Apnea</code> yang sama-sama memiliki durasi tidur pendek "
                "dan tekanan darah tinggi."
                "</div>"
            )
            render_image(
                OUTPUTS_DIR / "confusion_matrices.png",
                "Confusion Matrix pada test set (20% stratified split) untuk seluruh model.",
            )

    # 3. Feature Importance
    with st.container(border=True, key="win_feat_imp"):
        st.html(_window_titlebar_html("03_FEATURE_IMPORTANCE.PNG", tag="INTERPRETABILITY"))
        st.html(
            '<div class="retro-note">'
            "Indikator fisiologis seperti <strong>Blood Pressure (Systolic &amp; Diastolic)</strong> dan "
            "<strong>BMI Category</strong>, bersama <strong>Sleep Duration</strong> serta faktor pekerjaan "
            "(<code>Occupation</code>), menjadi kontributor utama keputusan model — sejalan dengan literatur klinis "
            "gangguan tidur modern."
            "</div>"
        )
        render_image(
            OUTPUTS_DIR / "feature_importance.png",
            "Peringkat kontribusi fitur pada model Random Forest.",
        )

    # 4. Duplicate Sensitivity & Ablation Study
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        with st.container(border=True, key="win_dedup"):
            st.html(_window_titlebar_html("04A_DEDUP_SENSITIVITY.LOG", tag="374 VS 132"))
            st.html(
                '<div class="retro-note">'
                "Dataset publik berisi 374 baris dengan 132 profil fitur unik. Saat profil duplikat dihapus, "
                "model linear/margin (<strong>Logistic Regression 71.88%</strong>, <strong>SVM 70.31%</strong>) "
                "menunjukkan daya generalisasi lebih tangguh dibandingkan model berbasis pohon "
                "(<strong>RF/GB ~61.4%</strong>)."
                "</div>"
            )
            render_image(
                OUTPUTS_DIR / "dedup_sensitivity.png",
                "Perbandingan 5-Fold CV Accuracy pada dataset penuh (374) vs profil unik (132).",
            )
            if dedup_df is not None:
                with st.expander("LIHAT TABEL DETAIL AUDIT DUPLIKAT"):
                    st.dataframe(dedup_df, hide_index=True, width="stretch")

    with r2:
        with st.container(border=True, key="win_ablation"):
            st.html(_window_titlebar_html("04B_FEATURE_ABLATION.LOG", tag="ROBUSTNESS"))
            st.html(
                '<div class="retro-note">'
                "Studi ablasi menguji dampak penghapusan kelompok fitur terhadap akurasi 5-Fold CV Random Forest. "
                "Akurasi tetap stabil di kisaran <code>90.9%–92.0%</code>, menandakan adanya sinyal yang saling "
                "melengkapi antar indikator fisiologis dan gaya hidup."
                "</div>"
            )
            render_image(
                OUTPUTS_DIR / "ablation_study.png",
                "Dampak penghapusan kelompok fitur terhadap 5-Fold CV Accuracy.",
            )
            if ablation_df is not None:
                with st.expander("LIHAT TABEL DETAIL STUDI ABLASI"):
                    st.dataframe(ablation_df, hide_index=True, width="stretch")

    # Optional EDA Expander
    eda_dist = OUTPUTS_DIR / "eda_class_and_features.png"
    eda_corr = OUTPUTS_DIR / "eda_correlation_heatmap.png"
    if eda_dist.exists() or eda_corr.exists():
        with st.expander("05 // EXPLORATORY DATA ANALYSIS (DISTRIBUSI & KORELASI)"):
            e1, e2 = st.columns(2, gap="medium")
            with e1:
                if eda_dist.exists():
                    render_image(
                        eda_dist,
                        "Distribusi kelas target dan fitur utama pada dataset.",
                    )
            with e2:
                if eda_corr.exists():
                    render_image(
                        eda_corr,
                        "Matriks korelasi antar fitur numerik.",
                    )


def render_retro_footer() -> None:
    st.html(
        '<div class="os-footer">'
        f'<div style="display:flex; align-items:center; gap:0.85rem;">{SVG_WIREFRAME_GLOBE}'
        '<div class="os-footer-meta">'
        "<div><strong>SLEEP_OS // CLINICAL SCREENING WORKSTATION</strong></div>"
        "<div>DATASET: 374 RECORDS &nbsp;|&nbsp; ACTIVE ENGINE: RANDOM FOREST &nbsp;|&nbsp; MODE: MONOCHROME_BRUTAL</div>"
        "</div>"
        "</div>"
        '<div class="os-barcode-box">'
        f"{SVG_BARCODE}"
        '<div class="os-barcode-serial">SN-2026-SLP-00374-RF93</div>'
        "</div>"
        "</div>"
    )


def main() -> None:
    schema = load_schema()
    init_session_state(schema)

    render_top_os_bar()
    render_hero_window()

    tab1, tab2 = st.tabs(
        ["01 // SCREENING_SIMULATOR.EXE", "02 // MODEL_INSIGHTS.LOG"]
    )
    with tab1:
        render_screening_tab(schema)
    with tab2:
        render_insights_tab()

    render_retro_footer()


if __name__ == "__main__":
    main()
