"""Shared visual system for the Lucid Path Advisory demo suite."""
from __future__ import annotations

import streamlit as st

from .brand import NAVY, PRIMARY

# Tokens used by page-level CSS as well as this module.
TEAL = PRIMARY
INK = NAVY
MUTED = "#4B5563"
LINE = "#D5E5E5"
SURFACE = "#F3F7F7"
RADIUS = "8px"

BASE_CSS = f"""
<style>
    .block-container {{
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }}
    h1, h2, h3, h4 {{
        color: {INK};
        font-weight: 650;
        letter-spacing: -0.015em;
    }}
    h1 {{ font-size: 1.55rem !important; line-height: 1.25 !important; }}
    h2 {{ font-size: 1.2rem !important; }}
    h3 {{ font-size: 1.05rem !important; }}
    [data-testid="stCaption"],
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] a {{
        color: #374151 !important;
        opacity: 1 !important;
    }}
    div[data-testid="stSidebar"] {{
        background: {SURFACE};
        border-right: 1px solid {LINE};
    }}
    div[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}
    .lp-kicker {{
        color: {TEAL};
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0 0 0.2rem 0;
    }}
    .lp-title {{
        color: {INK};
        font-size: 1.55rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        line-height: 1.25;
        margin: 0;
    }}
    .lp-sub {{
        color: {MUTED};
        font-size: 0.95rem;
        line-height: 1.45;
        margin: 0.35rem 0 0 0;
        max-width: 46rem;
    }}
    .lp-header {{
        margin: 0 0 1rem 0;
        padding: 0 0 0.85rem 0;
        border-bottom: 1px solid {LINE};
    }}
    .lp-status {{
        display: inline-block;
        margin-top: 0.55rem;
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        background: {SURFACE};
        color: {INK};
        border: 1px solid {LINE};
    }}
    .lp-status.warn {{
        background: #FFF6E8;
        color: #8A4B08;
        border-color: #F0D7B0;
    }}
    .lp-metric {{
        background: #fff;
        border: 1px solid {LINE};
        border-radius: {RADIUS};
        padding: 0.7rem 0.85rem;
        min-height: 4.6rem;
    }}
    .lp-metric .lbl {{
        font-size: 0.8rem;
        color: {MUTED};
        font-weight: 500;
        margin: 0;
    }}
    .lp-metric .val {{
        font-size: 1.4rem;
        font-weight: 650;
        color: {INK};
        line-height: 1.25;
        margin-top: 0.15rem;
        font-variant-numeric: tabular-nums;
    }}
    .lp-metric .sub {{
        font-size: 0.78rem;
        color: {MUTED};
        margin-top: 0.15rem;
        line-height: 1.3;
    }}
    .lp-metric .up {{ color: #0B6B46; font-weight: 600; }}
    .lp-metric .down {{ color: #B42318; font-weight: 600; }}
    .lp-metric .flat {{ color: {MUTED}; font-weight: 600; }}
    .lp-note {{
        background: {SURFACE};
        border-left: 3px solid {TEAL};
        padding: 0.55rem 0.8rem;
        border-radius: 0 6px 6px 0;
        font-size: 0.9rem;
        color: {INK};
        margin: 0.35rem 0 0.9rem 0;
    }}
    .lp-quote {{
        border-left: 3px solid {TEAL};
        padding: 0.1rem 0.7rem;
        margin: 0.4rem 0;
        color: #374151;
    }}
    .lp-meta {{ color: {MUTED}; font-size: 0.78rem; }}
    .lp-tag {{
        display: inline-block;
        padding: 0.1rem 0.45rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 650;
    }}
    .lp-tag.high {{ background: #FDE2E7; color: #9B1C33; }}
    .lp-tag.med {{ background: #FFF3D6; color: #8A5A00; }}
    .lp-tag.low {{ background: #E3F4EC; color: #14633F; }}
    .lp-foot {{
        color: {MUTED};
        font-size: 0.78rem;
        margin-top: 1.25rem;
    }}
    .stButton button:focus-visible,
    .stDownloadButton button:focus-visible,
    a:focus-visible {{
        outline: 2px solid {TEAL};
        outline-offset: 2px;
    }}
    @media (max-width: 768px) {{
        .block-container {{ padding-top: 0.85rem; padding-left: 1rem; padding-right: 1rem; }}
        .lp-title {{ font-size: 1.3rem; }}
        .lp-metric .val {{ font-size: 1.2rem; }}
    }}
</style>
"""


def inject() -> None:
    st.markdown(BASE_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", status: str = "", status_warn: bool = False) -> None:
    status_html = ""
    if status:
        cls = "lp-status warn" if status_warn else "lp-status"
        status_html = f'<div class="{cls}">{status}</div>'
    sub_html = f'<p class="lp-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div class="lp-header"><h1 class="lp-title">{title}</h1>{sub_html}{status_html}</div>',
        unsafe_allow_html=True,
    )


def metric(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="lp-metric"><div class="lbl">{label}</div><div class="val">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<div class="lp-note">{text}</div>', unsafe_allow_html=True)
