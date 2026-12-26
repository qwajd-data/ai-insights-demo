"""Landing page (rendered by views/home.py)."""
from __future__ import annotations

import streamlit as st

from .brand import BRAND, EMAIL, LINKEDIN_URL, MAILTO, NAVY, PORTFOLIO_URL, PRIMARY, TAGLINE
from .styles import inject

CSS = f"""
<style>
.lp-home-brand {{
    background: {NAVY};
    color: #fff;
    border-radius: 8px;
    padding: 1.35rem 1.5rem 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
}}
.lp-home-brand .b {{
    font-size: 1.7rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0;
    color: #fff;
}}
.lp-home-brand .t {{
    font-size: 0.95rem;
    color: #C9E4E1;
    font-weight: 600;
    margin: 0.3rem 0 0.7rem 0;
}}
.lp-home-brand p {{
    color: #E6EEF2;
    font-size: 0.95rem;
    max-width: 42rem;
    margin: 0;
    line-height: 1.45;
}}
.lp-card h3 {{ margin: 0 0 0.35rem 0; font-size: 1.05rem; color: {NAVY}; font-weight: 650; }}
.lp-card p {{ color: #4B5563; font-size: 0.9rem; margin: 0 0 0.4rem 0; line-height: 1.45; }}
.lp-btn {{
    display: inline-block;
    background: {PRIMARY};
    color: #fff !important;
    text-decoration: none !important;
    padding: 0.5rem 1rem;
    border-radius: 8px;
    font-weight: 600;
    margin: 0 0.5rem 0.5rem 0;
}}
.lp-btn:hover {{ background: #0B5555; }}
.lp-btn.alt {{ background: #fff; color: {PRIMARY} !important; border: 1.5px solid {PRIMARY}; }}
.lp-disclaimer {{
    background: #F3F7F7;
    border: 1px solid #D5E5E5;
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
    color: #36505A;
    font-size: 0.88rem;
    line-height: 1.45;
}}
</style>
"""

DEMOS = [
    ("report", "AI Report Automation",
     "Upload surveys, intake notes, or field reports. Get a summary, themes with quotes, "
     "sentiment by location, urgent flags, and a PDF or Word report.",
     "views/report_automation.py", "Open report automation"),
    ("ml", "Predictive ML",
     "No-show prediction, equipment-failure alerts, demand forecasting, client segments, "
     "and a filterable KPI dashboard.",
     "views/predictive_ml.py", "Open predictive ML"),
    ("assistant", "Private AI Assistant",
     "Ask questions about a company's policies and manuals. Answers cite the source passages "
     "and stay in a per-session sandbox.",
     "views/private_assistant.py", "Open private assistant"),
]


def render():
    inject()
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f"""<div class="lp-home-brand"><p class="b">{BRAND}</p><p class="t">{TAGLINE}</p>
<p>Live demos for clinics, law firms, and energy-services companies: automated reporting,
predictive models, and a private document assistant. All sample data is fictional.</p></div>""",
        unsafe_allow_html=True,
    )

    st.subheader("Live demos")
    cols = st.columns(3)
    for col, (_key, title, blurb, path, link_label) in zip(cols, DEMOS):
        with col.container(border=True, height=210):
            st.markdown(f'<div class="lp-card"><h3>{title}</h3><p>{blurb}</p></div>', unsafe_allow_html=True)
            st.page_link(path, label=link_label)

    st.markdown(
        f'<a class="lp-btn" href="{MAILTO}">Book a consult</a>'
        f'<a class="lp-btn alt" href="{PORTFOLIO_URL}" target="_blank" rel="noopener">Portfolio</a>'
        f'<a class="lp-btn alt" href="{LINKEDIN_URL}" target="_blank" rel="noopener">LinkedIn</a>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="lp-disclaimer"><b>All demos use synthetic data.</b> Every person, patient, client, and company shown is fictional. '
        "Do not upload confidential or regulated information to this public demo.</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"© 2026 {BRAND} · Houston, TX · {EMAIL}")
