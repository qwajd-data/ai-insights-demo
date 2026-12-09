"""Landing page (rendered by views/home.py)."""
from __future__ import annotations

import streamlit as st

from .brand import BRAND, EMAIL, LINKEDIN_URL, MAILTO, NAVY, PORTFOLIO_URL, PRIMARY, TAGLINE

CSS = f"""
<style>
.block-container {{max-width: 1100px; padding-top: 3rem;}}
.cp-hero {{background: linear-gradient(120deg, {NAVY} 0%, #1D4E6B 55%, {PRIMARY} 130%); color: #fff; border-radius: 16px; padding: 34px 38px; margin-bottom: 22px;}}
.cp-hero .b {{font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1;}}
.cp-hero .t {{font-size: 1.15rem; color: #BFE7E3; font-weight: 600; margin: 6px 0 14px 0;}}
.cp-hero p {{color: #E3EEF5; font-size: 1.02rem; max-width: 760px; margin: 0;}}
.cp-card h3 {{margin: 0 0 4px 0; font-size: 1.15rem; color: {NAVY};}}
.cp-card p {{color: #4B5563; font-size: .93rem; margin: 0 0 6px 0;}}
.cp-btn {{display: inline-block; background: {PRIMARY}; color: #fff !important; text-decoration: none !important; padding: 10px 22px; border-radius: 10px; font-weight: 650; margin-right: 10px;}}
.cp-btn:hover {{background: #0B5555;}}
.cp-btn.alt {{background: #fff; color: {PRIMARY} !important; border: 1.5px solid {PRIMARY};}}
.cp-note {{background: #F3F7F7; border: 1px solid #D5E5E5; border-radius: 10px; padding: 10px 14px; color: #36505A; font-size: .9rem;}}
</style>
"""

DEMOS = [
    ("report", "📊", "AI Report Automation",
     "Upload raw patient surveys, client intake notes or field reports. Get an executive summary, themes with quotes, "
     "sentiment trends by location, urgent flags, recommended actions and a ready-to-send PDF or Word report.",
     "Works offline; optional LLM narrative"),
    ("ml", "📈", "Predictive ML & KPI Dashboard",
     "Clinic no-show prediction, equipment-failure alerts, demand forecasting, client segmentation and an executive KPI "
     "dashboard, with model comparisons, what-if scoring and editable ROI.",
     "Real scikit-learn models trained live"),
    ("assistant", "🔒", "Private AI Assistant",
     "Ask questions about a company's own policies and manuals and get cited answers, inside a per-session sandbox with "
     "redaction, an audit log and a wipe button.",
     "Documents never leave the session"),
]


PAGE_PATHS = {"report": "views/report_automation.py", "ml": "views/predictive_ml.py", "assistant": "views/private_assistant.py"}


def render():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f"""<div class="cp-hero"><div class="b">{BRAND}</div><div class="t">{TAGLINE}</div>
<p>We help clinics, law firms and energy-services companies turn the text and data they already have into decisions:
automated reporting, predictive models and private AI assistants, built around your confidentiality needs.
Try the three live demos below.</p></div>""",
        unsafe_allow_html=True,
    )

    st.subheader("Live demos")
    cols = st.columns(3)
    for col, (key, icon, title, blurb, foot) in zip(cols, DEMOS):
        with col.container(border=True, height=330):
            st.markdown(f'<div class="cp-card"><h3>{icon} {title}</h3><p>{blurb}</p></div>', unsafe_allow_html=True)
            st.caption(foot)
            st.page_link(PAGE_PATHS[key], label=f"Open {title.split(' & ')[0]}", icon="➡️")

    st.write("")
    st.markdown(
        f'<a class="cp-btn" href="{MAILTO}">Book a consult</a>'
        f'<a class="cp-btn alt" href="{PORTFOLIO_URL}" target="_blank" rel="noopener">Portfolio</a>'
        f'<a class="cp-btn alt" href="{LINKEDIN_URL}" target="_blank" rel="noopener">LinkedIn</a>',
        unsafe_allow_html=True,
    )
    st.caption(f"Book a consult: {EMAIL}")
    st.write("")
    st.markdown(
        '<div class="cp-note"><b>All demos use synthetic data.</b> Every person, patient, client and company shown is fictional. '
        "Please do not upload confidential or regulated information (PHI, privileged material) to this public demo. "
        "For real engagements the same tools run in your own environment.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption(f"© 2026 {BRAND} · Houston, TX")
