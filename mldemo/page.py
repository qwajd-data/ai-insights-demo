"""Router for the predictive-ML demo pages.

Usage inside any Streamlit app (e.g. a combined multi-page app):

    from mldemo.page import render
    render()                       # renders sidebar use-case picker + the chosen demo

`render()` never calls st.set_page_config - the host app owns that.
"""
from __future__ import annotations

import streamlit as st

from . import page_clf, page_forecast, page_kpi, page_segment, theme

USE_CASES = {
    "1 · Clinic No-Show Prediction": lambda: page_clf.render_builtin(page_clf.NOSHOW),
    "2 · Equipment Failure (Predictive Maintenance)": lambda: page_clf.render_builtin(page_clf.MAINT),
    "3 · Demand Forecasting": page_forecast.render,
    "4 · Client Segmentation": page_segment.render,
    "5 · Executive KPI Dashboard + Forecast": page_kpi.render,
    "6 · Upload Your Own CSV": page_clf.render_upload,
}


def render(sidebar: bool = True, default: str | None = None):
    theme.inject_css()
    names = list(USE_CASES)
    if sidebar:
        with st.sidebar:
            st.markdown(f"### {theme.BRAND}")
            st.caption("Predictive machine-learning demos")
            choice = st.radio("Choose a use case", names, index=names.index(default) if default in names else 0, key="ml_use_case")
            st.divider()
            st.caption("100% synthetic data · runs offline · no API keys")
    else:
        choice = st.selectbox("Use case", names, key="ml_use_case")
    USE_CASES[choice]()
    theme.footer()
