"""Lucid Path Advisory: multi-page demo suite.   Run:  streamlit run streamlit_app.py

The ONLY st.set_page_config call lives here. The page scripts in views/ call each demo's render(),
which never sets the page config.
"""
import streamlit as st

st.set_page_config(page_title="Lucid Path Advisory · AI & Data Advisory, Houston", page_icon="🧭", layout="wide",
                   initial_sidebar_state="expanded")

pages = [
    st.Page("views/home.py", title="Home", icon="🧭", url_path="home", default=True),
    st.Page("views/report_automation.py", title="AI Report Automation", icon="📊", url_path="report-automation"),
    st.Page("views/predictive_ml.py", title="Predictive ML & KPI Dashboard", icon="📈", url_path="predictive-ml"),
    st.Page("views/private_assistant.py", title="Private AI Assistant", icon="🔒", url_path="private-assistant"),
]
st.navigation(pages).run()
