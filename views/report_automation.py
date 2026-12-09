"""AI Report Automation page (no set_page_config here; see streamlit_app.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from report_demo.page import render

render()
