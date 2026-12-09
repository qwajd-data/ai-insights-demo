"""Interaction checks with AppTest: sliders, filters, upload flow, and a messy CSV through the upload cleaner."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mldemo import clf  # noqa: E402

fails = []

def check(name, at):
    errs = [e.value for e in at.exception] + [e.value for e in at.error if not e.value.startswith("**FLAG**")]
    print(("PASS " if not errs else "FAIL ") + name, errs[:2])
    if errs:
        fails.append(name)

def app(uc):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180).run().switch_page("views/predictive_ml.py").run()
    at.radio(key="ml_use_case").set_value(uc).run()
    return at

NS, MT, FC, SG, KP, UP = [f"{i}" for i in range(1, 7)]
from mldemo.page import USE_CASES
names = list(USE_CASES)

at = app(names[0]); check("noshow default", at)
at.slider(key="noshow_thr").set_value(0.15).run(); check("noshow threshold 0.15", at)
at.radio(key="noshow_model").set_value("Random Forest").run(); check("noshow model=Random Forest", at)
at.slider(key="noshow_wi_lead_time_days").set_value(60).run(); check("noshow what-if lead=60", at)
at.number_input(key="noshow_vol").set_value(5000).run(); check("noshow impact volume 5000", at)

at = app(names[1]); check("maintenance default", at)
at.radio(key="maint_model").set_value("Gradient Boosting").run(); check("maintenance model=GB", at)

at = app(names[2]); check("forecast all", at)
at.selectbox(key="fc_loc").set_value("Katy").run(); check("forecast Katy", at)
at.checkbox(key="fc_all").set_value(True).run(); check("forecast overlay", at)

at = app(names[3]); check("segmentation k=4", at)
for kk in (2, 6, 8):
    at.slider(key="seg_k").set_value(kk).run(); check(f"segmentation k={kk}", at)

at = app(names[4]); check("kpi default", at)
at.multiselect(key="kpi_locs").set_value(["Katy"]).run(); check("kpi location=Katy", at)
at.multiselect(key="kpi_sls").set_value(["Telehealth", "Urgent Care"]).run(); check("kpi service lines", at)
at.select_slider(key="kpi_period").set_range("Dec 2023", "Mar 2024").run(); check("kpi early period (no prior)", at)
at.select_slider(key="kpi_period").set_range("Jan 2025", "Jun 2025").run(); check("kpi mid period (forecast hidden)", at)
at.multiselect(key="kpi_gb").set_value(["Month"]).run(); check("kpi group by month", at)

at = app(names[5]); check("upload empty", at)
at.checkbox(key="custom_use_sample").set_value(True).run(); check("upload sample flow", at)

# messy CSV through the cleaner
rng = np.random.default_rng(0)
n = 600
df = pd.DataFrame({"id": range(n), "email_like": [f"u{i}@x.com" for i in range(n)], "joined": pd.date_range("2024-01-01", periods=n).astype(str),
                   "plan": rng.choice(["basic", "pro", "ent", None], n), "usage": rng.normal(10, 3, n), "tickets": rng.poisson(2, n),
                   "mostly_empty": [np.nan] * (n - 20) + [1.0] * 20, "churned": rng.choice(["Yes", "No"], n, p=[0.3, 0.7])})
df.loc[::17, "usage"] = np.nan
df["churned"] = np.where((df.usage.fillna(10) < 8) & (rng.random(n) < 0.7), "Yes", df["churned"])
X, y, notes = clf.prepare_upload(df, "churned", "Yes")
res = clf.train_all(X, y)
print("PASS messy csv ->", list(X.columns), {k: round(v, 3) for k, v in res.auc.items()})
for nt in notes:
    print("   note:", nt)
try:
    clf.prepare_upload(df, "plan")
    print("FAIL 3-level target accepted"); fails.append("3-level")
except ValueError as e:
    print("PASS bad target rejected:", str(e)[:70])
sys.exit(1 if fails else 0)
