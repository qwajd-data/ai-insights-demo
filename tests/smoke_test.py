"""End-to-end check: every use case renders with no exceptions (streamlit.testing AppTest)."""
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mldemo.page import USE_CASES  # noqa: E402

ok = True
for name in USE_CASES:
    t = time.time()
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180).run().switch_page("views/predictive_ml.py").run()
    at.radio(key="ml_use_case").set_value(name).run()
    errs = [e.value for e in at.exception] + [e.value for e in at.error if not e.value.startswith("**FLAG**")]
    status = "PASS" if not errs else "FAIL"
    ok &= not errs
    print(f"{status}  {name:55s} {time.time() - t:5.1f}s  tabs={len(at.tabs)} charts={len(at.get('plotly_chart'))} errors={errs[:2]}")
sys.exit(0 if ok else 1)
