"""Home page + navigation + branding checks for the merged app (AppTest).  Run: python tests/test_navigation.py"""
import re
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = {"report": "views/report_automation.py", "ml": "views/predictive_ml.py", "assistant": "views/private_assistant.py"}
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if not cond and detail else ""))
    if not cond:
        fails.append(name)


at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180).run()
check("home renders without exception", not at.exception, [e.value for e in at.exception])
html = " ".join(m.value for m in at.markdown)
check("home: brand + tagline", "Lucid Path Advisory" in html and "AI &amp; Data Advisory, Houston" in html.replace("&", "&amp;") or "AI & Data Advisory, Houston" in html)
check("home: Book a consult mailto", 'href="mailto:qaseem@lucidpathadvisory.com' in html and "Book a consult" in html)
check("home: portfolio link", "https://qwajd98.github.io" in html)
check("home: LinkedIn link", "https://www.linkedin.com/in/qaseem-wajd-2083a9164" in html)
check("home: synthetic-data note", "All demos use synthetic data" in html)
check("home: three demo cards", all(t in html for t in ("AI Report Automation", "Predictive ML", "Private AI Assistant")))
for key, path in PAGES.items():
    at.switch_page(path).run()
    check(f"page {path} renders without exception/error", not at.exception and not at.error, [e.value[:200] for e in at.exception])

# static checks
src = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts and "tests" not in p.parts and "scripts" not in p.parts]
n_cfg = sum(len(re.findall(r"st\.set_page_config\(", p.read_text())) for p in src)
check("set_page_config called exactly once in app code", n_cfg == 1, n_cfg)
bad = subprocess.run(["grep", "-rIil", "-E", "clear" + "path|\\[Your" + " Studio\\]", "--exclude-dir=.venv", "--exclude-dir=.git", "--exclude=test_navigation.py", "."],
                     cwd=ROOT, capture_output=True, text=True).stdout.split()
check("no old-brand placeholder strings remain", not bad, bad)
print("\nALL PASSED" if not fails else f"\nFAILURES: {fails}")
sys.exit(1 if fails else 0)
