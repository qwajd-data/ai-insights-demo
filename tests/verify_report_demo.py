"""End-to-end verification of the AI Report Automation page: runs every sample dataset through the real page
(AppTest via the multipage app), then writes one PDF + DOCX report per dataset to report_demo/sample-reports/.

Run from the repo root:  python tests/verify_report_demo.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from report_demo import analysis as A  # noqa: E402
from report_demo import data_gen  # noqa: E402
from report_demo import report as R  # noqa: E402

PAGE = "views/report_automation.py"
OUT = ROOT / "report_demo" / "sample-reports"
OUT.mkdir(exist_ok=True)
data_gen.generate_all()
failures = []

for name, meta in data_gen.DATASETS.items():
    t0 = time.time()
    # 1) real app run through AppTest
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    at.switch_page(PAGE).run()
    at.sidebar.selectbox[0].set_value(name)       # sample dataset picker
    at.run()
    page = " ".join(m.value for m in at.markdown)
    st_res = at.session_state["rep_result"] if "rep_result" in at.session_state else None
    ok_app = (not at.exception and not at.error and st_res is not None
              and st_res["meta"]["n"] == meta["rows"]
              and "OFFLINE MODE" in page
              and "Executive summary" in " ".join(h.value for h in at.subheader)
              and len(at.tabs) == 7 and len(at.session_state["rep_pdf"]) > 40_000)
    # 2) pipeline + report files
    df = pd.read_csv(data_gen.DATA_DIR / meta["file"])
    res = A.analyze(df, meta["text"], meta["date"], meta["location"], meta["rating"])
    sv = A.time_saved(res["meta"]["n"], res["meta"]["runtime_s"], A.TimeAssumptions())
    brand = "Lucid Path Advisory"
    note = "Sample data: synthetic and fictional."
    stem = meta["file"].replace(".csv", "")
    pdf = R.build_pdf(res, brand, name, note, sv)
    docx = R.build_docx(res, brand, name, note, sv)
    (OUT / f"{stem}-report.pdf").write_bytes(pdf)
    (OUT / f"{stem}-report.docx").write_bytes(docx)
    checks = {
        "app ran without exception": ok_app,
        "themes found": len(res["themes"]) >= 6,
        "urgent flagged": res["meta"]["n_urgent_high"] >= 3,
        "actions produced": len(res["actions"]) >= 4,
        "summary produced": len(res["summary"]) >= 3,
        "pdf non-trivial": len(pdf) > 40_000 and pdf[:4] == b"%PDF",
        "docx non-trivial": len(docx) > 40_000,
    }
    bad = [k for k, v in checks.items() if not v]
    status = "PASS" if not bad else "FAIL: " + ", ".join(bad)
    print(f"{name}\n   rows={res['meta']['n']} themes={res['meta']['k']} urgent_high={res['meta']['n_urgent_high']} "
          f"analysis={res['meta']['runtime_s']}s total={time.time()-t0:.1f}s -> {status}")
    if bad:
        failures.append(name)
        if at.exception:
            print("   exception:", at.exception[0].message)

# edge cases for uploaded CSVs: custom column names, text-only file, tiny file, blanks/NaN
print("\nEdge cases")
rng = pd.read_csv(data_gen.DATA_DIR / "clinic_patient_surveys.csv")
cases = {
    "text-only (no date/location/rating)": (rng[["comment"]].head(60), dict(text_col="comment")),
    "custom column names + blanks": (rng.rename(columns={"comment": "Feedback", "date": "Submitted", "location": "Site", "rating": "Stars"})
                                     .assign(Feedback=lambda x: x["Feedback"].where(x.index % 9 != 0, None)).head(120),
                                     dict(text_col="Feedback", date_col="Submitted", loc_col="Site", rating_col="Stars")),
}
for label, (frame, kw) in cases.items():
    try:
        r = A.analyze(frame, **kw)
        R.build_pdf(r, "x", label, "", None)
        R.build_docx(r, "x", label, "", None)
        print(f"   {label}: PASS (themes={r['meta']['k']}, urgent={len(r['urgent'])})")
    except Exception as e:  # noqa: BLE001
        print(f"   {label}: FAIL {type(e).__name__}: {e}")
        failures.append(label)
try:
    A.analyze(rng[["comment"]].head(4), text_col="comment")
    print("   tiny file: FAIL (expected a friendly ValueError)")
    failures.append("tiny")
except ValueError as e:
    print(f"   tiny file (4 rows): PASS -> '{e}'")

# OpenAI path with a mocked client (no network, no key needed)
import json, types  # noqa: E402,E401
class _FakeClient:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                payload = json.loads(kw["messages"][1]["content"])
                assert "themes" in payload and "stats" in payload
                body = dict(executive_summary="Para one.\n\nPara two.", theme_labels={"0": {"label": "Renamed", "description": "d"}},
                            actions=[{"priority": "High", "timeframe": "1 week", "title": "Do X", "rationale": "because"}])
                msg = types.SimpleNamespace(content=json.dumps(body))
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
meta0 = list(data_gen.DATASETS.values())[0]
base = A.analyze(pd.read_csv(data_gen.DATA_DIR / meta0["file"]), meta0["text"], meta0["date"], meta0["location"], meta0["rating"])
enh = A.llm_enhance(base, "gpt-test", "sk-fake", client=_FakeClient())
ok = enh["meta"]["mode"] == "openai" and enh["themes"][0]["label"] == "Renamed" and enh["actions"][0]["title"] == "Do X" and base["themes"][0]["label"] != "Renamed"
print(f"   OpenAI mode (mocked client): {'PASS' if ok else 'FAIL'}")
if not ok:
    failures.append("openai-mock")
R.build_pdf(enh, "x", "mock", "", None)

print("\nALL PASSED" if not failures else f"\nFAILURES: {failures}")
sys.exit(1 if failures else 0)
