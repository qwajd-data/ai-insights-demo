# Verification (merged app)

Run on 2026-12-08 in a **fresh Python 3.12.16 venv** from a clean copy of the repo (`pip install -r requirements-dev.txt`
took 27 s; `pip check`: no broken requirements). Streamlit 1.68.0 via `streamlit.testing.v1.AppTest`, driving the real
multipage app (`streamlit_app.py` + `switch_page`).

| Script | Result |
|---|---|
| `tests/test_navigation.py` | 12/12 PASS: home renders; brand + tagline; mailto, portfolio and LinkedIn links; synthetic-data note; 3 cards; all 3 demo pages render with no exception/error; `st.set_page_config` appears once; no old-brand strings anywhere |
| `tests/verify_report_demo.py` | ALL PASSED: 3 sample datasets (themes 10/13/12, urgent 7/8/7) produce summary, actions and PDF + DOCX; text-only CSV, custom columns with blanks, 4-row file (friendly error), mocked-OpenAI path |
| `tests/smoke_test.py` | 6/6 ML use cases render without errors |
| `tests/interaction_test.py` | 24 PASS, 0 FAIL: threshold/what-if, KPI filters, upload flows incl. messy CSV and bad target |
| `scripts/verify.py` | 132/132 assistant checks (citations, off-topic refusal, redaction, sandbox wipe, BYO key vs local mock server, SSRF guard, nothing written to disk) |

Headless server: `streamlit run streamlit_app.py --server.headless true --server.port 8777` returned `ok` on `/_stcore/health`;
Playwright (system Chrome) captured one screenshot per page (home, report automation, predictive ML, private assistant)
with no errors in the server log.

Not verified: real OpenAI / Azure endpoints (mock server and mocked client only); deployment on Streamlit Community Cloud itself.
