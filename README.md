# Lucid Path Advisory: AI & Data Advisory, Houston (demo suite)

One multi-page Streamlit app with three live demos for clinics, law firms and energy-services companies.
**All data is synthetic and fictional**; no real people or companies appear anywhere.

| Page | What it shows | Key tech |
|---|---|---|
| 🧭 **Home** | Landing page: intro, cards linking to each demo, "Book a consult" (mailto), portfolio and LinkedIn links | Streamlit |
| 📊 **AI Report Automation** | Upload raw feedback (patient surveys, intake notes, field reports) → executive summary, themes with quotes, sentiment by time/location, urgent flags, actions, PDF/DOCX report, time-saved card | VADER, TF-IDF/NMF, keyword packs, Plotly, ReportLab, python-docx; optional OpenAI narrative |
| 📈 **Predictive ML & KPI Dashboard** | No-show prediction, equipment-failure alerts, demand forecasting, client segmentation, executive KPI dashboard, bring-your-own-CSV classifier | scikit-learn, statsmodels, Plotly |
| 🔒 **Private AI Assistant** | Cited answers from a company's own documents inside a per-session sandbox (redaction, audit log, wipe button) | pypdf, python-docx, TF-IDF + local MiniLM embeddings (fastembed/ONNX) |

Everything works **offline with no API keys**. Optional: set `OPENAI_API_KEY` to let an LLM write the report narrative,
or paste an OpenAI-compatible key in the assistant's sidebar.

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py                              # http://localhost:8501
```

Headless/background: `streamlit run streamlit_app.py --server.headless true --server.port 8765`.
First open of the assistant downloads a ~90 MB embedding model to the OS temp folder (a model only, never user data);
if that fails it falls back to keyword retrieval (`PA_DISABLE_EMBEDDINGS=1` forces that).

## Deploy (free, Streamlit Community Cloud)

See [DEPLOY.md](DEPLOY.md) for the exact click-by-click steps. Short version: push this folder to GitHub
(`Qwajd98/ai-insights-demo`), then at https://share.streamlit.io create an app with branch `main`, main file
`streamlit_app.py`, Python 3.12.

## Architecture

```
streamlit_app.py            ONLY place that calls st.set_page_config; defines st.navigation with 4 st.Page entries
views/                      thin page scripts: put the repo root on sys.path, then call a demo's render()
  home.py  report_automation.py  predictive_ml.py  private_assistant.py
lucidpath/                  brand constants + landing page (home.py)
report_demo/                AI Report Automation
  page.py                   render(): UI (session keys prefixed rep_)
  analysis.py               sentiment, themes, trends, urgent flags, summary, actions, OpenAI mode, time-saved
  report.py                 PDF (reportlab) + DOCX (python-docx) with matplotlib charts
  data_gen.py  data/        seeded synthetic datasets (clinic 300, law 200, energy 200) + planted stories
  sample-reports/           one PDF + DOCX per dataset
mldemo/                     Predictive ML (page.py router; page_clf/forecast/segment/kpi; clf/forecast/segment logic)
  data/                     5 synthetic CSVs (regenerated deterministically if missing)
private_assistant/          core.py (parse, chunk, retrieve, redact, answer, LLM client, no Streamlit), ui.py, packs.py
sample_docs/                6 synthetic PDF/DOCX policy and manual documents (clinic, law firm, energy)
tests/ scripts/             verification (AppTest) and data/doc generators
docs/                       walkthrough scripts (60 s each), security note, ML metrics, verification results
.streamlit/config.toml      shared theme (teal #0F6E6E) and server settings
```

Design rules that make the merge safe: each demo exposes `render()` and never calls `st.set_page_config`;
widget and session keys are prefixed per demo (`rep_`, `ml_`/`noshow_`/`kpi_`, `pa_`); each demo injects its own CSS.

## Verify

```bash
pip install -r requirements-dev.txt
python tests/test_navigation.py        # home, links, all 4 pages render, one set_page_config, brand check
python tests/verify_report_demo.py     # 3 datasets end to end + report files + edge cases + mocked OpenAI
python tests/smoke_test.py             # all 6 ML use cases
python tests/interaction_test.py       # ML widget interactions + upload flow
python scripts/verify.py               # 132 assistant checks (retrieval, citations, redaction, sandbox, BYO key vs mock server)
```
Last results: see [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Regenerate data

`python -m report_demo.data_gen` · `python scripts/generate_ml_data.py` · `python scripts/make_sample_docs.py`

## Limits (honest list)

* Sentiment is lexicon-based; urgent flags and risk scores are triage aids, not decisions. Models run on synthetic data with injected signal: **do not quote the metrics as client results**.
* The assistant's default answers are extractive (quoted from documents). Bring-your-own-key mode was tested only against a local mock server. No OCR for scanned PDFs.
* OpenAI mode in the report demo was tested with a mocked client only.
* A public demo link: do not upload confidential or regulated data.
* Free Streamlit Community Cloud apps sleep after inactivity and have ~1 GB RAM; the assistant with embeddings used about 590 MB in testing.

## License

MIT, © 2026 Lucid Path Advisory. See [LICENSE](LICENSE).

Contact: [qaseem@lucidpathadvisory.com](mailto:qaseem@lucidpathadvisory.com) · [Website](https://lucidpathadvisory.com/) · [Portfolio](https://qwajd98.github.io) · [LinkedIn](https://www.linkedin.com/in/qaseem-wajd-2083a9164)
