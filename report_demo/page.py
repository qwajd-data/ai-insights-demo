"""AI Report Automation page (Lucid Path Advisory).

Raw free-text feedback -> executive summary, themes, trends, urgent flags, actions and a PDF/DOCX report.
Works fully offline (local NLP). Set OPENAI_API_KEY to let an LLM write the narrative.
`render()` never calls st.set_page_config; the host app owns that.
"""
from __future__ import annotations

import hashlib
import os
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lucidpath.styles import inject, metric, page_header

from . import analysis as A
from . import data_gen
from . import report as R

BRAND = "Lucid Path Advisory"
data_gen.generate_all()

NAVY, TEAL, RED = "#14213D", "#0F6E6E", "#D1495B"


def plot(fig):
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=36, b=10), font=dict(size=12, color=NAVY))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def secret_key() -> str:
    k = os.environ.get("OPENAI_API_KEY", "")
    if not k:
        try:
            k = st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            k = ""
    return k


@st.cache_data(show_spinner=False)
def cached_analyze(df: pd.DataFrame, text, date, loc, rating, pack, n_extra):
    return A.analyze(df, text, date, loc, rating, n_themes=(n_extra or None), domain=pack)


def render():
    inject()
    # ------------------------------------------------------------------ sidebar
    with st.sidebar:
        st.markdown("**Data**")
        source = st.radio("Source", ["Sample dataset", "Upload CSV"], horizontal=True, label_visibility="collapsed")
        df = None
        cols = dict(text=None, date=None, location=None, rating=None)
        dataset_name = ""
        synthetic = False
        if source == "Sample dataset":
            dataset_name = st.selectbox("Sample dataset", list(data_gen.DATASETS))
            meta = data_gen.DATASETS[dataset_name]
            st.caption(meta["blurb"] + " All data is synthetic.")
            df = pd.read_csv(data_gen.DATA_DIR / meta["file"])
            cols = dict(text=meta["text"], date=meta["date"], location=meta["location"], rating=meta["rating"])
            synthetic = True
            st.download_button("Download this sample CSV", df.to_csv(index=False), file_name=meta["file"], mime="text/csv")
        else:
            up = st.file_uploader("CSV file", type=["csv"], help="A free-text column is required. Date, location, and rating columns are optional.")
            if up is not None:
                try:
                    df = pd.read_csv(up)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not read that file as CSV: {e}")
                if df is not None:
                    dataset_name = up.name
                    g = A.guess_columns(df)
                    allc = list(df.columns)
                    none = ["(none)"]
                    cols["text"] = st.selectbox("Text column", allc, index=allc.index(g["text"]) if g["text"] in allc else 0)
                    def opt(label, key):
                        idx = (none + allc).index(g[key]) if g[key] in allc else 0
                        v = st.selectbox(label, none + allc, index=idx)
                        return None if v == "(none)" else v
                    cols["date"] = opt("Date column", "date")
                    cols["location"] = opt("Location column", "location")
                    cols["rating"] = opt("Rating column", "rating")
            else:
                st.caption("Upload a CSV with a free-text column.")

        st.markdown("**Analysis**")
        pack_keys = list(A.PACK_NAMES)
        pack = st.selectbox("Industry theme pack", pack_keys, format_func=lambda k: A.PACK_NAMES[k],
                            help="Keyword list used to name themes. Unmatched comments are still grouped by a topic model.")
        n_extra = st.slider("Extra topics to look for", 0, 8, 0, help="0 lets the model choose.")

        st.markdown("**Narrative**")
        api_key = secret_key()
        use_ai = False
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        if not api_key:
            with st.expander("Add an OpenAI key"):
                api_key = st.text_input("OPENAI_API_KEY", type="password", help="Kept in memory for this session only.")
        if api_key:
            use_ai = st.toggle("Use OpenAI for the narrative", value=True)
            if use_ai:
                model = st.text_input("Model", model)
                st.caption("Sends theme stats and a few short excerpts, with emails and phones masked, to OpenAI.")
        if not use_ai:
            st.caption("Offline: analysis stays on this machine.")

        with st.expander("Time-saved assumptions"):
            sec = st.number_input("Seconds per response to read and tag manually", 10, 300, 45, 5)
            wr = st.number_input("Hours to chart and write up findings", 0.5, 20.0, 3.0, 0.5)
            rate = st.number_input("Loaded hourly cost ($)", 10, 500, 60, 5)
        assumptions = A.TimeAssumptions(sec, wr, rate)

        run = st.button("Generate insights", type="primary", width="stretch") if hasattr(st, "button") else False

    # ------------------------------------------------------------------ header
    status = f"OpenAI narrative · {model}" if use_ai else "Offline · local analysis"
    page_header(
        "AI Report Automation",
        "Turn survey, intake, or field comments into a summary, themes, and a downloadable report.",
        status=status,
        status_warn=use_ai,
    )

    if df is None or cols["text"] is None:
        st.info("Choose a sample dataset or upload a CSV in the sidebar to begin.")
        st.stop()

    # ------------------------------------------------------------------ compute

    def fingerprint() -> str:
        h = hashlib.md5(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
        return "|".join(map(str, [source, dataset_name, h, cols, pack, n_extra, use_ai, model]))

    fp = fingerprint()
    state = st.session_state
    need = state.get("rep_fp") != fp
    auto_ok = (source == "Sample dataset" and not use_ai)
    if run or (need and auto_ok):
        t0 = time.time()
        try:
            with st.spinner("Analysing responses…"):
                result = cached_analyze(df, cols["text"], cols["date"], cols["location"], cols["rating"], pack, n_extra)
            if use_ai:
                try:
                    with st.spinner(f"Asking {model} to write the narrative…"):
                        result = A.llm_enhance(result, model, api_key)
                except Exception as e:  # noqa: BLE001
                    st.warning(f"OpenAI step failed ({type(e).__name__}: {str(e)[:160]}). Showing offline-mode results instead.")
            runtime = time.time() - t0 if result["meta"]["mode"] == "openai" else result["meta"]["runtime_s"]
            saved = A.time_saved(result["meta"]["n"], runtime, assumptions)
            with st.spinner("Building report files…"):
                pdf = R.build_pdf(result, BRAND, dataset_name, "Sample data: synthetic and fictional." if synthetic else "", saved)
                docx = R.build_docx(result, BRAND, dataset_name, "Sample data: synthetic and fictional." if synthetic else "", saved)
            state.update(rep_fp=fp, rep_result=result, rep_saved=saved, rep_pdf=pdf, rep_docx=docx, rep_runtime=runtime)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:  # noqa: BLE001
            st.error(f"Analysis failed: {type(e).__name__}: {e}")
            st.stop()

    if state.get("rep_fp") != fp:
        st.info("Settings changed. Click **Generate insights** in the sidebar to run the analysis.")
        st.stop()

    result, saved = state["rep_result"], state["rep_saved"]
    meta = result["meta"]
    themes = result["themes"]
    views = result["views"]
    saved = A.time_saved(meta["n"], state["rep_runtime"], assumptions)  # reflect current assumptions live

    # ------------------------------------------------------------------ KPI row
    c = st.columns(5)
    with c[0]:
        metric("Responses", f"{meta['n']:,}")
    with c[1]:
        metric("Average sentiment", f"{meta['avg_sentiment']:+.2f}")
    with c[2]:
        metric("Average rating", f"{meta['avg_rating']:.2f}" if meta["avg_rating"] is not None else "n/a")
    with c[3]:
        metric("Urgent flags", f"{meta['n_urgent_high']}", f"+{meta['n_urgent_watch']} to watch")
    with c[4]:
        metric("Estimated time saved", f"{saved['saved_hours']:.1f} h · ${saved['saved_dollars']:,.0f}",
               "Edit in sidebar")

    tabs = st.tabs(["Summary", "Themes", "Trends", "Urgent", "Actions", "Report", "Data"])

    # ------------------------------------------------------------------ summary
    with tabs[0]:
        st.subheader("Executive summary")
        for p in result["summary"]:
            st.markdown(p)
        if result.get("representative"):
            st.markdown("**Representative statements**")
            for q in result["representative"]:
                st.markdown(f'<div class="lp-quote">“{q}”</div>', unsafe_allow_html=True)
        st.caption(meta["method"])
        top = pd.DataFrame([dict(theme=t["label"], mentions=t["mentions"], tone=t["tone"]) for t in themes[:10]])
        fig = px.bar(top[::-1], x="mentions", y="theme", orientation="h", color="tone", color_continuous_scale=[RED, "#E5E7EB", TEAL],
                     range_color=(-0.6, 0.6), title="Top themes by mentions")
        fig.update_layout(height=60 + 34 * len(top), yaxis_title=None)
        plot(fig)

    # ------------------------------------------------------------------ themes
    with tabs[1]:
        for t in themes:
            trend = "rising" if t["delta"] >= 0.04 else "falling" if t["delta"] <= -0.04 else "stable"
            where = f" · concentrated at **{t['location']['location']}** ({t['location']['lift']:.1f}×)" if t["location"] else ""
            with st.expander(f"{t['label']}  ·  {t['mentions']} responses ({t['share']*100:.0f}%)  ·  tone {t['tone']:+.2f}  ·  {trend}", expanded=t["id"] < 3):
                if t.get("description"):
                    st.write(t["description"])
                st.markdown(f"**{t['kind']}** theme{where}. Share of responses: {t['share_prior']*100:.0f}% earlier → {t['share_recent']*100:.0f}% most recent period."
                            + (f" Avg rating when mentioned: {t['avg_rating']:.2f}." if t["avg_rating"] == t["avg_rating"] else "")
                            + (f"  \nKey terms: `{'`, `'.join(t['top_terms'][:5])}`" if t["top_terms"] else ""))
                for q in t["quotes"]:
                    meta_s = " · ".join(x for x in (q["location"] if q["location"] != "All" else "", q["date"]) if x)
                    st.markdown(f'<div class="lp-quote">“{q["text"]}” <span class="lp-meta">{meta_s}</span></div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ trends
    with tabs[2]:
        if "time" in views:
            t = views["time"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t["period"], y=t["sentiment"], mode="lines+markers", name="Period average", line=dict(color="#9CA3AF", width=1)))
            fig.add_trace(go.Scatter(x=t["period"], y=t["rolling"], mode="lines", name="Smoothed", line=dict(color=TEAL, width=3)))
            fig.add_hline(y=0, line_color="#D1D5DB")
            fig.update_layout(title="Average sentiment over time", yaxis_title="Sentiment", height=340)
            plot(fig)
        else:
            st.info("No date column selected, so time trends are unavailable.")
        cc = st.columns(2)
        with cc[0]:
            lv = views["loc"]
            if len(lv) > 1:
                fig = px.bar(lv, x="sentiment", y="location", orientation="h", color="sentiment", color_continuous_scale=[RED, "#E5E7EB", TEAL],
                             range_color=(-0.6, 0.6), text=lv["sentiment"].map(lambda v: f"{v:+.2f}"), title="Average sentiment by location")
                fig.update_layout(height=320, coloraxis_showscale=False, yaxis_title=None)
                plot(fig)
        with cc[1]:
            if "loc_time" in views and len(views["loc"]) > 1:
                fig = px.line(views["loc_time"], x="month", y="sentiment", color="location", markers=True, title="Sentiment by location, by month")
                fig.update_layout(height=320)
                plot(fig)
        cc = st.columns(2)
        with cc[0]:
            if "mix" in views:
                mix = views["mix"].melt(id_vars="month", var_name="Sentiment", value_name="share")
                fig = px.bar(mix, x="month", y="share", color="Sentiment", title="Positive / neutral / negative mix by month",
                             color_discrete_map={"Positive": TEAL, "Neutral": "#D1D5DB", "Negative": RED})
                fig.update_layout(height=320, yaxis_tickformat=".0%")
                plot(fig)
        with cc[1]:
            if "theme_time" in views:
                fig = px.line(views["theme_time"], x="month", y="share", color="theme", markers=True, title="Share of responses mentioning each top theme")
                fig.update_layout(height=320, yaxis_tickformat=".0%", legend=dict(font=dict(size=10)))
                plot(fig)
        if "heat" in views:
            h = views["heat"]
            fig = px.imshow(h, aspect="auto", color_continuous_scale="Blues", text_auto=".0%", title="Theme share by location")
            fig.update_layout(height=60 + 34 * len(h))
            plot(fig)

    # ------------------------------------------------------------------ urgent
    with tabs[3]:
        st.caption("Rule-based triage for safety, legal, privacy, and escalation language. Review every item before acting.")
        urg = result["urgent"]
        if not urg:
            st.success("No urgent items flagged.")
        flt = st.radio("Show", ["All", "High priority only"], horizontal=True) if urg else "All"
        for u in urg:
            if flt != "All" and u["priority"] != "High":
                continue
            with st.container(border=True):
                tag = "high" if u["priority"] == "High" else "med"
                where = " · ".join(x for x in (u["location"] if u["location"] != "All" else "", u["date"], f"rating {u['rating']:.0f}" if u["rating"] is not None else "") if x)
                st.markdown(f'<span class="lp-tag {tag}">{u["priority"]}</span> &nbsp; **{u["category"]}** &nbsp; <span class="lp-meta">{u["trigger"]} · {where}</span>', unsafe_allow_html=True)
                st.markdown(f"> {u['text']}")
                if u["full_text"] != u["text"]:
                    with st.expander("Full response"):
                        st.write(u["full_text"])

    # ------------------------------------------------------------------ actions
    with tabs[4]:
        for a in result["actions"]:
            tag = {"High": "high", "Medium": "med", "Low": "low"}[a["priority"]]
            with st.container(border=True):
                st.markdown(f'<span class="lp-tag {tag}">{a["priority"]}</span> &nbsp; **{a["title"]}** &nbsp; <span class="lp-meta">{a["timeframe"]}</span>', unsafe_allow_html=True)
                st.write(a["rationale"])

    # ------------------------------------------------------------------ report
    with tabs[5]:
        st.subheader("Download report")
        base = "ai-insights-report"
        cc = st.columns(2)
        cc[0].download_button("Download PDF report", state["rep_pdf"], file_name=f"{base}.pdf", mime="application/pdf", type="primary", width="stretch")
        cc[1].download_button("Download Word report", state["rep_docx"], file_name=f"{base}.docx",
                              mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", width="stretch")
        st.caption(R._mode_line(result))

    # ------------------------------------------------------------------ data
    with tabs[6]:
        out = result["df"].copy()
        out["themes"] = out["themes"].map(lambda ids: "; ".join(themes[i]["label"] for i in ids))
        show = out.drop(columns=["orig_index", "sent_label"])
        st.dataframe(show, height=420)
        st.download_button("Download enriched CSV", out.drop(columns=["orig_index"]).to_csv(index=False), file_name="analysed.csv", mime="text/csv")

    st.caption("Sample data is synthetic. Sentiment scores and urgent flags are triage aids; review before acting.")
