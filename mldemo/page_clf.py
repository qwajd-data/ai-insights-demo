"""Classification use cases: clinic no-shows, equipment failure, and bring-your-own-CSV."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import clf, datagen
from .theme import AMBER, BLUE, GREEN, GREY, NAVY, PALETTE, RED, TEAL, card, hero, insight, money, style

NOSHOW = dict(
    key="noshow", title="Clinic No-Show Prediction",
    subtitle="Predict which appointments will be missed, so staff can call, text or backfill the right slots.",
    dataset="noshow_appointments", target="no_show", drop=["appointment_id"],
    event="no-show", neg="showed up", unit="appointment", default_thr=0.30,
    impact=dict(volume=1200, value=165.0, cost=12.0, success=0.35,
                vol_label="Appointments per month", value_label="Average visit value ($)",
                cost_label="Cost per outreach call (staff time, $)", succ_label="% of flagged no-shows recovered by outreach",
                prevented="No-shows prevented / month", action="Patients contacted / month"),
    binary_labels={"sms_reminder": {0: "No", 1: "Yes"}},
    insight_text=("Missed appointments are lost revenue and idle clinician time. The model ranks tomorrow's schedule by risk, "
                  "so your front desk spends calls where they matter most (and can double-book only the riskiest slots)."),
    flag_text="High risk of missing this appointment - phone call + double-booking candidate.",
    ok_text="Low risk - standard SMS reminder is enough.",
)
MAINT = dict(
    key="maint", title="Equipment Failure / Predictive Maintenance",
    subtitle="Flag pumps and compressors likely to fail in the next 7 days, so crews service them before an outage.",
    dataset="equipment_readings", target="failure_within_7d", drop=["reading_id", "asset_id", "timestamp"],
    event="failure", neg="no failure", unit="sensor reading", default_thr=0.25,
    impact=dict(volume=400, value=22000.0, cost=1500.0, success=0.70,
                vol_label="Asset readings reviewed per month", value_label="Cost of one unplanned failure ($)",
                cost_label="Cost per planned inspection ($)", succ_label="% of flagged failures averted by inspection",
                prevented="Failures averted / month", action="Inspections dispatched / month"),
    binary_labels={},
    insight_text=("An unplanned pump or compressor failure means emergency crews, rental equipment and lost production. "
                  "Scoring live sensor readings turns scheduled-by-calendar maintenance into scheduled-by-risk."),
    flag_text="Elevated failure risk - schedule an inspection within 72 hours.",
    ok_text="Normal operating profile - keep on routine schedule.",
)
CUSTOM = dict(
    key="custom", title="Your Data: Upload a CSV",
    subtitle="Pick a yes/no column to predict. Numeric and text columns are handled automatically.",
    dataset=None, target=None, drop=[], event="positive outcome", neg="negative", unit="row", default_thr=0.30,
    impact=dict(volume=1000, value=250.0, cost=5.0, success=0.30,
                vol_label="Rows (cases) per month", value_label="Value of preventing one positive ($)",
                cost_label="Cost per action ($)", succ_label="% of flagged cases successfully prevented",
                prevented="Outcomes prevented / month", action="Cases acted on / month"),
    binary_labels={},
    insight_text="The same pipeline you see on the demo data runs on your file: it compares three models on a held-out test set and tells you which columns drive the outcome.",
    flag_text="Above your risk threshold - candidate for action.", ok_text="Below threshold.",
)


def nice(c: str) -> str:
    return c.replace("_", " ").strip().capitalize()


@st.cache_resource(show_spinner="Training Logistic Regression, Random Forest and Gradient Boosting...")
def _train(X: pd.DataFrame, y: np.ndarray):
    return clf.train_all(X, y)


@st.cache_data(show_spinner=False)
def _importance(_res, model_name: str, key: str):
    return clf.perm_importance(_res.models[model_name], _res.X_test, _res.y_test)


def _whatif_widget(col, X: pd.DataFrame, cfg, k: str):
    s = X[col]
    wk = f"{k}_wi_{col}"
    if col in clf.split_columns(X)[0]:
        vals = s.dropna()
        uniq = sorted(vals.unique())
        if len(uniq) == 2:
            lab = cfg["binary_labels"].get(col, {})
            return st.radio(nice(col), uniq, index=int(vals.mean() > 0.5), horizontal=True, key=wk,
                            format_func=lambda v: lab.get(v, str(v)))
        lo, hi = float(vals.min()), float(vals.max())
        integer = bool(np.all(np.isclose(vals, np.round(vals))))
        if integer:
            return st.slider(nice(col), int(lo), int(hi), int(round(vals.median())), key=wk)
        step = round((hi - lo) / 100, 2) or 0.1
        return st.slider(nice(col), lo, hi, float(round(vals.median(), 2)), step=step, key=wk)
    opts = list(s.dropna().astype(str).value_counts().index)
    return st.selectbox(nice(col), opts, key=wk)


def render_classification(cfg: dict, X: pd.DataFrame, y: np.ndarray, raw: pd.DataFrame | None = None, notes=None, show_hero: bool = True):
    k = cfg["key"]
    res = _train(X, y)
    base = float(y.mean())
    if show_hero:
        hero(cfg["title"], cfg["subtitle"])
    insight(cfg["insight_text"])

    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Records", f"{len(X):,}", f"{res.X_train.shape[0]:,} train / {res.X_test.shape[0]:,} test")
    with c2: card(f"{cfg['event'].title()} rate", f"{base:.1%}", f"{int(y.sum()):,} events in data")
    with c3: card("Input features", f"{X.shape[1]}", f"{len(res.num_cols)} numeric, {len(res.cat_cols)} categorical")
    with c4: card("Best model (AUC)", f"{res.auc[res.best]:.3f}", res.best)
    if notes:
        with st.expander("What the pipeline did to your file"):
            for n in notes:
                st.write("• " + n)

    st.write("")
    s1, s2 = st.columns([1, 1])
    with s1:
        thr = st.slider("Decision threshold - flag a case when risk score is at least", 0.05, 0.95, float(cfg["default_thr"]), 0.01,
                        key=f"{k}_thr", help="Lower = catch more events but contact more people. Higher = fewer, more certain flags.")
    with s2:
        names = clf.MODEL_NAMES
        model_name = st.radio("Model to inspect", names, index=names.index(res.best), horizontal=True, key=f"{k}_model")
    model = res.models[model_name]
    proba = res.proba[model_name]

    tabs = st.tabs(["Model comparison", "What drives it", "What-if risk score", "Business impact", "Data"])

    # ---------------------------------------------------------------- 1
    with tabs[0]:
        mt = clf.metrics_table(res, thr)
        st.markdown(f"**Side-by-side results on held-out test data** (precision / recall / F1 at threshold {thr:.2f}; AUC is threshold-free)")
        sty = (mt.style.format({"AUC": "{:.3f}", "Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.3f}"})
               .highlight_max(subset=["AUC", "F1"], color="#D7F0EC").hide(axis="index"))
        st.dataframe(sty, width="stretch", hide_index=True)
        st.caption("AUC = how well the model ranks risky cases above safe ones (0.5 = coin flip, 1.0 = perfect). "
                   "Precision = of the cases flagged, how many were real. Recall = of the real events, how many we caught.")
        a, b = st.columns([1.1, 1])
        with a:
            fig = go.Figure()
            for i, nme in enumerate(clf.MODEL_NAMES):
                fpr, tpr = clf.roc_points(res.y_test, res.proba[nme])
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nme} (AUC {res.auc[nme]:.3f})",
                                         line=dict(width=3 if nme == model_name else 1.8, color=PALETTE[i])))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(dash="dot", color=GREY)))
            fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
            st.plotly_chart(style(fig, 400), width="stretch")
        with b:
            tn, fp, fn, tp = clf.conf_matrix(res.y_test, proba, thr)
            z = [[tn, fp], [fn, tp]]
            ev = cfg["event"]
            fig = go.Figure(go.Heatmap(z=z, x=[f"Predicted: {cfg['neg']}", f"Predicted: {ev}"], y=[f"Actual: {cfg['neg']}", f"Actual: {ev}"],
                                       colorscale=[[0, "#F3F8FF"], [1, BLUE]], showscale=False, hoverinfo="skip"))
            for i in range(2):
                for j in range(2):
                    fig.add_annotation(x=j, y=i, text=f"<b>{z[i][j]:,}</b>", showarrow=False,
                                       font=dict(size=24, color="white" if z[i][j] > max(map(max, z)) * 0.5 else NAVY))
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(tickangle=0, tickfont=dict(size=11))
            fig.update_layout(title=f"Confusion matrix - {model_name} @ {thr:.2f}")
            st.plotly_chart(style(fig, 400, legend_bottom=False), width="stretch")
        insight(f"At a threshold of {thr:.2f}, {model_name} catches <b>{tp / max(tp + fn, 1):.0%}</b> of real {ev}s and is right "
                f"<b>{tp / max(tp + fp, 1):.0%}</b> of the time it raises a flag. Slide the threshold to trade coverage against effort.")

    # ---------------------------------------------------------------- 2
    imp = _importance(res, model_name, f"{k}-{len(X)}-{X.shape[1]}-{float(y.sum())}")
    with tabs[1]:
        fig = go.Figure(go.Bar(x=imp["importance"], y=[nice(f) for f in imp["feature"]], orientation="h",
                               error_x=dict(type="data", array=imp["std"], color="#9AA7BA"), marker_color=TEAL))
        fig.update_layout(title=f"Feature importance (permutation, drop in AUC when shuffled) - {model_name}",
                          xaxis_title="Importance (AUC lost when this column is scrambled)")
        st.plotly_chart(style(fig, max(320, 34 * len(imp) + 90), legend_bottom=False), width="stretch")
        top = [nice(f).lower() for f in imp["feature"].iloc[::-1][:3]]
        insight(f"The strongest signals are <b>{', '.join(top)}</b>. These are the levers worth acting on, and the "
                "inputs worth collecting accurately. Features near zero can usually be dropped from your intake forms.")
        st.caption("Permutation importance is model-agnostic and computed on the held-out test set. "
                   "(SHAP is intentionally not used so the app deploys cleanly on free hosting.)")

    # ---------------------------------------------------------------- 3
    with tabs[2]:
        st.markdown("**Set the inputs, get a live risk score.** Change any value and the score updates instantly.")
        shown = list(imp["feature"].iloc[::-1][:12])
        shown = [c for c in X.columns if c in shown]
        left, right = st.columns([1.5, 1])
        vals = {}
        with left:
            cols = st.columns(3)
            for i, col in enumerate(shown):
                with cols[i % 3]:
                    vals[col] = _whatif_widget(col, X, cfg, k)
        row = {}
        for col in X.columns:
            if col in vals:
                row[col] = vals[col]
            elif col in clf.split_columns(X)[0]:
                row[col] = float(X[col].median())
            else:
                row[col] = X[col].mode().iloc[0]
        risk = float(model.predict_proba(pd.DataFrame([row])[X.columns])[0, 1])
        with right:
            color = RED if risk >= thr else (AMBER if risk >= thr * 0.6 else GREEN)
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta", value=risk * 100, number=dict(suffix="%", font=dict(size=46, color=NAVY)),
                delta=dict(reference=base * 100, valueformat=".1f", suffix=" pts vs avg", increasing=dict(color=RED), decreasing=dict(color=GREEN)),
                title=dict(text=f"Predicted {cfg['event']} risk", font=dict(size=15)),
                gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=color), bgcolor="#F1F4F9",
                           threshold=dict(line=dict(color=NAVY, width=3), thickness=0.8, value=thr * 100))))
            st.plotly_chart(style(fig, 290, legend_bottom=False), width="stretch")
            if risk >= thr:
                st.error(f"**FLAG** - {cfg['flag_text']}")
            else:
                st.success(f"**OK** - {cfg['ok_text']}")
            st.caption(f"Dataset average risk: {base:.1%}. Navy line = your decision threshold ({thr:.0%}).")

    # ---------------------------------------------------------------- 4
    with tabs[3]:
        im = cfg["impact"]
        st.markdown("**Business-impact calculator** - edit the assumptions to match the client; every number below recalculates.")
        a1, a2, a3, a4 = st.columns(4)
        with a1: vol = st.number_input(im["vol_label"], 10, 1_000_000, im["volume"], step=50, key=f"{k}_vol")
        with a2: val = st.number_input(im["value_label"], 1.0, 10_000_000.0, float(im["value"]), step=10.0, key=f"{k}_val")
        with a3: cst = st.number_input(im["cost_label"], 0.0, 1_000_000.0, float(im["cost"]), step=0.5, key=f"{k}_cst")
        with a4: suc = st.slider(im["succ_label"], 0, 100, int(im["success"] * 100), key=f"{k}_suc") / 100
        conf = clf.conf_matrix(res.y_test, proba, thr)
        bi = clf.business_impact(conf, vol, val, cst, suc)
        st.write("")
        st.markdown(
            f'<div class="ml-impact"><div class="lbl" style="font-size:12px;color:#6B7A90;font-weight:600;letter-spacing:.07em">NET MONTHLY IMPACT ({model_name.upper()} @ {thr:.2f})</div>'
            f'<div class="big">{money(bi["net"])} <span style="font-size:16px;color:#6B7A90;font-weight:500">/ month &nbsp;·&nbsp; {money(bi["net"] * 12)} / year</span></div>'
            f'<div style="font-size:14px;color:#34425A">{bi["prevented"]:,.0f} {cfg["event"]}s prevented × {money(val, 2 if val < 1000 else 0)} = '
            f'<b>{money(bi["gross"])}</b> recovered, minus <b>{money(bi["cost"])}</b> in outreach/inspection cost '
            f'({bi["flagged"]:,.0f} cases acted on × {money(cst, 2 if cst < 1000 else 0)}).</div></div>', unsafe_allow_html=True)
        st.write("")
        m1, m2, m3, m4 = st.columns(4)
        with m1: card(im["prevented"], f"{bi['prevented']:,.0f}", f"of {bi['base_events']:,.0f} expected {cfg['event']}s")
        with m2: card(im["action"], f"{bi['flagged']:,.0f}", f"{bi['flagged'] / vol:.0%} of volume")
        with m3: card("Events caught (recall)", f"{bi['caught'] / max(bi['base_events'], 1e-9):.0%}", f"{bi['missed']:,.0f} missed / month")
        with m4: card("vs. acting on everyone", money(bi["net"] - bi["all_net"]), f"blanket approach nets {money(bi['all_net'])}")
        fig = go.Figure(go.Waterfall(
            x=["Value of events prevented", "Outreach / inspection cost", "Net impact"], measure=["relative", "relative", "total"],
            y=[bi["gross"], -bi["cost"], 0], text=[money(bi["gross"]), money(-bi["cost"]), money(bi["net"])], textposition="outside",
            increasing=dict(marker_color=TEAL), decreasing=dict(marker_color=RED), totals=dict(marker_color=BLUE)))
        fig.update_layout(title="Monthly impact bridge", showlegend=False)
        st.plotly_chart(style(fig, 330, legend_bottom=False), width="stretch")
        st.caption("Assumptions are illustrative defaults, not client data. Confusion-matrix rates come from the held-out test set "
                   "and are scaled to your monthly volume. Results will differ with real data; a pilot measures the true lift.")

    # ---------------------------------------------------------------- 5
    with tabs[4]:
        shown_df = raw if raw is not None else X.assign(**{"target": y})
        st.markdown(f"**Dataset preview** ({len(shown_df):,} rows). Synthetic - fabricated for this demo." if cfg["dataset"] else "**Your file (cleaned preview)**")
        st.dataframe(shown_df.head(200), width="stretch", hide_index=True)
        st.download_button("Download full dataset (CSV)", shown_df.to_csv(index=False).encode(), f"{k}_data.csv", "text/csv", key=f"{k}_dl")


def render_builtin(cfg: dict):
    df = datagen.load(cfg["dataset"])
    X = df.drop(columns=[cfg["target"]] + cfg["drop"])
    y = df[cfg["target"]].to_numpy()
    render_classification(cfg, X, y, raw=df)


def render_upload():
    cfg = CUSTOM
    k = cfg["key"]
    hero(cfg["title"], cfg["subtitle"])
    up = st.file_uploader("Upload a CSV file (up to ~200 MB; first 30,000 rows used)", type=["csv"], key=f"{k}_file")
    sample = datagen.load("noshow_appointments").drop(columns=["appointment_id"])
    st.download_button("Or download a sample CSV to try the flow", sample.to_csv(index=False).encode(), "sample_noshow.csv", "text/csv", key=f"{k}_sample")
    use_sample = st.checkbox("Use the sample file right now", value=False, key=f"{k}_use_sample")
    if up is None and not use_sample:
        insight("Upload any table where one column is a yes/no outcome - churn, late payment, no-show, claim denied, equipment fault. "
                "You get a three-model comparison, ROC curves, drivers and a what-if scorer in seconds. Your file is processed in memory only.")
        return
    try:
        df = sample if up is None else pd.read_csv(up)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read that file as CSV: {e}")
        return
    if df.shape[0] < 100 or df.shape[1] < 3:
        st.error("Need at least 100 rows and 3 columns.")
        return
    cands = [c for c in df.columns if df[c].nunique() == 2]
    if not cands:
        st.error("No column with exactly two distinct values was found to use as the target.")
        return
    default_t = "no_show" if "no_show" in cands else cands[-1]
    c1, c2 = st.columns(2)
    with c1:
        target = st.selectbox("Target column (what to predict)", cands, index=cands.index(default_t), key=f"{k}_target")
    levels = sorted(df[target].dropna().unique(), key=str)
    with c2:
        pos = st.selectbox("Which value counts as the event (positive class)?", levels, index=len(levels) - 1, key=f"{k}_pos")
    feats = st.multiselect("Feature columns", [c for c in df.columns if c != target], default=[c for c in df.columns if c != target], key=f"{k}_feats")
    if not feats:
        st.warning("Select at least one feature column.")
        return
    try:
        X, y, notes = clf.prepare_upload(df[feats + [target]], target, pos)
    except ValueError as e:
        st.error(str(e))
        return
    if y.sum() < 20 or (len(y) - y.sum()) < 20:
        st.error("Need at least 20 rows of each outcome to train and evaluate models.")
        return
    render_classification(cfg, X, y, raw=None, notes=notes, show_hero=False)
