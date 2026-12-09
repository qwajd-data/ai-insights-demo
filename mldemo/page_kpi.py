"""Executive KPI dashboard + forecast overlay (demo of a Tableau / Power BI style engagement)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import datagen
from .datagen import LOCATIONS, SERVICE_LINES
from .page_forecast import cached_forecast
from .theme import AMBER, BLUE, GREEN, GREY, NAVY, PALETTE, RED, TEAL, card, hero, insight, money, style


def _agg(d: pd.DataFrame) -> dict:
    rev, vis, mar, cost = d["revenue"].sum(), d["visits"].sum(), d["margin"].sum(), d["total_cost"].sum()
    return dict(revenue=rev, visits=vis, margin=mar, cost=cost, margin_pct=mar / rev * 100 if rev else 0.0,
                rpv=rev / vis if vis else 0.0)


def _margin_color(v):
    if pd.isna(v):
        return ""
    return "background-color: #D9F2E4" if v >= 25 else ("background-color: #FDF0D5" if v >= 15 else "background-color: #FBDCDC")


def _pct(cur, prev):
    return None if not prev else (cur / prev - 1) * 100


def render():
    k = "kpi"
    kpi = datagen.load("kpi_monthly")
    daily = datagen.load("daily_volume")
    months = sorted(kpi["month"].unique())
    labels = [pd.Timestamp(m).strftime("%b %Y") for m in months]

    hero("Executive KPI Dashboard + Forecast",
         "The same multi-location business, as a live dashboard: filter, compare, drill down and see the next quarter - "
         "the kind of build normally delivered in Tableau or Power BI.")

    # ------------------------------------------------------------ filters
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.3, 1.1, 1.1])
        with f1:
            lo, hi = st.select_slider("Period", options=labels, value=(labels[-12], labels[-1]), key=f"{k}_period")
        with f2:
            locs = st.multiselect("Location", LOCATIONS, default=LOCATIONS, key=f"{k}_locs")
        with f3:
            sls = st.multiselect("Service line", SERVICE_LINES, default=SERVICE_LINES, key=f"{k}_sls")
    if not locs or not sls:
        st.warning("Pick at least one location and one service line.")
        return
    i0, i1 = labels.index(lo), labels.index(hi)
    n_m = i1 - i0 + 1
    m0, m1 = months[i0], months[i1]
    cur = kpi[(kpi["month"] >= m0) & (kpi["month"] <= m1) & kpi["location"].isin(locs) & kpi["service_line"].isin(sls)]
    p0 = i0 - n_m
    prior = None
    if p0 >= 0:
        prior = kpi[(kpi["month"] >= months[p0]) & (kpi["month"] < m0) & kpi["location"].isin(locs) & kpi["service_line"].isin(sls)]
    A = _agg(cur)
    B = _agg(prior) if prior is not None and len(prior) else None
    plabel = f"vs prior {n_m} mo" if B else "no prior period"

    # ------------------------------------------------------- forecast (reuse use case 3)
    fcm = None
    fc_total = None
    r = cached_forecast(daily, tuple(l for l in LOCATIONS if l in locs))
    fc = r["forecast"].copy()
    fc["month"] = fc["date"].dt.to_period("M").dt.to_timestamp()
    fcm = fc.groupby("month")[["forecast", "lo80", "hi80"]].sum()
    recent = [m for m in months[-3:]]
    rec_rev = kpi[kpi["month"].isin(recent) & kpi["location"].isin(locs) & kpi["service_line"].isin(sls)]["revenue"].sum()
    rec_vis_loc = kpi[kpi["month"].isin(recent) & kpi["location"].isin(locs)]["visits"].sum()
    rev_per_loc_visit = rec_rev / rec_vis_loc
    fcr = fcm * rev_per_loc_visit
    fc_total = fcr["forecast"].sum()
    prev90 = kpi[kpi["month"].isin(months[-3:]) & kpi["location"].isin(locs) & kpi["service_line"].isin(sls)]["revenue"].sum()
    ly90 = kpi[kpi["month"].isin(months[-13:-10]) & kpi["location"].isin(locs) & kpi["service_line"].isin(sls)]["revenue"].sum()

    # ---------------------------------------------------------------- KPI cards
    cs = st.columns(6)
    with cs[0]: card("Revenue", money(A["revenue"]), delta=_pct(A["revenue"], B["revenue"]) if B else None, sub=plabel, delta_label=plabel)
    with cs[1]: card("Operating margin", money(A["margin"]), delta=_pct(A["margin"], B["margin"]) if B else None, sub=plabel, delta_label=plabel)
    with cs[2]: card("Margin %", f"{A['margin_pct']:.1f}%", delta=(A["margin_pct"] - B["margin_pct"]) if B else None,
                     delta_fmt="{:+.1f} pts", sub=plabel, delta_label=plabel)
    with cs[3]: card("Visits", f"{A['visits']:,.0f}", delta=_pct(A["visits"], B["visits"]) if B else None, sub=plabel, delta_label=plabel)
    with cs[4]: card("Revenue / visit", f"${A['rpv']:,.0f}", delta=_pct(A["rpv"], B["rpv"]) if B else None, sub=plabel, delta_label=plabel)
    with cs[5]: card("90-day forecast", money(fc_total), delta=_pct(fc_total, ly90) if ly90 else None, delta_label="vs same qtr last yr")
    st.write("")

    # ---------------------------------------------------------------- trend + mix
    ts = cur.groupby("month")[["revenue", "total_cost", "margin", "visits"]].sum()
    ts["margin_pct"] = ts["margin"] / ts["revenue"] * 100
    a, b = st.columns([2.1, 1])
    with a:
        overlay = st.checkbox("Overlay 90-day forecast (from the Demand Forecasting model)", value=True, key=f"{k}_ov")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ts.index, y=ts["revenue"], name="Revenue", marker_color="rgba(47,111,222,0.85)",
                             hovertemplate="%{x|%b %Y}<br>Revenue $%{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=ts.index, y=ts["total_cost"], name="Total cost", line=dict(color=AMBER, width=2.2),
                                 hovertemplate="%{x|%b %Y}<br>Cost $%{y:,.0f}<extra></extra>"))
        shown_fc = overlay and m1 == months[-1]
        if shown_fc:
            fx = list(fcr.index)
            fig.add_trace(go.Scatter(x=fx + fx[::-1], y=list(fcr["hi80"]) + list(fcr["lo80"])[::-1], fill="toself",
                                     fillcolor="rgba(19,168,158,0.16)", line=dict(width=0), name="Forecast 80% range", hoverinfo="skip"))
            fig.add_trace(go.Bar(x=fx, y=fcr["forecast"], name="Forecast revenue", marker=dict(color="rgba(19,168,158,0.75)", pattern_shape="/"),
                                 hovertemplate="%{x|%b %Y}<br>Forecast $%{y:,.0f}<extra></extra>"))
        fig.update_layout(title="Monthly revenue vs cost" + (" + forecast" if shown_fc else ""), barmode="overlay", yaxis_tickprefix="$",
                          yaxis_tickformat="~s")
        st.plotly_chart(style(fig, 380), width="stretch")
        if overlay and not shown_fc:
            st.caption("Forecast appears when the period ends at the latest month so it connects to actuals.")
        elif shown_fc:
            st.caption("Forecast revenue = forecast visits for the selected locations × recent revenue per visit for the selected service lines. "
                       "Shaded band is the 80% range of summed daily bounds (conservative).")
    with b:
        mix = cur.groupby("service_line")["revenue"].sum().reindex(SERVICE_LINES).dropna()
        fig = go.Figure(go.Pie(labels=mix.index, values=mix.values, hole=0.6, marker=dict(colors=PALETTE),
                               textinfo="percent", sort=False, hovertemplate="%{label}<br>$%{value:,.0f}<extra></extra>"))
        fig.update_layout(title="Revenue mix by service line", annotations=[dict(text=money(A["revenue"]), x=0.5, y=0.5, showarrow=False,
                                                                                  font=dict(size=20, color=NAVY))])
        st.plotly_chart(style(fig, 380), width="stretch")

    # ---------------------------------------------------------------- trends 2
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts.index, y=ts["margin_pct"], mode="lines+markers", name="Margin %", line=dict(color=TEAL, width=2.8),
                                 hovertemplate="%{x|%b %Y}<br>%{y:.1f}%<extra></extra>"))
        fig.update_layout(title="Operating margin % by month", yaxis_ticksuffix="%")
        st.plotly_chart(style(fig, 330, legend_bottom=False), width="stretch")
    with b:
        v = cur.groupby(["month", "service_line"])["visits"].sum().reset_index()
        fig = go.Figure()
        for i, sl in enumerate(SERVICE_LINES):
            d = v[v["service_line"] == sl]
            if len(d):
                fig.add_trace(go.Bar(x=d["month"], y=d["visits"], name=sl, marker_color=PALETTE[i]))
        fig.update_layout(title="Visits by service line", barmode="stack")
        st.plotly_chart(style(fig, 330), width="stretch")

    # ---------------------------------------------------------------- location comparison
    st.markdown("### Location comparison")
    L = cur.groupby("location")[["revenue", "total_cost", "margin", "visits"]].sum()
    L["margin_pct"] = L["margin"] / L["revenue"] * 100
    L = L.sort_values("revenue")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=L["revenue"], y=L.index, orientation="h", marker_color=BLUE,
                               text=[f"{money(r_)}  ·  {m_:.1f}% margin" for r_, m_ in zip(L["revenue"], L["margin_pct"])],
                               textposition="auto", insidetextanchor="start", textfont=dict(color="white")))
        fig.update_layout(title="Revenue and margin % by location", xaxis_tickprefix="$", xaxis_tickformat="~s")
        st.plotly_chart(style(fig, 320, legend_bottom=False), width="stretch")
    with b:
        h = cur.groupby(["location", "service_line"])[["revenue", "margin"]].sum()
        h["pct"] = h["margin"] / h["revenue"] * 100
        piv = h["pct"].unstack().reindex(index=[l for l in LOCATIONS if l in locs], columns=[s for s in SERVICE_LINES if s in sls])
        fig = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns), y=list(piv.index), colorscale="RdYlGn", zmid=piv.stack().mean() if piv.size else 0,
                                   text=piv.round(1).values, texttemplate="%{text}%", colorbar=dict(title="Margin %")))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Margin % - location × service line")
        st.plotly_chart(style(fig, 320, legend_bottom=False), width="stretch")

    best_l, worst_l = L["margin_pct"].idxmax(), L["margin_pct"].idxmin()
    chg = f"Revenue is <b>{_pct(A['revenue'], B['revenue']):+.1f}%</b> {plabel}, " if B else ""
    insight(f"{chg}with margin at <b>{A['margin_pct']:.1f}%</b>. <b>{best_l}</b> leads on margin ({L.loc[best_l, 'margin_pct']:.1f}%) while "
            f"<b>{worst_l}</b> trails ({L.loc[worst_l, 'margin_pct']:.1f}%) - the heatmap shows which service line to fix first. "
            f"The model expects <b>{money(fc_total)}</b> of revenue over the next 90 days for this selection.")

    # ---------------------------------------------------------------- drill-down
    st.markdown("### Drill-down")
    gb_map = {"Month": "month", "Location": "location", "Service line": "service_line"}
    gsel = st.multiselect("Group rows by", list(gb_map), default=["Location", "Service line"], key=f"{k}_gb")
    gcols = [gb_map[g] for g in gsel] or ["location"]

    def table(d: pd.DataFrame) -> pd.DataFrame:
        g = d.groupby(gcols)[["visits", "revenue", "total_cost", "margin"]].sum()
        g["margin_pct"] = g["margin"] / g["revenue"] * 100
        g["revenue_per_visit"] = g["revenue"] / g["visits"]
        return g

    T = table(cur)
    if B and "month" not in gcols:
        P = table(prior)
        T["revenue_vs_prior_pct"] = (T["revenue"] / P["revenue"].reindex(T.index) - 1) * 100
    T = T.sort_values("revenue", ascending=False).reset_index()
    if "month" in T.columns:
        T["month"] = T["month"].dt.strftime("%Y-%m")
    T = T.rename(columns={"month": "Month", "location": "Location", "service_line": "Service line", "visits": "Visits", "revenue": "Revenue",
                          "total_cost": "Total cost", "margin": "Margin", "margin_pct": "Margin %", "revenue_per_visit": "Revenue / visit",
                          "revenue_vs_prior_pct": "Revenue vs prior %"})
    fmt = {"Visits": "{:,.0f}", "Revenue": "${:,.0f}", "Total cost": "${:,.0f}", "Margin": "${:,.0f}", "Margin %": "{:.1f}%",
           "Revenue / visit": "${:,.0f}", "Revenue vs prior %": "{:+.1f}%"}
    sty = T.style.format({c: f for c, f in fmt.items() if c in T.columns}).map(_margin_color, subset=["Margin %"])
    st.dataframe(sty, width="stretch", hide_index=True, height=min(420, 38 + 35 * len(T)))
    st.download_button("Download this table (CSV)", T.to_csv(index=False).encode(), "kpi_drilldown.csv", "text/csv", key=f"{k}_dl")
    with st.expander("About this dashboard"):
        st.write("Synthetic monthly revenue, visits and costs for a 4-location practice across 4 service lines (Dec 2023 - Nov 2026). "
                 "Visits roll up from the same daily volume used by the Demand Forecasting demo, so the forecast overlay is consistent. "
                 "In a real engagement the data would flow from your EHR / billing / ERP system into a refreshed dashboard.")
