"""Demand forecasting use case."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import datagen, forecast
from .datagen import LOCATIONS
from .theme import AMBER, BLUE, GREY, NAVY, PALETTE, RED, TEAL, card, hero, insight, style


@st.cache_data(show_spinner="Backtesting 3 models on 3 rolling 90-day windows, then forecasting...")
def cached_forecast(daily: pd.DataFrame, locations: tuple):
    return forecast.run_forecast(daily, locations)


def render():
    k = "fc"
    daily = datagen.load("daily_volume")
    hero("Demand Forecasting",
         "Forecast daily appointment volume 90 days out so you can plan staffing, supplies and marketing before demand arrives.")
    insight("Overstaffing wastes payroll; understaffing loses patients and burns out your team. A forecast with an honest range "
            "tells you how many people to schedule next quarter and when to expect the winter surge.")
    loc = st.selectbox("Location", ["All locations"] + LOCATIONS, key=f"{k}_loc")
    locs = tuple(LOCATIONS) if loc == "All locations" else (loc,)
    r = cached_forecast(daily, locs)
    s, fc, bt, best = r["series"], r["forecast"], r["backtest"], r["best"]

    last90 = s.iloc[-90:].sum()
    ly_idx = pd.date_range(fc["date"].iloc[0] - pd.Timedelta(days=364), periods=90, freq="D")
    ly = s.reindex(ly_idx).sum()
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Next 90 days (forecast)", f"{fc['forecast'].sum():,.0f}", f"80% range {fc['lo80'].sum():,.0f} - {fc['hi80'].sum():,.0f}")
    with c2: card("vs same 90 days last year", f"{fc['forecast'].sum() / ly - 1:+.1%}", f"{ly:,.0f} visits then")
    with c3:
        pk = fc.loc[fc["forecast"].idxmax()]
        card("Busiest forecast day", f"{pk['forecast']:,.0f}", pk["date"].strftime("%a %b %d, %Y"))
    with c4: card("Best model (backtest)", f"{bt['Avg WAPE %'].loc[best]:.1f}% error", f"{best.split(' (')[0]} · WAPE on total volume")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        show_all = st.checkbox("Overlay the other models", value=False, key=f"{k}_all")
        hist = s.iloc[-210:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["hi95"], line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["lo95"], fill="tonexty", fillcolor="rgba(47,111,222,0.10)", line=dict(width=0),
                                 name="95% interval", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["hi80"], line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["lo80"], fill="tonexty", fillcolor="rgba(47,111,222,0.22)", line=dict(width=0),
                                 name="80% interval", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Actual", line=dict(color=NAVY, width=1.6)))
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], name=f"Forecast - {best.split(' (')[0]}", line=dict(color=BLUE, width=2.4)))
        if show_all:
            for i, m in enumerate(forecast.MODELS):
                if m != best:
                    fig.add_trace(go.Scatter(x=fc["date"], y=fc[m], name=m.split(" (")[0], line=dict(width=1.3, dash="dot", color=PALETTE[i + 2])))
        fig.add_vline(x=s.index[-1], line_dash="dash", line_color=GREY)
        fig.update_layout(title=f"90-day forecast of daily visits - {loc}", yaxis_title="Visits per day")
        st.plotly_chart(style(fig, 440), width="stretch")
    with right:
        st.markdown("**Backtest scorecard** (lower is better)")
        disp = bt.copy()
        disp.index = [m.split(" (")[0] for m in disp.index]
        disp.columns = [{"Avg MAPE %": "Avg MAPE", "Avg WAPE %": "Avg WAPE"}.get(c, c.replace(" MAPE %", "")) for c in disp.columns]
        sty = disp.style.format("{:.1f}").highlight_min(color="#D7F0EC", axis=0)
        st.dataframe(sty, width="stretch")
        st.caption("Each model is trained on history only, then asked to predict the next 90 days it has never seen - three times over "
                   "(rolling origin). MAPE = average % miss per day; WAPE = % miss on total volume. Daily MAPE is inflated by tiny Sunday volumes.")
        fp = r["fold_preds"][-1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fp["actual"].index, y=fp["actual"].values, name="Actual", line=dict(color=NAVY, width=1.6)))
        for i, m in enumerate(forecast.MODELS):
            fig.add_trace(go.Scatter(x=fp["actual"].index, y=fp[m], name=m.split(" (")[0], line=dict(width=1.4, color=PALETTE[i + 1 if i else 2]),
                                     visible=True if m in (best, forecast.MODELS[0]) else "legendonly"))
        fig.update_layout(title="Most recent backtest window (unseen data)")
        st.plotly_chart(style(fig, 270), width="stretch")

    m = fc.set_index("date")[["forecast", "lo80", "hi80"]].resample("MS").sum()
    m.index = m.index.strftime("%b %Y")
    m = m.round(0).astype(int)
    m.columns = ["Expected visits", "Low (80%)", "High (80%)"]
    st.markdown("**Monthly planning view** (sum of daily forecasts; low/high are summed daily bounds, so they are conservative)")
    st.dataframe(m.T, width="stretch")
    insight(f"Planning around the <b>{fc['forecast'].sum() / ly - 1:+.0%}</b> expected change vs last year and the winter peak lets you "
            "hire or schedule float staff early. The gradient-boosting model wins because it learns holidays and the yearly cycle that "
            "simple methods miss - the backtest proves that before you rely on it.")
    st.download_button("Download forecast (CSV)", fc.round(1).to_csv(index=False).encode(), "forecast_90d.csv", "text/csv", key=f"{k}_dl")
    with st.expander("Data & method"):
        st.write("Synthetic daily appointment counts for a 4-location practice (Dec 2023 - Nov 2026): growth trend, weekday pattern, "
                 "winter respiratory season and spring allergy bump, and US federal holidays. Models: seasonal-naive (repeat last week), "
                 "Holt-Winters exponential smoothing (statsmodels), and a gradient-boosted regressor on calendar, Fourier-season and "
                 "holiday features with a log-linear trend. Intervals come from the model's backtest error distribution.")
        st.dataframe(daily.tail(60), width="stretch", hide_index=True)
