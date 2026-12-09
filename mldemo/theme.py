"""Shared look & feel: CSS, header, KPI cards, plotly styling."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

BRAND = "Lucid Path Advisory"
NAVY, TEAL, BLUE, AMBER, RED, GREEN, GREY = "#0B2545", "#13A89E", "#2F6FDE", "#F2A33A", "#E5484D", "#2FA36B", "#6B7A90"
PALETTE = [BLUE, TEAL, AMBER, "#8E5BD9", RED, "#3FB6E8", GREEN, "#C2547A"]

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1280px;}
.ml-hero {background: linear-gradient(120deg, #0B2545 0%, #134074 60%, #13A89E 140%); color: #fff; padding: 20px 26px;
          border-radius: 14px; margin-bottom: 14px;}
.ml-hero .brand {font-size: 12px; letter-spacing: .14em; text-transform: uppercase; opacity: .75; font-weight: 600;}
.ml-hero h1 {color: #fff; font-size: 27px; margin: 2px 0 4px 0; padding: 0; line-height: 1.2;}
.ml-hero p {margin: 0; opacity: .88; font-size: 14.5px;}
.ml-card {min-height: 104px; background: #fff; border: 1px solid #E3E8EF; border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.ml-card .lbl {font-size: 11.5px; text-transform: uppercase; letter-spacing: .07em; color: #6B7A90; font-weight: 600;}
.ml-card .val {font-size: 27px; font-weight: 700; color: #0B2545; line-height: 1.25; margin-top: 2px;}
.ml-card .sub {font-size: 12.5px; color: #6B7A90; margin-top: 2px;}
.ml-card .up {color: #2FA36B; font-weight: 600;} .ml-card .down {color: #E5484D; font-weight: 600;} .ml-card .flat {color:#6B7A90;font-weight:600;}
.ml-insight {background: #EEF7F6; border-left: 4px solid #13A89E; padding: 10px 14px; border-radius: 6px; font-size: 14px; color: #0B2545; margin: 6px 0 14px 0;}
.ml-insight b {color: #0B6E67;}
.ml-impact {background: linear-gradient(120deg,#F3F8FF,#EEF7F6); border: 1px solid #D5E3F5; border-radius: 14px; padding: 16px 20px;}
.ml-impact .big {font-size: 34px; font-weight: 800; color: #0B2545;}
.ml-seg {background: #fff; border: 1px solid #E3E8EF; border-top: 4px solid var(--c); border-radius: 12px; padding: 12px 14px; height: 100%;}
.ml-seg h4 {margin: 0 0 4px 0; color: #0B2545; font-size: 16px;} .ml-seg p {margin: 4px 0; font-size: 13.5px; color: #34425A;}
.ml-foot {color: #8794A8; font-size: 12px; text-align: center; margin-top: 26px;}
div[data-testid="stSidebar"] {background: #F5F8FC;}
h2, h3 {color: #0B2545;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="ml-hero"><div class="brand">{BRAND}</div><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def insight(text: str):
    st.markdown(f'<div class="ml-insight"><b>What this means for your business:</b> {text}</div>', unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", delta: float | None = None, delta_fmt: str = "{:+.1f}%",
         good_up: bool = True, delta_label: str = "vs prior period"):
    d_html = ""
    if delta is not None:
        cls = "flat" if abs(delta) < 1e-9 else ("up" if (delta > 0) == good_up else "down")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
        d_html = f'<div class="sub"><span class="{cls}">{arrow} {delta_fmt.format(delta)}</span> {delta_label}</div>'
    elif sub:
        d_html = f'<div class="sub">{sub}</div>'
    st.markdown(f'<div class="ml-card"><div class="lbl">{label}</div><div class="val">{value}</div>{d_html}</div>',
                unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 380, legend_bottom: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=70 if legend_bottom else 10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12.5, color="#1F2A44"),
        title=dict(font=dict(size=15, color=NAVY), x=0.01),
        colorway=PALETTE, hoverlabel=dict(bgcolor="white"),
    )
    if legend_bottom:
        has_xt = bool(fig.layout.xaxis.title.text)
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.2 if has_xt else -0.08, x=0),
                          margin=dict(l=10, r=10, t=40, b=110 if has_xt else 70))
    fig.update_xaxes(showgrid=False, linecolor="#D5DCE6")
    fig.update_yaxes(gridcolor="#EDF0F5", zeroline=False)
    return fig


def money(x: float, dec: int = 0) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1_000_000:
        return f"{sign}${x / 1e6:,.2f}M"
    if x >= 10_000 and dec == 0:
        return f"{sign}${x / 1e3:,.0f}K"
    return f"{sign}${x:,.{dec}f}"


def footer():
    st.markdown(f'<div class="ml-foot">{BRAND} · All data shown is synthetic and generated for demonstration. '
                f'Nothing leaves your browser session; no external APIs are used.</div>', unsafe_allow_html=True)
