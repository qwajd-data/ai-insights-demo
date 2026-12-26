"""Shared look and feel for the predictive-ML pages."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from lucidpath.brand import NAVY, PRIMARY
from lucidpath.styles import inject as inject_base
from lucidpath.styles import metric as lp_metric
from lucidpath.styles import note, page_header

TEAL, BLUE, AMBER, RED, GREEN, GREY = PRIMARY, "#2F6FDE", "#C4841D", "#C2414A", "#1F8A57", "#6B7A90"
PALETTE = [BLUE, TEAL, AMBER, "#8E5BD9", RED, "#3FB6E8", GREEN, "#C2547A"]

CSS = """
<style>
.ml-seg {background: #fff; border: 1px solid #D5E5E5; border-top: 3px solid var(--c); border-radius: 8px; padding: 0.75rem 0.85rem; height: 100%;}
.ml-seg h4 {margin: 0 0 0.25rem 0; color: #14213D; font-size: 0.98rem; font-weight: 650;}
.ml-seg p {margin: 0.25rem 0; font-size: 0.86rem; color: #34425A; line-height: 1.4;}
.ml-impact {background: #F3F7F7; border: 1px solid #D5E5E5; border-radius: 8px; padding: 0.9rem 1rem;}
.ml-impact .big {font-size: 1.7rem; font-weight: 650; color: #14213D; font-variant-numeric: tabular-nums;}
.ml-impact .lbl {font-size: 0.8rem; color: #4B5563; font-weight: 500;}
</style>
"""


def inject_css():
    inject_base()
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    page_header(title, subtitle)


def insight(text: str):
    note(text)


def card(label: str, value: str, sub: str = "", delta: float | None = None, delta_fmt: str = "{:+.1f}%",
         good_up: bool = True, delta_label: str = "vs prior period"):
    if delta is not None:
        cls = "flat" if abs(delta) < 1e-9 else ("up" if (delta > 0) == good_up else "down")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
        sub_html = f'<span class="{cls}">{arrow} {delta_fmt.format(delta)}</span> {delta_label}'
        st.markdown(
            f'<div class="lp-metric"><div class="lbl">{label}</div><div class="val">{value}</div>'
            f'<div class="sub">{sub_html}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        lp_metric(label, value, sub)


def style(fig: go.Figure, height: int = 380, legend_bottom: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=36, b=70 if legend_bottom else 10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12.5, color="#14213D"),
        title=dict(font=dict(size=14, color=NAVY), x=0.01),
        colorway=PALETTE, hoverlabel=dict(bgcolor="white"),
    )
    if legend_bottom:
        has_xt = bool(fig.layout.xaxis.title.text)
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.2 if has_xt else -0.08, x=0),
                          margin=dict(l=10, r=10, t=36, b=110 if has_xt else 70))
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
    st.caption("All data on this page is synthetic.")
