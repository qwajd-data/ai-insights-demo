"""Client segmentation use case."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import datagen, segment
from .theme import AMBER, BLUE, GREEN, NAVY, PALETTE, RED, TEAL, card, hero, insight, money, style

SEG_COLORS = {"Champions": TEAL, "Steady Regulars": BLUE, "New & Warming Up": AMBER, "Lapsing / At Risk": RED}


@st.cache_data(show_spinner=False)
def _scan(df: pd.DataFrame):
    Xs, _ = segment.scale(df)
    return segment.k_scan(Xs)


@st.cache_data(show_spinner=False)
def _fit(df: pd.DataFrame, k: int):
    return segment.fit_segments(df, k)


def render():
    key = "seg"
    df = datagen.load("client_segments")
    hero("Client Segmentation",
         "Group clients by value and behavior with K-Means, so each group gets the right offer instead of one-size-fits-all marketing.")
    insight("A small share of clients usually drives most of the revenue, and another group is quietly drifting away. "
            "Segments tell you who to reward, who to nurture and who to win back - and what each group is worth.")
    scan = _scan(df)
    best_sil = int(scan.loc[scan["silhouette"].idxmax(), "k"])
    k = st.slider("Number of segments (K)", 2, 8, 4, key=f"{key}_k",
                  help="4 is the business-friendly default; the charts below show how well each K fits the data.")
    r = _fit(df, k)
    out, prof = r["df"], r["profile"]

    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Clients analysed", f"{len(df):,}", f"{len(segment.FEATURES)} behavior features")
    with c2: card("Segments", f"{k}", f"silhouette {r['silhouette']:.2f}")
    top = prof.index[0]
    with c3: card("Top segment's revenue share", f"{prof.loc[top, '% of revenue']:.0f}%", f"{top}: {prof.loc[top, '% of clients']:.0f}% of clients")
    risk = [i for i in prof.index if i.startswith("Lapsing")]
    with c4:
        if risk:
            card("Revenue at risk", money(prof.loc[risk[0], "revenue"]), f"{prof.loc[risk[0], 'clients']:.0f} lapsing clients")
        else:
            card("Total annual spend", money(df["annual_spend"].sum()), "all clients")

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=scan["k"], y=scan["inertia"], mode="lines+markers", name="Inertia (elbow)", line=dict(color=BLUE, width=2.5)))
        fig.add_trace(go.Scatter(x=scan["k"], y=scan["silhouette"], mode="lines+markers", name="Silhouette", yaxis="y2", line=dict(color=TEAL, width=2.5)))
        fig.add_vline(x=k, line_dash="dash", line_color=NAVY, annotation_text=f"K={k}")
        fig.update_layout(title="Choosing K: elbow & silhouette", xaxis_title="Number of segments (K)", yaxis_title="Inertia (lower = tighter)",
                          yaxis2=dict(title="Silhouette (higher = cleaner)", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(style(fig, 370), width="stretch")
        st.caption(f"Silhouette is highest at K={best_sil} (a coarse split into valuable vs the rest). K=4 is the next local peak and splits clients "
                   "into four groups that each need a different action - statistics and business sense together.")
    with b:
        fig = px.scatter(out, x="pc1", y="pc2", color="segment", color_discrete_map=SEG_COLORS, color_discrete_sequence=PALETTE,
                         hover_data={"client_id": True, "annual_spend": ":$,", "visits_12m": True, "days_since_last_visit": True, "pc1": False, "pc2": False},
                         opacity=0.75, category_orders={"segment": list(prof.index)})
        fig.update_traces(marker=dict(size=7, line=dict(width=0)))
        fig.update_layout(title=f"2D map of clients (PCA, {r['explained'].sum():.0%} of variation shown)", xaxis_title="Principal component 1", yaxis_title="Principal component 2", legend_title="")
        st.plotly_chart(style(fig, 370), width="stretch")
        st.caption("Each dot is a client. Principal Component Analysis squeezes 8 behavior columns onto 2 axes; tight, separated clouds mean distinct groups.")

    st.markdown("### Segment profiles")
    cols = st.columns(min(k, 4))
    for i, name in enumerate(prof.index):
        desc, action = r["info"][name]
        p = prof.loc[name]
        color = SEG_COLORS.get(name, PALETTE[(i + 4) % len(PALETTE)])
        with cols[i % len(cols)]:
            st.markdown(
                f'<div class="ml-seg" style="--c:{color}"><h4>{name}</h4>'
                f'<p><b>{p["clients"]:.0f}</b> clients ({p["% of clients"]:.0f}%) · <b>{p["% of revenue"]:.0f}%</b> of revenue</p>'
                f'<p>Avg spend <b>${p["annual_spend"]:,.0f}</b> · <b>{p["visits_12m"]:.1f}</b> visits · last seen <b>{p["days_since_last_visit"]:.0f}</b> days ago</p>'
                f'<p>{desc}</p><p><b>Suggested action:</b> {action}</p></div>', unsafe_allow_html=True)
        if (i + 1) % 4 == 0 and i + 1 < k:
            cols = st.columns(min(k - i - 1, 4))

    st.write("")
    a, b = st.columns([1.15, 1])
    with a:
        z = r["z"]
        fig = go.Figure(go.Heatmap(z=z.values, x=[segment.NICE[f].capitalize() for f in z.columns], y=list(z.index), colorscale="RdBu_r",
                                   zmid=0, text=z.round(1).values, texttemplate="%{text}", colorbar=dict(title="vs avg (σ)")))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Segment fingerprint (σ above/below the average client)")
        st.plotly_chart(style(fig, 330, legend_bottom=False), width="stretch")
    with b:
        tab = prof[["clients", "annual_spend", "visits_12m", "days_since_last_visit", "% of revenue"]].copy()
        tab.columns = ["Clients", "Avg spend $", "Visits/yr", "Days since visit", "% revenue"]
        st.markdown("**Segment averages**")
        st.dataframe(tab.style.format({"Clients": "{:.0f}", "Avg spend $": "${:,.0f}", "Visits/yr": "{:.1f}",
                                        "Days since visit": "{:.0f}", "% revenue": "{:.0f}%"}),
                     width="stretch")
    st.download_button("Download clients with segment labels (CSV)", out.drop(columns=["pc1", "pc2"]).to_csv(index=False).encode(),
                       "clients_segmented.csv", "text/csv", key=f"{key}_dl")
    insight("Instead of a single newsletter, you run four plays: reward the top group, grow the steady middle, onboard newcomers, and "
            "call the lapsing group this month - each with a measurable goal such as reactivation rate or revenue per client.")
