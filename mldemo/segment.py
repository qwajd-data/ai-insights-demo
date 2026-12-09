"""Client segmentation with K-Means + plain-English segment profiles."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["annual_spend", "visits_12m", "avg_ticket", "tenure_months", "days_since_last_visit",
            "referrals", "on_time_payment_pct", "service_lines_used"]
NICE = {"annual_spend": "annual spend", "visits_12m": "visit frequency", "avg_ticket": "ticket size",
        "tenure_months": "tenure", "days_since_last_visit": "time since last visit", "referrals": "referrals",
        "on_time_payment_pct": "on-time payment", "service_lines_used": "service-line breadth"}

# (name, scoring weights on z-scored centroids, plain-English description, suggested action)
ARCHETYPES = [
    ("Champions", {"annual_spend": 1, "visits_12m": 1, "referrals": 1, "days_since_last_visit": -0.7},
     "Your highest-value clients: they visit often, spend the most and send you referrals.",
     "Protect and reward: priority scheduling, a referral bonus, and a named point of contact."),
    ("Steady Regulars", {"tenure_months": 1, "on_time_payment_pct": 0.8, "visits_12m": 0.4, "days_since_last_visit": -0.3},
     "Long-tenured, reliable and pay on time. Moderate spend with room to grow.",
     "Grow wallet share: bundle an extra service line and offer annual plans or memberships."),
    ("New & Warming Up", {"tenure_months": -1, "days_since_last_visit": -0.5, "visits_12m": -0.2},
     "Recently acquired clients who are still engaged. Their habits are not set yet.",
     "Onboard well: a 30/60/90-day check-in sequence and a second-visit incentive."),
    ("Lapsing / At Risk", {"days_since_last_visit": 1, "visits_12m": -0.8, "annual_spend": -0.4, "on_time_payment_pct": -0.4},
     "Used to come in but have gone quiet. Low activity and a long gap since their last visit.",
     "Win back: a personal outreach campaign and a limited-time returning-client offer before they churn."),
]


def scale(df: pd.DataFrame, feats=None):
    feats = feats or FEATURES
    sc = StandardScaler()
    return sc.fit_transform(df[feats]), sc


def k_scan(Xs: np.ndarray, ks=range(2, 9), seed=7) -> pd.DataFrame:
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(silhouette_score(Xs, km.labels_))})
    return pd.DataFrame(rows)


def fit_segments(df: pd.DataFrame, k: int, feats=None, seed=7) -> dict:
    feats = feats or FEATURES
    Xs, _ = scale(df, feats)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
    labels = km.labels_
    cent_z = pd.DataFrame(km.cluster_centers_, columns=feats)
    # map clusters -> archetype names by best total fit (Hungarian assignment)
    score = np.zeros((k, len(ARCHETYPES)))
    for i in range(k):
        for j, (_, w, _, _) in enumerate(ARCHETYPES):
            score[i, j] = sum(wt * cent_z.loc[i, f] for f, wt in w.items() if f in feats)
    rows, cols = linear_sum_assignment(-score)
    names, desc, action = {}, {}, {}
    for r, c in zip(rows, cols):
        names[r], desc[r], action[r] = ARCHETYPES[c][0], ARCHETYPES[c][2], ARCHETYPES[c][3]
    for i in range(k):  # extra clusters beyond the 4 archetypes: describe from data
        if i not in names:
            z = cent_z.loc[i].sort_values()
            hi = [NICE.get(f, f) for f in z.index[::-1][:2]]; lo = [NICE.get(f, f) for f in z.index[:1]]
            names[i] = f"Segment {i + 1}"
            desc[i] = f"Distinguished by high {hi[0]} and {hi[1]}, with low {lo[0]}."
            action[i] = "Review this niche group with the team and test a targeted offer."
    # unique names if archetype reused (k<4 never reuses; guard anyway)
    out = df.copy()
    out["segment"] = [names[l] for l in labels]
    pca = PCA(n_components=2, random_state=0).fit(Xs)
    pc = pca.transform(Xs)
    out["pc1"], out["pc2"] = pc[:, 0], pc[:, 1]
    prof = out.groupby("segment").agg(
        clients=("client_id", "count"),
        **{f: (f, "mean") for f in feats},
        revenue=("annual_spend", "sum"),
    )
    prof["% of clients"] = prof["clients"] / len(out) * 100
    prof["% of revenue"] = prof["revenue"] / out["annual_spend"].sum() * 100
    prof = prof.sort_values("annual_spend", ascending=False)
    z = pd.DataFrame(cent_z.values, columns=feats, index=[names[i] for i in range(k)]).loc[prof.index]
    info = {names[i]: (desc[i], action[i]) for i in range(k)}
    return dict(df=out, profile=prof, z=z, info=info, silhouette=float(silhouette_score(Xs, labels)),
                explained=pca.explained_variance_ratio_, feats=feats)
