"""Synthetic datasets for the predictive ML demos.

Everything here is fabricated with a seeded random generator - no real people,
patients, companies or equipment. Signals are deliberately realistic (noisy,
partly nonlinear) so model metrics look like real-world results, not toy 99%s.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

LOCATIONS = ["Heights", "Sugar Land", "Katy", "Woodlands"]
SERVICE_LINES = ["Primary Care", "Urgent Care", "Diagnostics", "Telehealth"]

# ---------------------------------------------------------------- helpers
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(logit_wo_intercept: np.ndarray, target_rate: float) -> float:
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(logit_wo_intercept + mid).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


# ------------------------------------------------------- 1. clinic no-shows
def make_noshow(n: int = 3000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lead = np.clip(rng.gamma(2.0, 7.0, n), 0, 90).round().astype(int)
    prior = rng.poisson(np.clip(rng.gamma(1.2, 0.5, n), 0.02, 4))
    age_band = rng.choice(["18-29", "30-44", "45-64", "65+"], n, p=[0.22, 0.30, 0.30, 0.18])
    insurance = rng.choice(["Commercial", "Medicare", "Medicaid", "Self-pay"], n, p=[0.48, 0.22, 0.17, 0.13])
    dow = rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri"], n, p=[0.22, 0.20, 0.20, 0.19, 0.19])
    hour = rng.choice(np.arange(8, 18), n, p=np.array([9, 11, 12, 11, 8, 8, 11, 11, 10, 9]) / 100)
    sms = rng.binomial(1, 0.62, n)
    distance = np.round(np.clip(rng.gamma(2.0, 4.0, n), 0.3, 45), 1)
    location = rng.choice(LOCATIONS, n, p=[0.32, 0.26, 0.24, 0.18])
    visit_type = rng.choice(["Follow-up", "New Patient", "Annual Physical", "Sick Visit"], n, p=[0.40, 0.18, 0.22, 0.20])

    z = (
        0.030 * lead
        + 0.55 * prior
        + pd.Series(age_band).map({"18-29": 0.55, "30-44": 0.20, "45-64": 0.0, "65+": -0.45}).to_numpy()
        + pd.Series(insurance).map({"Commercial": 0.0, "Medicare": -0.20, "Medicaid": 0.50, "Self-pay": 0.75}).to_numpy()
        + pd.Series(dow).map({"Mon": 0.20, "Tue": 0.0, "Wed": -0.05, "Thu": 0.0, "Fri": 0.40}).to_numpy()
        + np.where(hour <= 8, 0.20, 0) + np.where(hour >= 16, 0.30, 0)
        - 0.75 * sms
        + 0.045 * np.minimum(distance, 25)
        + pd.Series(location).map({"Heights": 0.25, "Sugar Land": -0.10, "Katy": 0.05, "Woodlands": -0.15}).to_numpy()
        + pd.Series(visit_type).map({"Follow-up": 0.0, "New Patient": 0.30, "Annual Physical": -0.15, "Sick Visit": 0.25}).to_numpy()
        + 0.45 * (sms == 0) * (lead > 21)  # no reminder + long wait = worst case
        + rng.normal(0, 0.45, n)  # unobserved factors (weather, traffic, childcare...)
    )
    z = 1.35 * z
    z = z + _calibrate_intercept(z, 0.19)
    y = rng.binomial(1, _sigmoid(z))
    start = pd.Timestamp("2025-06-01")
    dates = start + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    df = pd.DataFrame({
        "appointment_id": [f"APT{100000 + i}" for i in range(n)],
        "lead_time_days": lead,
        "prior_no_shows": prior,
        "age_band": age_band,
        "insurance_type": insurance,
        "day_of_week": dow,
        "appointment_hour": hour,
        "sms_reminder": sms,
        "distance_miles": distance,
        "location": location,
        "visit_type": visit_type,
        "no_show": y,
    })
    return df


# ------------------------------------------------- 2. predictive maintenance
def make_maintenance(n: int = 5000, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    atype = rng.choice(["Pump", "Compressor"], n, p=[0.6, 0.4])
    is_comp = (atype == "Compressor").astype(float)
    n_assets = 120
    asset_idx = rng.integers(1, n_assets + 1, n)
    runtime = np.round(rng.uniform(150, 9500, n))
    since_service = np.round(rng.uniform(1, 365, n))
    age = np.round(rng.uniform(0.5, 18, n), 1)
    wear = 0.0004 * (runtime / 1.0) + 0.004 * since_service  # hidden degradation proxy
    vib = np.clip(rng.lognormal(np.log(2.6) + 0.15 * (wear - wear.mean()) / wear.std(), 0.38, n) + 0.4 * is_comp, 0.3, 14)
    temp = rng.normal(74 + 8 * is_comp + 2.2 * (wear - wear.mean()) / wear.std(), 7.5, n)
    nominal = 380 + 230 * is_comp
    pressure = rng.normal(nominal, 38, n)

    z = (
        0.20 * (vib - 3.0)
        + 1.6 * (vib > 6.0)
        + 0.015 * (temp - 80)
        + 1.2 * (temp > 95)
        + 1.5 * (since_service > 240) + 0.002 * since_service
        + 0.00008 * runtime
        + 0.35 * (np.abs(pressure - nominal) > 70)
        + 1.6 * ((vib > 4.5) & (temp > 88))   # interaction trees can find, linear models cannot
        + 0.04 * age
        + 0.25 * is_comp
        + rng.normal(0, 0.40, n)
    )
    z = 1.9 * z
    z = z + _calibrate_intercept(z, 0.085)
    y = rng.binomial(1, _sigmoid(z))
    ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 330 * 24, n), unit="h")
    df = pd.DataFrame({
        "reading_id": [f"R{500000 + i}" for i in range(n)],
        "asset_id": [("PMP-" if t == "Pump" else "CMP-") + f"{a:03d}" for t, a in zip(atype, asset_idx)],
        "timestamp": ts.floor("h"),
        "equipment_type": atype,
        "asset_age_years": age,
        "vibration_mm_s": np.round(vib, 2),
        "temperature_c": np.round(temp, 1),
        "pressure_psi": np.round(pressure, 0),
        "runtime_hours": runtime.astype(int),
        "days_since_service": since_service.astype(int),
        "failure_within_7d": y,
    })
    return df.sort_values("timestamp").reset_index(drop=True)


# ----------------------------------------------- 3. daily volume (forecast)
def us_holidays(start="2023-01-01", end="2027-12-31") -> pd.DatetimeIndex:
    from pandas.tseries.holiday import USFederalHolidayCalendar

    return USFederalHolidayCalendar().holidays(start=start, end=end)


def make_daily_volume(seed: int = 5, start="2023-12-01", end="2026-11-30") -> pd.DataFrame:
    """Daily appointments per location (wide format) for a 4-location practice."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    t = np.arange(len(dates))
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    weekly = np.array([1.18, 1.08, 1.04, 1.02, 0.96, 0.42, 0.14])[dow]
    # winter respiratory season peak (Jan) + smaller spring allergy bump + summer dip
    yearly = (1 + 0.16 * np.cos(2 * np.pi * (doy - 15) / 365.25)
              + 0.05 * np.cos(2 * np.pi * (doy - 105) / 182.6)
              - 0.04 * np.exp(-((doy - 200) ** 2) / (2 * 25 ** 2)))
    hol = us_holidays()
    is_hol = dates.isin(hol)
    near = np.zeros(len(dates))
    for h in hol:  # day before / after a holiday is soft
        for off, f in ((-1, 0.9), (1, 0.88)):
            idx = (dates == h + pd.Timedelta(days=off))
            near[idx] = np.where(near[idx] == 0, 1 - f, near[idx])
    hol_mult = np.where(is_hol, 0.22, 1.0) * (1 - near)

    base = {"Heights": 70, "Sugar Land": 55, "Katy": 46, "Woodlands": 40}
    growth = {"Heights": 0.04, "Sugar Land": 0.07, "Katy": 0.16, "Woodlands": 0.09}  # annual
    out = {"date": dates}
    for loc in LOCATIONS:
        trend = base[loc] * np.exp(growth[loc] * t / 365.25)
        if loc == "Katy":  # new site still ramping up
            trend = trend * (0.55 + 0.45 * np.minimum(1, t / 500))
        mu = trend * weekly * yearly * hol_mult
        # overdispersed counts (negative binomial via gamma-poisson)
        lam = rng.gamma(shape=40, scale=mu / 40)
        out[loc] = rng.poisson(lam)
    df = pd.DataFrame(out)
    df["total"] = df[LOCATIONS].sum(axis=1)
    return df


# --------------------------------------------- 5. monthly KPI (BI dashboard)
def make_kpi(daily: pd.DataFrame, seed: int = 9) -> pd.DataFrame:
    """Monthly revenue / visits / cost by location x service line.

    Visits tie back to the same daily volume used by the forecasting demo, so
    the forecast can be overlaid on revenue consistently.
    """
    rng = np.random.default_rng(seed)
    d = daily.copy()
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    monthly = d.groupby("month")[LOCATIONS].sum()
    months = monthly.index
    n_m = len(months)
    rev_per_visit = {"Primary Care": 158, "Urgent Care": 214, "Diagnostics": 126, "Telehealth": 82}
    var_cost = {"Primary Care": 0.50, "Urgent Care": 0.57, "Diagnostics": 0.47, "Telehealth": 0.36}
    fixed = {"Heights": 74000, "Sugar Land": 66000, "Katy": 64000, "Woodlands": 58000}
    rows = []
    for mi, m in enumerate(months):
        frac = mi / (n_m - 1)
        base_share = np.array([0.43 - 0.06 * frac, 0.27 + 0.0 * frac, 0.20 + 0.0 * frac, 0.10 + 0.06 * frac])
        # urgent care leans seasonal (winter)
        base_share[1] *= 1 + 0.18 * np.cos(2 * np.pi * (m.dayofyear - 15) / 365.25)
        for loc in LOCATIONS:
            sh = base_share * rng.normal(1, 0.03, 4)
            if loc == "Woodlands":
                sh[3] *= 1.25
            if loc == "Katy":
                sh[0] *= 1.1
            sh = sh / sh.sum()
            v_tot = int(monthly.loc[m, loc])
            v = rng.multinomial(v_tot, sh)
            price_idx = 1.03 ** (mi / 12)  # annual price / payer-mix improvement
            line_rev = []
            for sl, vi in zip(SERVICE_LINES, v):
                rev = vi * rev_per_visit[sl] * price_idx * rng.normal(1, 0.025)
                line_rev.append(rev)
            line_rev = np.array(line_rev)
            fixed_m = fixed[loc] * (1.025 ** (mi / 12)) * rng.normal(1, 0.015)
            for sl, vi, rev in zip(SERVICE_LINES, v, line_rev):
                direct = rev * var_cost[sl] * rng.normal(1, 0.025)
                overhead = fixed_m * (vi / max(v.sum(), 1))
                rows.append((m, loc, sl, int(vi), round(rev, 2), round(direct, 2), round(overhead, 2)))
    k = pd.DataFrame(rows, columns=["month", "location", "service_line", "visits", "revenue", "direct_cost", "overhead_cost"])
    k["total_cost"] = (k["direct_cost"] + k["overhead_cost"]).round(2)
    k["margin"] = (k["revenue"] - k["total_cost"]).round(2)
    return k


# ----------------------------------------------------- 4. client segments
def make_clients(n: int = 800, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    grp = rng.choice(4, n, p=[0.14, 0.34, 0.24, 0.28])  # champions, steady, new, lapsing (latent)
    spend = np.empty(n); visits = np.empty(n); tenure = np.empty(n)
    recency = np.empty(n); referrals = np.empty(n); ontime = np.empty(n); lines = np.empty(n)
    for g in range(4):
        m = grp == g
        k = m.sum()
        if g == 0:
            visits[m] = rng.poisson(15, k) + 6
            tenure[m] = rng.gamma(6, 7, k) + 18
            recency[m] = rng.gamma(2, 10, k)
            referrals[m] = rng.poisson(3.2, k)
            ontime[m] = np.clip(rng.normal(0.96, 0.04, k), 0.6, 1)
            lines[m] = rng.integers(3, 5, k)
            spend[m] = visits[m] * rng.lognormal(np.log(205), 0.25, k)
        elif g == 1:
            visits[m] = rng.poisson(6.5, k) + 2
            tenure[m] = rng.gamma(7, 8, k) + 30
            recency[m] = rng.gamma(2.5, 20, k)
            referrals[m] = rng.poisson(0.9, k)
            ontime[m] = np.clip(rng.normal(0.93, 0.07, k), 0.5, 1)
            lines[m] = rng.integers(1, 4, k)
            spend[m] = visits[m] * rng.lognormal(np.log(150), 0.22, k)
        elif g == 2:
            visits[m] = rng.poisson(2.8, k) + 1
            tenure[m] = rng.gamma(2, 2.5, k) + 1
            recency[m] = rng.gamma(2, 14, k)
            referrals[m] = rng.poisson(0.35, k)
            ontime[m] = np.clip(rng.normal(0.85, 0.12, k), 0.3, 1)
            lines[m] = rng.integers(1, 3, k)
            spend[m] = visits[m] * rng.lognormal(np.log(140), 0.28, k)
        else:
            visits[m] = rng.poisson(1.6, k) + 1
            tenure[m] = rng.gamma(5, 8, k) + 8
            recency[m] = rng.gamma(6, 40, k) + 120
            referrals[m] = rng.poisson(0.2, k)
            ontime[m] = np.clip(rng.normal(0.74, 0.16, k), 0.2, 1)
            lines[m] = rng.integers(1, 3, k)
            spend[m] = visits[m] * rng.lognormal(np.log(130), 0.30, k)
    df = pd.DataFrame({
        "client_id": [f"CL{3000 + i}" for i in range(n)],
        "annual_spend": spend.round(0).astype(int),
        "visits_12m": visits.astype(int),
        "avg_ticket": (spend / visits).round(0).astype(int),
        "tenure_months": tenure.round(0).astype(int),
        "days_since_last_visit": np.minimum(recency, 540).round(0).astype(int),
        "referrals": referrals.astype(int),
        "on_time_payment_pct": (ontime * 100).round(0).astype(int),
        "service_lines_used": lines.astype(int),
    })
    return df


# ------------------------------------------------------------------ main
def generate_all(write: bool = True) -> dict[str, pd.DataFrame]:
    daily = make_daily_volume()
    sets = {
        "noshow_appointments": make_noshow(),
        "equipment_readings": make_maintenance(),
        "daily_volume": daily,
        "kpi_monthly": make_kpi(daily),
        "client_segments": make_clients(),
    }
    if write:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for k, v in sets.items():
            v.to_csv(DATA_DIR / f"{k}.csv", index=False)
    return sets


def load(name: str) -> pd.DataFrame:
    """Load a dataset from data/ (regenerating it deterministically if absent)."""
    p = DATA_DIR / f"{name}.csv"
    if not p.exists():
        generate_all(write=True)
    df = pd.read_csv(p)
    for c in ("date", "month", "timestamp"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


if __name__ == "__main__":
    for k, v in generate_all().items():
        print(f"{k:24s} {v.shape}")
