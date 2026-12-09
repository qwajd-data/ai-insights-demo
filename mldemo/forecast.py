"""Daily volume forecasting: seasonal-naive vs Holt-Winters vs gradient boosting."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .datagen import us_holidays

HORIZON = 90
MODELS = ["Seasonal naive (last week)", "Holt-Winters (ETS)", "Gradient Boosting (calendar + trend)"]


def _hol_offset(dates: pd.DatetimeIndex) -> np.ndarray:
    hol = us_holidays().sort_values()
    out = np.full(len(dates), 9, dtype=int)
    for off in range(-3, 4):
        m = dates.isin(hol + pd.Timedelta(days=-off))  # day is `off` days from a holiday
        out = np.where(m & (out == 9), off, out)
    # exact holiday (off=0) must dominate
    out = np.where(dates.isin(hol), 0, out)
    return out


def _calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    doy = dates.dayofyear.to_numpy()
    f = {"dow": dates.dayofweek.to_numpy(), "month": dates.month.to_numpy(), "hol_off": _hol_offset(dates)}
    for k in (1, 2, 3):
        f[f"s{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        f[f"c{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    return pd.DataFrame(f, index=dates)


def seasonal_naive(train: pd.Series, h: int) -> np.ndarray:
    last = train.iloc[-7:].to_numpy()
    return np.array([last[i % 7] for i in range(h)], dtype=float)


def holt_winters(train: pd.Series, h: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(train.clip(lower=1).astype(float), trend="add", damped_trend=True, seasonal="mul",
                                   seasonal_periods=7, initialization_method="estimated").fit()
        return np.asarray(fit.forecast(h))


def gbm_forecast(train: pd.Series, h: int) -> np.ndarray:
    idx = train.index
    fut = pd.date_range(idx[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    cal_tr, cal_f = _calendar(idx), _calendar(fut)
    t_tr = np.arange(len(idx)).reshape(-1, 1)
    t_f = (np.arange(h) + len(idx)).reshape(-1, 1)
    ly = np.log(train.clip(lower=1).to_numpy(dtype=float))
    # stage 1: log-linear trend estimated jointly with yearly harmonics so seasonality does not bias the slope
    harm = [c for c in cal_tr.columns if c[0] in "sc"]
    lr = LinearRegression().fit(np.hstack([t_tr, cal_tr[harm].to_numpy()]), ly)
    slope, icpt = lr.coef_[0], lr.intercept_
    trend_tr = icpt + slope * t_tr[:, 0]
    trend_f = icpt + slope * t_f[:, 0]
    # stage 2: boosting learns everything else (weekday, season, holidays) on the detrended log target
    gbm = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=15,
                                        l2_regularization=1.0, random_state=0,
                                        categorical_features=[cal_tr.columns.get_loc("dow"), cal_tr.columns.get_loc("hol_off")])
    gbm.fit(cal_tr, ly - trend_tr)
    return np.exp(trend_f + gbm.predict(cal_f))


_FUNCS = {MODELS[0]: seasonal_naive, MODELS[1]: holt_winters, MODELS[2]: gbm_forecast}


def mape(actual, pred) -> float:
    actual = np.asarray(actual, float); pred = np.asarray(pred, float)
    return float(np.mean(np.abs(actual - pred) / np.maximum(actual, 1)) * 100)


def wape(actual, pred) -> float:
    actual = np.asarray(actual, float); pred = np.asarray(pred, float)
    return float(np.abs(actual - pred).sum() / actual.sum() * 100)


def run_forecast(daily: pd.DataFrame, locations: tuple[str, ...] | None = None, horizon: int = HORIZON, n_folds: int = 3):
    """Backtest 3 rolling 90-day folds, then forecast `horizon` days ahead.

    Returns dict(series, backtest(table), fold_preds, forecast(DataFrame), best, bands)
    """
    cols = list(locations) if locations else [c for c in daily.columns if c not in ("date", "total")]
    s = daily.set_index("date")[cols].sum(axis=1).astype(float)
    s.index = pd.DatetimeIndex(s.index, freq="D")
    n = len(s)
    rows, fold_preds, log_err = [], [], {m: [] for m in MODELS}
    for f in range(n_folds, 0, -1):
        cut = n - f * horizon
        tr, te = s.iloc[:cut], s.iloc[cut:cut + horizon]
        entry = {"fold": n_folds - f + 1, "start": te.index[0], "end": te.index[-1], "actual": te}
        for m in MODELS:
            p = _FUNCS[m](tr, horizon)
            entry[m] = p
            log_err[m].extend(np.log(np.maximum(te.to_numpy(), 1) / np.maximum(p, 1)).tolist())
            rows.append({"Model": m, "fold": n_folds - f + 1, "MAPE %": mape(te, p), "WAPE %": wape(te, p)})
        fold_preds.append(entry)
    bt = pd.DataFrame(rows)
    tab = bt.pivot(index="Model", columns="fold", values="MAPE %")
    tab.columns = [f"Fold {c} MAPE %" for c in tab.columns]
    tab["Avg MAPE %"] = tab.mean(axis=1)
    tab["Avg WAPE %"] = bt.groupby("Model")["WAPE %"].mean()
    tab = tab.loc[MODELS].sort_values("Avg MAPE %")
    best = tab.index[0]
    fut_idx = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    results = {}
    for m in MODELS:
        results[m] = _FUNCS[m](s, horizon)
    e = np.array(log_err[best])
    q = {k: np.quantile(e, v) for k, v in {"lo95": 0.025, "lo80": 0.10, "hi80": 0.90, "hi95": 0.975}.items()}
    pb = results[best]
    fc = pd.DataFrame({"date": fut_idx, "forecast": pb,
                       "lo80": pb * np.exp(q["lo80"]), "hi80": pb * np.exp(q["hi80"]),
                       "lo95": pb * np.exp(q["lo95"]), "hi95": pb * np.exp(q["hi95"])})
    for m in MODELS:
        fc[m] = results[m]
    return dict(series=s, backtest=tab, fold_preds=fold_preds, forecast=fc, best=best, locations=cols)
