"""Classification helpers: pipelines, metrics, importance, CSV upload prep."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return num, cat


def _pre(num, cat, scale: bool) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])


def make_models(num, cat, seed=42) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([("pre", _pre(num, cat, True)),
                                         ("m", LogisticRegression(max_iter=2000, C=1.0))]),
        "Random Forest": Pipeline([("pre", _pre(num, cat, False)),
                                   ("m", RandomForestClassifier(n_estimators=250, min_samples_leaf=4, max_features="sqrt",
                                                                n_jobs=-1, random_state=seed))]),
        "Gradient Boosting": Pipeline([("pre", _pre(num, cat, False)),
                                       ("m", HistGradientBoostingClassifier(max_iter=160, learning_rate=0.05, max_leaf_nodes=12,
                                                                            l2_regularization=1.0, min_samples_leaf=25,
                                                                            random_state=seed))]),
    }


@dataclass
class TrainResult:
    models: dict
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    proba: dict = field(default_factory=dict)
    auc: dict = field(default_factory=dict)
    features: list = field(default_factory=list)
    num_cols: list = field(default_factory=list)
    cat_cols: list = field(default_factory=list)

    @property
    def best(self) -> str:
        return max(self.auc, key=self.auc.get)


def train_all(X: pd.DataFrame, y: np.ndarray, seed=42, test_size=0.25) -> TrainResult:
    num, cat = split_columns(X)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    models = make_models(num, cat, seed)
    res = TrainResult(models, Xtr, Xte, np.asarray(ytr), np.asarray(yte), features=list(X.columns), num_cols=num, cat_cols=cat)
    for name, mdl in models.items():
        mdl.fit(Xtr, ytr)
        p = mdl.predict_proba(Xte)[:, 1]
        res.proba[name] = p
        res.auc[name] = float(roc_auc_score(yte, p))
    return res


def metrics_at(y_true, proba, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    return {
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
    }


def metrics_table(res: TrainResult, thr: float) -> pd.DataFrame:
    rows = []
    for name in res.models:
        m = metrics_at(res.y_test, res.proba[name], thr)
        rows.append({"Model": name, "AUC": res.auc[name], **m})
    return pd.DataFrame(rows)


def roc_points(y_true, proba):
    fpr, tpr, _ = roc_curve(y_true, proba)
    return fpr, tpr


def conf_matrix(y_true, proba, thr: float):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def perm_importance(model, X_test, y_test, n_repeats=6, seed=0) -> pd.DataFrame:
    r = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=n_repeats, random_state=seed, n_jobs=1)
    df = pd.DataFrame({"feature": X_test.columns, "importance": r.importances_mean, "std": r.importances_std})
    return df.sort_values("importance", ascending=True).reset_index(drop=True)


def business_impact(conf, monthly_volume, value_per_event, cost_per_action, success_rate) -> dict:
    """Scale the test-set confusion matrix to a monthly volume."""
    tn, fp, fn, tp = conf
    n = tn + fp + fn + tp
    s = monthly_volume / n
    flagged = (tp + fp) * s
    caught = tp * s
    prevented = caught * success_rate
    gross = prevented * value_per_event
    cost = flagged * cost_per_action
    # reference: act on everyone
    all_events = (fn + tp) * s
    all_net = all_events * success_rate * value_per_event - monthly_volume * cost_per_action
    return dict(flagged=flagged, caught=caught, missed=fn * s, prevented=prevented, gross=gross, cost=cost,
                net=gross - cost, all_net=all_net, base_events=all_events)


# ------------------------------------------------------------ CSV upload
def prepare_upload(df: pd.DataFrame, target: str, positive=None, max_rows=30000, max_levels=25):
    """Return (X, y, notes) with auto-handled types. Raises ValueError for unusable targets."""
    notes = []
    d = df.copy()
    d = d.dropna(subset=[target])
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=0)
        notes.append(f"Sampled {max_rows:,} rows for speed.")
    levels = d[target].nunique()
    if levels != 2:
        raise ValueError(f"Target '{target}' has {levels} distinct values - pick a column with exactly 2 (yes/no, 0/1, etc.).")
    uniq = sorted(d[target].unique(), key=lambda v: str(v))
    if positive is None:
        positive = uniq[-1]
    y = (d[target] == positive).astype(int).to_numpy()
    X = d.drop(columns=[target])
    keep = {}
    for c in X.columns:
        s = X[c]
        if s.isna().mean() > 0.6:
            notes.append(f"Dropped '{c}' (>60% missing).")
            continue
        if pd.api.types.is_bool_dtype(s):
            keep[c] = s.astype(int)
            continue
        if pd.api.types.is_numeric_dtype(s):
            if s.nunique() <= 1:
                continue
            if s.nunique() == len(s) and (s.diff().dropna() == 1).all():  # row index
                notes.append(f"Dropped '{c}' (looks like a row counter).")
                continue
            keep[c] = s
            continue
        # object / string
        parsed = None
        if s.nunique() > 20:
            try:
                parsed = pd.to_datetime(s, errors="coerce")
                if parsed.notna().mean() < 0.9:
                    parsed = None
            except Exception:
                parsed = None
        if parsed is not None:
            keep[f"{c}_month"] = parsed.dt.month
            keep[f"{c}_dayofweek"] = parsed.dt.dayofweek
            notes.append(f"Expanded date column '{c}' into month and day-of-week.")
            continue
        if s.nunique() > 0.9 * len(s) and s.nunique() > max_levels:
            notes.append(f"Dropped '{c}' (looks like an ID - almost every value is unique).")
            continue
        if s.nunique() <= 1:
            continue
        top = s.astype(str).value_counts().index[:max_levels]
        keep[c] = s.astype(str).where(s.astype(str).isin(top), "Other")
        if s.nunique() > max_levels:
            notes.append(f"Grouped rare values of '{c}' into 'Other'.")
    X = pd.DataFrame(keep).reset_index(drop=True)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns after cleaning.")
    notes.append(f"Using {X.shape[1]} feature columns; positive class = '{positive}' ({y.mean():.1%} of rows).")
    return X, y, notes
