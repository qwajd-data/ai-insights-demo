"""Print / save model metrics for every use case (default thresholds)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from mldemo import clf, datagen, forecast, segment
from mldemo.page_clf import MAINT, NOSHOW

out = []
for cfg in (NOSHOW, MAINT):
    df = datagen.load(cfg["dataset"])
    X = df.drop(columns=[cfg["target"]] + cfg["drop"]); y = df[cfg["target"]].to_numpy()
    r = clf.train_all(X, y)
    thr = cfg["default_thr"]
    out.append(f"## {cfg['title']}  (n={len(df):,}, event rate {y.mean():.1%}, threshold {thr})")
    out.append(clf.metrics_table(r, thr).round(3).to_markdown(index=False))
    imp = clf.perm_importance(r.models[r.best], r.X_test, r.y_test).iloc[::-1].head(4)
    out.append("Top drivers (" + r.best + "): " + ", ".join(f"{a} ({b:.3f})" for a, b in zip(imp.feature, imp.importance)))
    im = cfg["impact"]
    bi = clf.business_impact(clf.conf_matrix(r.y_test, r.proba[r.best], thr), im["volume"], im["value"], im["cost"], im["success"])
    out.append(f"Default business impact ({r.best}): net ${bi['net']:,.0f}/mo; blanket approach ${bi['all_net']:,.0f}/mo\n")
daily = datagen.load("daily_volume")
for locs, label in ((None, "All locations"), (("Katy",), "Katy")):
    r = forecast.run_forecast(daily, locs)
    out.append(f"## Forecast backtest - {label} (3 rolling 90-day folds)")
    out.append(r["backtest"].round(2).to_markdown())
    out.append("")
d = datagen.load("client_segments")
Xs, _ = segment.scale(d)
out.append("## Segmentation")
out.append(segment.k_scan(Xs).round(3).to_markdown(index=False))
r = segment.fit_segments(d, 4)
out.append("\nK=4 silhouette %.3f" % r["silhouette"])
out.append(r["profile"][["clients", "annual_spend", "visits_12m", "days_since_last_visit", "% of clients", "% of revenue"]].round(1).to_markdown())
txt = "\n".join(out)
print(txt)
(Path(__file__).resolve().parent.parent / "metrics_report.md").write_text("# Model metrics (synthetic data)\n\n" + txt + "\n")
