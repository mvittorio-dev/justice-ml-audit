"""Group fairness diagnostics for binary risk-assessment tools.

Reports, by group: base rate, selection rate, FPR, FNR, PPV, AUC and
calibration. When base rates differ, a calibrated score *cannot* also equalise
FPR and FNR across groups (Kleinberg et al., 2016; Chouldechova, 2017) — the
audit makes that trade-off visible rather than hiding it behind one metric.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def group_metrics(y_true, score, group, threshold=0.5):
    d = pd.DataFrame({"y": np.asarray(y_true).astype(int), "s": score, "g": group})
    d["pred"] = (d["s"] >= threshold).astype(int)
    rows = []
    for g, x in d.groupby("g"):
        tp = ((x.pred == 1) & (x.y == 1)).sum(); fp = ((x.pred == 1) & (x.y == 0)).sum()
        fn = ((x.pred == 0) & (x.y == 1)).sum(); tn = ((x.pred == 0) & (x.y == 0)).sum()
        rows.append({"group": g, "n": len(x), "base_rate": x.y.mean(), "selection_rate": x.pred.mean(),
                     "FPR": fp / max(fp + tn, 1), "FNR": fn / max(fn + tp, 1), "PPV": tp / max(tp + fp, 1),
                     "AUC": roc_auc_score(x.y, x.s) if x.y.nunique() == 2 else np.nan})
    t = pd.DataFrame(rows).set_index("group")
    ref = t["selection_rate"].max()
    t["disparate_impact_ratio"] = t["selection_rate"] / ref
    return t


def calibration_by_group(y_true, score, group, bins=10):
    d = pd.DataFrame({"y": y_true, "s": score, "g": group})
    d["bin"] = pd.cut(d["s"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return d.groupby(["g", "bin"], observed=True).agg(mean_score=("s", "mean"), observed=("y", "mean"),
                                                      n=("y", "size")).reset_index()
