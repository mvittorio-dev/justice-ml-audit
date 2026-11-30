"""Hotspot forecasting and its standard evaluation metrics.

PAI (Chainey et al., 2008) = (% of crimes in the flagged area) / (% of area flagged).
PEI (Hunt, 2016) = crimes captured / maximum crimes capturable with the same area.
"""
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingRegressor


def grid_counts(events, n, period_col="week", periods=None):
    """events: DataFrame with integer ``row, col`` cells and a period column → array (T, n, n)."""
    periods = periods if periods is not None else int(events[period_col].max()) + 1
    out = np.zeros((periods, n, n))
    np.add.at(out, (events[period_col].to_numpy(), events["row"].to_numpy(), events["col"].to_numpy()), 1)
    return out


def kde_surface(counts_2d, bandwidth_cells=1.5):
    return ndimage.gaussian_filter(np.asarray(counts_2d, float), bandwidth_cells)


def _top_mask(score, area_frac):
    k = max(int(round(area_frac * score.size)), 1)
    thr = np.partition(score.ravel(), -k)[-k]
    m = score >= thr
    if m.sum() > k:  # break ties deterministically
        idx = np.flatnonzero(m.ravel())[k:]; m.flat[idx] = False
    return m


def pai(score, observed, area_frac=0.05):
    m = _top_mask(score, area_frac)
    hit = observed[m].sum() / max(observed.sum(), 1)
    return float(hit / (m.sum() / m.size))


def pei(score, observed, area_frac=0.05):
    m = _top_mask(score, area_frac)
    best = np.sort(observed.ravel())[::-1][: m.sum()].sum()
    return float(observed[m].sum() / best) if best > 0 else np.nan


def _lag_features(C, t):
    feats = [C[t - 1], C[max(t - 4, 0):t].sum(0), C[max(t - 52, 0):t].sum(0),
             kde_surface(C[max(t - 4, 0):t].sum(0), 1.5), kde_surface(C[max(t - 52, 0):t].sum(0), 3)]
    return np.stack([f.ravel() for f in feats], 1)


def evaluate_hotspot_methods(C, first_test=60, area_frac=0.05, train_window=40):
    """Rolling one-step-ahead comparison of: last-period counts, long-term KDE and a
    gradient-boosting model on lagged/smoothed counts. Returns per-period PAI/PEI table."""
    rows = []
    T = C.shape[0]
    for t in range(first_test, T):
        obs = C[t]
        cand = {"last_week": C[t - 1] + 1e-6 * kde_surface(C[t - 1]),
                "kde_52wk": kde_surface(C[max(t - 52, 0):t].sum(0), 2)}
        Xtr = np.vstack([_lag_features(C, s) for s in range(max(t - train_window, 5), t)])
        ytr = np.concatenate([C[s].ravel() for s in range(max(t - train_window, 5), t)])
        m = HistGradientBoostingRegressor(max_iter=150, loss="poisson", random_state=0).fit(Xtr, ytr)
        cand["gbm"] = m.predict(_lag_features(C, t)).reshape(obs.shape)
        for name, s in cand.items():
            rows.append({"t": t, "method": name, "PAI": pai(s, obs, area_frac), "PEI": pei(s, obs, area_frac)})
    return pd.DataFrame(rows)
