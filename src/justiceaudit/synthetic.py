"""Synthetic crime events (stable hotspots + near-repeat contagion) and risk scores."""
import numpy as np
import pandas as pd
from scipy import ndimage


def make_crime_events(n=40, weeks=104, seed=0, base_rate=0.6):
    rng = np.random.default_rng(seed)
    # strongly concentrated risk surface ("law of crime concentration", Weisburd 2015)
    env = np.exp(1.3 * ndimage.gaussian_filter(rng.normal(size=(n, n)), 1.0) / 0.28) * rng.gamma(0.5, 1, (n, n))
    env = env / env.sum() * n * n * 0.02 * base_rate * 50
    rows, prev = [], np.zeros((n, n))
    for w in range(weeks):
        season = 1 + 0.25 * np.sin(2 * np.pi * w / 52)
        lam = env * season + 0.25 * ndimage.gaussian_filter(prev, 1)  # near-repeat effect
        c = rng.poisson(lam)
        r, k = np.nonzero(c)
        for rr, cc in zip(r, k):
            rows += [(w, rr, cc)] * c[rr, cc]
        prev = c
    return pd.DataFrame(rows, columns=["week", "row", "col"])


def make_risk_scores(n=20000, seed=0, base_rates=(0.3, 0.5)):
    """Two groups with different base rates and a *perfectly calibrated* score."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 2, n)
    a = np.where(g == 0, base_rates[0], base_rates[1])
    score = rng.beta(4 * a / (1 - a) * 1.0, 4.0)
    score = np.clip(score, 0.01, 0.99)
    y = rng.random(n) < score
    return pd.DataFrame({"group": np.where(g == 0, "A", "B"), "score": score, "y": y.astype(int)})
