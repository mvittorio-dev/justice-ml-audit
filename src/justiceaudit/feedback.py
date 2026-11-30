"""Runaway feedback loops in predictive policing (Lum & Isaac, 2016; Ensign et al., 2018).

Two (or more) districts with *true* crime rates λ_i. Each day patrols are
allocated in proportion to *recorded* crime so far ("send officers where the
data says crime is"). Crime is only recorded where officers are present, so
recorded counts reflect allocation as much as underlying crime. With
``correct=True`` we apply Ensign et al.'s fix: weight each discovered incident by
the inverse of the patrol probability that produced it.

``policy="hotspot"`` sends 80 % of officers to the district with most recorded
crime (the Ensign et al. setting, which runs away); ``"proportional"`` allocates
in proportion to recorded crime (a Pólya urn that locks in early noise).
"""
import numpy as np


def simulate_feedback_loop(true_rates, days=365, officers=10, detect_p=0.1, prior=1.0,
                           correct=False, reported_share=0.0, policy="hotspot", seed=0):
    rng = np.random.default_rng(seed)
    lam = np.asarray(true_rates, float)
    recorded = np.full(lam.size, prior, dtype=float) if np.isscalar(prior) else np.asarray(prior, float).copy()
    alloc_hist = []
    for _ in range(days):
        if policy == "hotspot":   # most officers to the district with the most recorded crime
            share = np.full(lam.size, 0.2 / max(lam.size - 1, 1))
            share[np.argmax(recorded / recorded.sum() + rng.normal(0, 1e-9, lam.size))] = 0.8
        else:                     # proportional to recorded crime (a Pólya urn)
            share = recorded / recorded.sum()
        patrols = rng.multinomial(officers, share)
        crimes = rng.poisson(lam)
        p_obs = 1 - (1 - detect_p) ** patrols
        discovered = rng.binomial(crimes, p_obs)
        reported = rng.binomial(crimes - discovered, reported_share)  # citizen reports, allocation-independent
        if correct:
            expected_p = 1 - (1 - detect_p) ** (officers * share)
            recorded += discovered / np.maximum(expected_p, 1e-9) * detect_p
        else:
            recorded += discovered
        recorded += reported
        alloc_hist.append(share)
    return np.array(alloc_hist)
