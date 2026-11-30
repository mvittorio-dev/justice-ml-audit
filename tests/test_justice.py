import numpy as np
from justiceaudit import (evaluate_hotspot_methods, grid_counts, group_metrics, make_crime_events,
                          make_risk_scores, pai, pei, simulate_feedback_loop)


def test_pai_pei_definitions():
    obs = np.zeros((10, 10)); obs[0, :5] = 2          # all 10 crimes in 5 cells
    score = obs.copy()
    assert pai(score, obs, 0.05) == 20.0              # 100% of crime in 5% of area
    assert pei(score, obs, 0.05) == 1.0
    assert pei(-score, obs, 0.05) == 0.0


def test_hotspot_methods_beat_random():
    C = grid_counts(make_crime_events(25, 70, seed=1), 25)
    r = evaluate_hotspot_methods(C, first_test=64).groupby("method")["PAI"].mean()
    assert (r > 2).all() and r["gbm"] >= 0.95 * r.max()


def test_feedback_loop_and_fix():
    # biased history keeps patrols in the lower-crime district unless corrected
    for s in range(4):
        naive = simulate_feedback_loop([4, 6], days=300, prior=[30, 10], seed=s)
        fixed = simulate_feedback_loop([4, 6], days=300, prior=[30, 10], seed=s, correct=True)
        assert naive[150:, 0].mean() > 0.7 and fixed[150:, 0].mean() < 0.3


def test_impossibility_visible():
    rs = make_risk_scores(seed=0)
    gm = group_metrics(rs.y, rs.score, rs.group)
    assert gm.loc["B", "base_rate"] > gm.loc["A", "base_rate"]
    assert gm.loc["B", "FPR"] > gm.loc["A", "FPR"] + 0.05   # calibrated score, unequal error rates
