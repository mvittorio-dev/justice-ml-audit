"""Demo: (1) hotspot forecasting with PAI/PEI, (2) runaway feedback loop and a fix,
(3) fairness audit of a calibrated risk score.

    python examples/demo.py [--quick]
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from justiceaudit import (calibration_by_group, evaluate_hotspot_methods, grid_counts, group_metrics,
                          make_crime_events, make_risk_scores, simulate_feedback_loop)

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

n, weeks = (25, 70) if args.quick else (40, 104)
ev = make_crime_events(n, weeks, seed=2)
C = grid_counts(ev, n)
res = evaluate_hotspot_methods(C, first_test=weeks - (8 if args.quick else 30))
print("Hotspot forecasting, top 5% of area (mean over test weeks):")
print(res.groupby("method")[["PAI", "PEI"]].mean().round(2).to_string(), "\n")

# District 2 has MORE true crime (6 vs 4/day), but historical records over-represent district 1
naive = simulate_feedback_loop([4.0, 6.0], days=365, seed=3, prior=[30, 10])
fixed = simulate_feedback_loop([4.0, 6.0], days=365, seed=3, prior=[30, 10], correct=True)
print(f"True crime 4 vs 6/day; biased history 30 vs 10. Patrol share in district 1 (days 180-365): "
      f"naive {naive[180:, 0].mean():.2f}, corrected {fixed[180:, 0].mean():.2f}\n")

rs = make_risk_scores(seed=1)
gm = group_metrics(rs.y, rs.score, rs.group, threshold=0.5)
print("Risk-tool audit (score is calibrated in both groups):")
print(gm.round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for m, g in res.groupby("method"):
    ax[0].plot(g.t, g.PAI, label=m)
ax[0].set_title("Predictive Accuracy Index (top 5% area)"); ax[0].set_xlabel("week"); ax[0].legend()
ax[1].plot(naive[:, 0], label="naive (allocate by recorded crime)")
ax[1].plot(fixed[:, 0], label="corrected (inverse-probability weighting)")
ax[1].set_ylim(0, 1); ax[1].set_title("Patrol share in district 1 (true crime is lower there)")
ax[1].set_xlabel("day"); ax[1].legend(fontsize=8)
cal = calibration_by_group(rs.y, rs.score, rs.group)
for g, x in cal.groupby("g"):
    ax[2].plot(x.mean_score, x.observed, "o-", label=f"group {g} (FPR {gm.loc[g, 'FPR']:.2f})")
ax[2].plot([0, 1], [0, 1], "k:"); ax[2].set_title("Calibrated in both groups, yet unequal FPR")
ax[2].set_xlabel("risk score"); ax[2].set_ylabel("observed rate"); ax[2].legend()
fig.tight_layout(); fig.savefig(out / "justice_audit.png", dpi=120)
print("saved", out / "justice_audit.png")
