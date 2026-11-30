# justice-ml-audit

**Evaluate and audit machine learning in criminal justice: hotspot forecasting with standard PAI/PEI metrics, a simulation of the predictive-policing feedback loop (with a correction), and group-fairness diagnostics for risk-assessment tools.**

![CI](https://github.com/micvittorio-unh/justice-ml-audit/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/justice_audit.png)

## Why this matters

Police departments, courts, oversight boards and journalists face three recurring questions:

1. **Does this hotspot model actually work?** Answer it with the field's standard metrics, not vendor claims.
2. **Can the data feed itself?** If patrols go where crime was *recorded*, and crime is recorded where patrols are, biased history can persist indefinitely.
3. **Is this risk tool fair, and by which definition?** When base rates differ, no score can satisfy every fairness criterion at once. The audit should show the trade-off explicitly.

This repo packages all three as reproducible, tested code. It is suitable for teaching, procurement review and independent audits.

## Results from the demo

```
Hotspot forecasting, top 5% of area:      PAI     PEI
  gradient boosting (lagged + smoothed)  10.30    0.90
  last week's counts                      9.48    0.83
  52-week KDE                             5.86    0.51

True crime 4 vs 6/day; biased history 30 vs 10. Patrol share in the lower-crime district:
  naive allocation 0.80   →   inverse-probability-corrected 0.20

Risk tool, calibrated in both groups:  FPR group A 0.08 vs group B 0.36
```

## Modules

| Module | Contents |
|---|---|
| `hotspots` | Grid counts, KDE, **PAI** (Chainey 2008), **PEI** (Hunt 2016), rolling one-week-ahead comparison of naive, KDE and Poisson gradient-boosting forecasts |
| `feedback` | Patrol-allocation simulator (hotspot or proportional dispatch) showing **runaway feedback** (Lum & Isaac 2016; Ensign et al. 2018) and an inverse-probability correction |
| `fairness` | Per-group base rate, selection rate, FPR, FNR, PPV, AUC, disparate-impact ratio and **calibration by group** |

## Quick start

```bash
pip install -e ".[dev]"
python examples/demo.py
```

```python
from justiceaudit import group_metrics
group_metrics(df.two_year_recid, df.decile_score / 10, df.race, threshold=0.5)
```

## Data to try

- Open incident data: Chicago, Los Angeles, New York, UK police.uk (with lat/lon), aggregated to a grid
- **ProPublica COMPAS** dataset (`propublica/compas-analysis` on GitHub) for the fairness audit
- NIJ *Real-Time Crime Forecasting Challenge* (Portland), the reference benchmark for PAI/PEI

## Responsible use

Recorded crime measures **police activity as well as crime**. Treat hotspot outputs as inputs to problem-oriented, place-based prevention (lighting, environmental design, services), not as a justification for person-based targeting. Fairness metrics are diagnostics. Which trade-off is acceptable is a policy and legal decision for accountable people, not a modelling choice.

## References

- Chainey, S., Tompson, L., & Uhlig, S. (2008). The utility of hotspot mapping for predicting spatial patterns of crime. *Security Journal*, 21.
- Lum, K., & Isaac, W. (2016). To predict and serve? *Significance*, 13(5).
- Ensign, D. et al. (2018). Runaway feedback loops in predictive policing. *FAT\* / PMLR* 81.
- Chouldechova, A. (2017). Fair prediction with disparate impact. *Big Data*, 5(2).
- Kleinberg, J., Mullainathan, S., & Raghavan, M. (2016). Inherent trade-offs in the fair determination of risk scores. *arXiv:1609.05807*.
- Weisburd, D. (2015). The law of crime concentration and the criminology of place. *Criminology*, 53(2).

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Developed by **Michele Vittorio**, Center for Analytics, University of New Haven.
