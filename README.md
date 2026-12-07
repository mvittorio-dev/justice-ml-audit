# justice-ml-audit

Tools for checking machine learning used in criminal justice: hotspot forecasts scored with PAI and PEI, a simulation of the predictive-policing feedback loop with one way to correct it, and group-fairness checks for risk-assessment scores.

![CI](https://github.com/mvittorio-dev/justice-ml-audit/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/justice_audit.png)

## Background

Police departments, courts, oversight boards and journalists face three recurring questions:

1. **Does this hotspot model actually work?** Answer it with the field's standard metrics, not vendor claims.
2. **Can the data feed itself?** If patrols go where crime was *recorded*, and crime is recorded where patrols are, biased history can persist indefinitely.
3. **Is this risk tool fair, and by which definition?** When base rates differ, no score can satisfy every fairness criterion at once. The audit should show the trade-off explicitly.

The code covers all three and is meant for teaching, procurement reviews and independent audits.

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
| `hotspots` | Grid counts, KDE, PAI (Chainey 2008), PEI (Hunt 2016), rolling one-week-ahead comparison of naive, KDE and Poisson gradient-boosting forecasts |
| `feedback` | Patrol-allocation simulator (hotspot or proportional dispatch) showing runaway feedback (Lum & Isaac 2016; Ensign et al. 2018) and an inverse-probability correction |
| `fairness` | Per-group base rate, selection rate, FPR, FNR, PPV, AUC, disparate-impact ratio and calibration by group |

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

Recorded crime measures police activity as well as crime. Treat hotspot outputs as inputs to problem-oriented, place-based prevention (lighting, environmental design, services), not as a justification for person-based targeting. Fairness metrics are diagnostics. Which trade-off is acceptable is a policy and legal decision for accountable people, not a modelling choice.

## Maps and GIS files

`python examples/gis_outputs.py` writes the results as standard GIS files and draws the map below. Copies are in [`docs/sample_outputs/`](docs/sample_outputs/) (synthetic city on a 150 m grid, placed in UTM zone 18N).

![map](docs/figures/hotspot_map.png)

| File | Contents |
|---|---|
| [`hotspots.tif`](docs/sample_outputs/hotspots.tif) | bands: kde_52wk_forecast, last_week_count, next_week_count |
| [`hotspot_cells.gpkg`](docs/sample_outputs/hotspot_cells.gpkg) | the top 5% of cells by the KDE forecast, with the counts that followed |

The GeoTIFFs are tiled and compressed, with overviews and named bands. GeoPackages can hold several layers. Both open directly in ArcGIS Pro (Add Data, or drag into the map), QGIS (Layer > Add Layer, or drag and drop) and GeoLibre, and in Python:

```python
import rasterio
with rasterio.open("docs/sample_outputs/hotspots.tif") as src:
    print(src.crs, src.descriptions)
    band1 = src.read(1)

import geopandas as gpd
print(gpd.list_layers("docs/sample_outputs/hotspot_cells.gpkg"))
gdf = gpd.read_file("docs/sample_outputs/hotspot_cells.gpkg")
```

The writers are in `justiceaudit.geoout` (`write_geotiff`, `write_vector`, `polygons_from_labels`), so you can produce the same outputs from your own data. They need `pip install ".[gis]"` (rasterio, geopandas, pyarrow).

## Learning with this repo

If you are studying machine learning in criminal justice, this repo doubles as a course module: hotspot metrics, feedback loops and how to correct them, and the fairness trade-offs every risk tool faces. The questions and exercises are in [LEARNING.md](LEARNING.md), with answer sketches you can open after trying them. Corrections and better answers are welcome.

## References

- Chainey, S., Tompson, L., & Uhlig, S. (2008). The utility of hotspot mapping for predicting spatial patterns of crime. *Security Journal*, 21(1–2), 4–28. https://doi.org/10.1057/palgrave.sj.8350066
  Introduces the Predictive Accuracy Index (PAI) computed in `hotspots.py`.
- Hunt, J. M. (2016). *Do crime hot spots move? Exploring the effects of the modifiable areal unit problem and modifiable temporal unit problem on crime hot spot stability* (Doctoral dissertation, American University; NCJ 250376). (Introduces the Prediction Efficiency Index.)
  Introduces the Prediction Efficiency Index (PEI) computed in `hotspots.py`.
- Lum, K., & Isaac, W. (2016). To predict and serve? *Significance*, 13(5), 14–19. https://doi.org/10.1111/j.1740-9713.2016.00960.x
  Demonstrates how predictive policing trained on recorded crime can amplify enforcement bias; the scenario simulated in `feedback.py`.
- Ensign, D., Friedler, S. A., Neville, S., Scheidegger, C., & Venkatasubramanian, S. (2018). Runaway feedback loops in predictive policing. *Proceedings of the 1st Conference on Fairness, Accountability and Transparency*, PMLR 81, 160–171.
  Formalises runaway feedback loops in predictive policing and the correction implemented in `feedback.py`.
- Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. *Big Data*, 5(2), 153–163. https://doi.org/10.1089/big.2016.0047
  Shows error-rate balance and calibration cannot both hold when base rates differ; why `fairness.py` reports several metrics.
- Kleinberg, J., Mullainathan, S., & Raghavan, M. (2017). Inherent trade-offs in the fair determination of risk scores. In *8th Innovations in Theoretical Computer Science Conference (ITCS 2017)*, LIPIcs 67, 43:1–43:23. https://doi.org/10.4230/LIPIcs.ITCS.2017.43
  The companion impossibility result for risk scores, reinforcing the multi-metric audit.
- Weisburd, D. (2015). The law of crime concentration and the criminology of place. *Criminology*, 53(2), 133–157. https://doi.org/10.1111/1745-9125.12070
  The law of crime concentration; why evaluation focuses on the top few percent of area.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Maintained by Michele Vittorio.
