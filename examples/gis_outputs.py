"""Write hotspot forecasts as GIS files and draw a map.

    python examples/gis_outputs.py            # files in docs/sample_outputs, map in docs/figures
    python examples/gis_outputs.py --quick    # small run into a temp folder

Outputs (synthetic city on a 150 m grid, placed in UTM zone 18N):
  hotspots.tif        bands: kde_52wk_forecast, last_week_count, next_week_count
  hotspot_cells.gpkg  the top 5% of cells by the KDE forecast, with the counts that followed
"""
import argparse
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="small run into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "sample_outputs"
FIG = OUT if args.quick else ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"synthetic": "true", "source": ROOT.name, "note": "synthetic demo data with a made-up location"}

import pandas as pd

from justiceaudit import grid_counts, make_crime_events
from justiceaudit.geoout import cells, grid_transform, map_panel, write_geotiff, write_vector
from justiceaudit.hotspots import kde_surface

CRS, X0, Y0, CELL = "EPSG:32618", 670_000.0, 4_580_000.0, 150.0
n, weeks = (25, 70) if args.quick else (40, 104)
C = grid_counts(make_crime_events(n, weeks, seed=2), n)
t = weeks - 1
kde = kde_surface(C[max(t - 52, 0):t].sum(0), 2)
T = grid_transform(X0, Y0, CELL)
write_geotiff(OUT / "hotspots.tif", np.stack([kde, C[t - 1], C[t]]).astype("float32"), T, CRS,
              band_names=["kde_52wk_forecast", "last_week_count", "next_week_count"], tags=TAGS)
k = int(np.ceil(0.05 * n * n))
idx = np.argsort(-kde.ravel())[:k]
tab = pd.DataFrame({"row": idx // n, "col": idx % n, "forecast": kde.ravel()[idx], "next_week": C[t].ravel()[idx]})
hot = cells(tab, T, CRS)
write_vector(hot, OUT / "hotspot_cells.gpkg", "hotspots")
captured = C[t].ravel()[idx].sum() / max(C[t].sum(), 1)

fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
map_panel(ax[0], kde, T, "Forecast: 52-week kernel density", "YlOrRd", "relative intensity")
hk = hot.set_geometry(hot.affine_transform([1e-3, 0, 0, 1e-3, 0, 0]))
hk.boundary.plot(ax=ax[0], color="black", lw=0.6)
map_panel(ax[1], C[t], T, f"What happened next week: top 5% of area held {captured:.0%} of incidents", "Greys", "incidents")
hk.boundary.plot(ax=ax[1], color="red", lw=0.8)
fig.suptitle("Synthetic city, 150 m cells, UTM 18N. Outlined: top 5% of cells by forecast", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "hotspot_map.png", dpi=120)
print("wrote", sorted(p.name for p in OUT.iterdir()))
