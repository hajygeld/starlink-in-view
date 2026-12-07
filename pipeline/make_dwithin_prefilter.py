"""Conservative planar prefilter for the geography ST_DWithin join.

For a satellite whose footprint is a spherical cap of angular radius theta
around its sub-satellite point (lon0, lat0), every point P inside the cap has
    |lat_P - lat0| <= theta
    |lon_P - lon0| <= dlon = asin(sin(theta) / cos(lat0))      (cap clear of the poles)
so the planar lon/lat distance between P and the sub-satellite point is at most
    rdeg = sqrt(theta^2 + dlon^2)  (degrees).
A planar ST_DWithin(p, s, rdeg) therefore never drops a true pair. Caps that
reach a pole get a radius that covers the whole lon/lat plane. Caps that cross
the antimeridian get a second planar point shifted by -/+360 deg; with rdeg < 180
a ground point can be within rdeg of at most one of the two copies, so nothing
is counted twice. theta has a margin for ellipsoid-vs-sphere and geodetic-vs-
geocentric latitude. The exact geodesic test runs only on survivors.

    python pipeline/make_dwithin_prefilter.py data/dwithin_e0
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

R_MEAN_M = 6371008.8
MARGIN_DEG = 0.3


def main():
    d = Path(sys.argv[1])
    s = gpd.read_parquet(d / "sats.parquet")
    lon, lat = s.geometry.x.to_numpy(), s.geometry.y.to_numpy()
    theta = np.degrees(s["radius_m"].to_numpy() / R_MEAN_M) + MARGIN_DEG
    polar = np.abs(lat) + theta >= 90.0
    ratio = np.sin(np.radians(theta)) / np.cos(np.radians(lat))
    dlon = np.where(polar | (ratio >= 1), 180.0, np.degrees(np.arcsin(np.clip(ratio, 0, 1))))
    rdeg = np.where(polar | (dlon >= 180.0), 1000.0, np.sqrt(theta ** 2 + dlon ** 2))

    base = pd.DataFrame({"norad": s["norad"].to_numpy(), "radius_m": s["radius_m"].to_numpy(), "rdeg": rdeg,
                         "geom_ll": shapely.to_wkb(s.geometry.values), "plon": lon, "plat": lat})
    wrap_e = (~polar) & (lon + dlon > 180.0)
    wrap_w = (~polar) & (lon - dlon < -180.0)
    parts = [base, base[wrap_e].assign(plon=lambda x: x.plon - 360.0), base[wrap_w].assign(plon=lambda x: x.plon + 360.0)]
    out = pd.concat(parts, ignore_index=True)
    assert (out.loc[out.rdeg < 1000, "rdeg"] < 180).all()
    out["geom_pl"] = shapely.to_wkb(shapely.points(out.plon, out.plat))
    out[["norad", "radius_m", "rdeg", "geom_ll", "geom_pl"]].to_parquet(d / "sats_pf.parquet")
    print(f"satellites {len(s):,}; rows with antimeridian copies {len(out):,} "
          f"(+{int(wrap_e.sum())} east, +{int(wrap_w.sum())} west); pole-covering caps {int(polar.sum())}; "
          f"rdeg median {np.median(rdeg[~polar]):.1f} deg, max {rdeg[~polar].max():.1f} deg")


if __name__ == "__main__":
    main()
