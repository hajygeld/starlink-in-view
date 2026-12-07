"""Inputs for the geodesic footprint-proxy join at one epoch.

sats.parquet:  norad, radius_m, WKB sub-satellite point (geodetic lon/lat, EPSG:4326)
exact.parquet: cell, exact in-view count from the elevation test (float64 reference)

radius_m is the ground range at which a satellite at its current geodetic
height sits exactly at eps_min on a sphere of the WGS 84 mean radius. Counting
satellites with ST_DWithin(cell, subpoint, radius_m) is the classic
"footprint circle" approximation; comparing it with the exact elevation test
measures how good that approximation is.

    python pipeline/make_dwithin_inputs.py data/itrf_2026-12-04_60s.npz --epoch 0 --eps 25 --points data/join_populated/points.parquet --out data/dwithin_e0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import cpu_counts, footprint_central_angle, geodetic_to_ecef  # noqa: E402

R_MEAN = 6371.0088


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("itrf")
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--eps", type=float, default=25.0)
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.itrf)
    e = a.epoch
    lon, lat, h = d["lon_deg"][:, e], d["lat_deg"][:, e], d["h_km"][:, e].astype(float)
    ok = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(h)
    radius_m = footprint_central_angle(h, a.eps, R=R_MEAN) * R_MEAN * 1000.0
    sats = gpd.GeoDataFrame({"norad": d["norad"][ok], "radius_m": radius_m[ok]},
                            geometry=shapely.points(lon[ok], lat[ok]), crs="EPSG:4326")
    sats.to_parquet(out / "sats.parquet", geometry_encoding="WKB", write_covering_bbox=False)

    pts = gpd.read_parquet(a.points)
    p, u = geodetic_to_ecef(pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy())
    exact, _ = cpu_counts(p, u, d["r_itrf_km"][ok, e, :], a.eps)
    pd.DataFrame({"cell": pts["cell"].to_numpy(), "exact": exact}).to_parquet(out / "exact.parquet")
    pts.to_parquet(out / "points.parquet", geometry_encoding="WKB", write_covering_bbox=False)
    print(f"{ok.sum():,} satellites (radius {radius_m[ok].min()/1e3:.0f}-{radius_m[ok].max()/1e3:.0f} km); "
          f"{len(pts):,} points; exact pairs {int(exact.sum()):,}")


if __name__ == "__main__":
    main()
