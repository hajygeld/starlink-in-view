"""Write GeoParquet inputs for the cuGeo country join (and its GEOS baseline).

points: one row per grid cell (all cells, or populated only) with cell id, population, WKB point (EPSG:4326)
countries: Natural Earth admin-0 polygons with ADM0_A3 and NAME (EPSG:4326)

Point-in-polygon on lon/lat coordinates is a planar test in the same plane the
Natural Earth polygons are defined in, so the planar engine is the right tool here.

    python pipeline/make_join_inputs.py --pop data/pop_0.25.npy --ne ext/ne/ne_10m_admin_0_countries.shp --out data/join
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True)
    ap.add_argument("--ne", required=True)
    ap.add_argument("--grid", type=float, default=0.25)
    ap.add_argument("--all-cells", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    pop = np.load(a.pop)
    nlat, nlon = pop.shape
    ii, jj = np.mgrid[0:nlat, 0:nlon]
    lon = -180 + a.grid / 2 + jj.ravel() * a.grid
    lat = -90 + a.grid / 2 + ii.ravel() * a.grid
    cell = np.arange(pop.size, dtype=np.int64)
    p = pop.ravel()
    keep = np.ones_like(p, bool) if a.all_cells else p > 0
    pts = gpd.GeoDataFrame({"cell": cell[keep], "pop": p[keep]},
                           geometry=shapely.points(lon[keep], lat[keep]), crs="EPSG:4326")
    pts.to_parquet(out / "points.parquet", geometry_encoding="WKB", write_covering_bbox=False)

    w = gpd.read_file(a.ne)[["ADM0_A3", "NAME", "geometry"]].to_crs("EPSG:4326")
    w["geometry"] = shapely.make_valid(w.geometry.values)
    w = w.rename(columns={"ADM0_A3": "adm0", "NAME": "name"})
    w.to_parquet(out / "countries.parquet", geometry_encoding="WKB", write_covering_bbox=False)
    nverts = int(shapely.get_num_coordinates(w.geometry.values).sum())
    print(f"points {len(pts):,}; countries {len(w)} with {nverts:,} vertices; files in {out}")


if __name__ == "__main__":
    main()
