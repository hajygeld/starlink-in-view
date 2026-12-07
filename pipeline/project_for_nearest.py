"""Project the unmatched pixels and the countries to EPSG:3857 for the nearest join,
and run the GEOS baseline (geopandas sjoin_nearest) for parity.

Web Mercator is conformal, so the local nearest ranking a few km from a coast is
preserved; latitudes are clipped to +/-85 deg (drops only Antarctica's interior).

    python pipeline/project_for_nearest.py prepare data/join_pixels
    python pipeline/project_for_nearest.py compare data/join_pixels
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely


def main():
    stage, d = sys.argv[1], Path(sys.argv[2])
    if stage == "prepare":
        u = pd.read_parquet(d / "unmatched_raw.parquet")
        g = gpd.GeoDataFrame({"id": np.arange(len(u)), "cell": u["cell"], "pop": u["pop"]},
                             geometry=shapely.from_wkb(u["geometry"].to_numpy()), crs="EPSG:4326")
        g = g[g.geometry.y.abs() <= 85].to_crs("EPSG:3857")
        g.to_parquet(d / "unmatched_3857.parquet", geometry_encoding="WKB", write_covering_bbox=False)
        c = gpd.read_parquet(d / "countries.parquet")
        c["geometry"] = shapely.make_valid(shapely.clip_by_rect(c.geometry.values, -180, -85, 180, 85))
        c = c[~c.geometry.is_empty].to_crs("EPSG:3857")
        c.to_parquet(d / "countries_3857.parquet", geometry_encoding="WKB", write_covering_bbox=False)
        print(f"unmatched pixels {len(u):,} (pop {u['pop'].sum():,.0f}); kept |lat|<=85: {len(g):,}; countries {len(c)}")
    else:
        g = gpd.read_parquet(d / "unmatched_3857.parquet")
        c = gpd.read_parquet(d / "countries_3857.parquet")
        t0 = time.perf_counter()
        j = gpd.sjoin_nearest(g[["id", "geometry"]], c[["adm0", "geometry"]], how="left", distance_col="dist_m")
        el = time.perf_counter() - t0
        cu = pd.read_parquet(d / "nearest_cugeo.parquet")
        geos = j.groupby("id")["adm0"].apply(set)
        cug = cu.groupby("id")["adm0"].apply(set)
        both = geos.index.intersection(cug.index)
        agree = sum(len(geos[i] & cug[i]) > 0 for i in both)
        rep = {"geos_s": el, "points": len(g), "geos_rows": len(j), "cugeo_rows": len(cu),
               "ids_both": len(both), "ids_agree": agree,
               "dist_km_median": float(j["dist_m"].median() / 1000), "dist_km_p99": float(j["dist_m"].quantile(0.99) / 1000)}
        print(json.dumps(rep, indent=1))
        (d / "nearest_compare.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
