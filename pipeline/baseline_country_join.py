"""GEOS baseline (GeoPandas sjoin, STRtree) for the same join, same files, same
endpoint (pairs in host memory as Arrow), plus a parity check against cuGeo.

    python pipeline/baseline_country_join.py data/join_populated --reps 3 --out results/join_geos_populated.parquet [--compare results/join_cugeo_populated.parquet]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare")
    a = ap.parse_args()
    d = Path(a.dir)
    times, res = [], None
    for _ in range(a.reps):
        t0 = time.perf_counter()
        pts = gpd.read_parquet(d / "points.parquet")
        cty = gpd.read_parquet(d / "countries.parquet")
        j = gpd.sjoin(pts[["cell", "geometry"]], cty[["adm0", "geometry"]], how="inner", predicate="intersects")
        res = pa.table({"cell": j["cell"].to_numpy(), "adm0": j["adm0"].to_numpy()})
        times.append(time.perf_counter() - t0)
    pq.write_table(res, a.out)
    rep = {"engine": f"GeoPandas sjoin / GEOS {shapely.geos_version_string} (CPU, 1 thread)",
           "rows_out": res.num_rows, "times_s": times, "cold_s": times[0],
           "warm_median_s": sorted(times[1:])[len(times[1:]) // 2] if len(times) > 1 else None,
           "endpoint": "Arrow table in host memory, from Parquet files on disk (includes file read)"}
    if a.compare:
        g = pq.read_table(a.compare).to_pandas()
        mine = set(zip(res["cell"].to_pylist(), res["adm0"].to_pylist()))
        theirs = set(zip(g["cell"].tolist(), g["adm0"].tolist()))
        rep["parity"] = {"pairs_geos": len(mine), "pairs_cugeo": len(theirs),
                         "only_geos": len(mine - theirs), "only_cugeo": len(theirs - mine),
                         "examples_only_geos": sorted(mine - theirs)[:10],
                         "examples_only_cugeo": sorted(theirs - mine)[:10]}
    print(json.dumps(rep, indent=1, default=str))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
