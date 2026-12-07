"""GEOS baseline for the 42.6M-pixel -> country join, streamed by Parquet row
group so memory stays bounded. Uses shapely 2 STRtree.query(predicate="intersects")
(vectorised GEOS, the fastest single-process CPU path in the Python stack), with
an optional process pool for the multi-core number.

Output: (cell, adm0, pop) aggregated, so it can be compared with cuGeo's result.

    python pipeline/baseline_pixel_join.py data/join_pixels --workers 1 --out results/pixel_join_geos_1t.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

_tree = _adm0 = None


def _init(countries_path):
    global _tree, _adm0
    t = pq.read_table(countries_path)
    geoms = shapely.from_wkb(t["geometry"].to_numpy(zero_copy_only=False))
    shapely.prepare(geoms)
    _tree = shapely.STRtree(geoms)
    _adm0 = np.asarray(t["adm0"].to_pylist(), dtype=object)


def _work(args):
    path, rg = args
    t = pq.ParquetFile(path).read_row_group(rg)
    pts = shapely.from_wkb(t["geometry"].to_numpy(zero_copy_only=False))
    li, ri = _tree.query(pts, predicate="intersects")
    df = pd.DataFrame({"cell": t["cell"].to_numpy()[li], "adm0": _adm0[ri], "pop": t["pop"].to_numpy()[li],
                       "pix": li})
    # a pixel on a shared border matching k countries contributes pop/k to each
    df["pop"] /= df.groupby("pix")["pix"].transform("size")
    return df.groupby(["cell", "adm0"], as_index=False)["pop"].sum(), len(li), len(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-row-groups", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    pf = pq.ParquetFile(d / "points.parquet")
    rgs = list(range(pf.num_row_groups))[: a.max_row_groups or None]
    jobs = [(str(d / "points.parquet"), i) for i in rgs]
    t0 = time.perf_counter()
    parts, pairs, npts = [], 0, 0
    if a.workers == 1:
        _init(d / "countries.parquet")
        res = map(_work, jobs)
    else:
        ex = ProcessPoolExecutor(a.workers, initializer=_init, initargs=(d / "countries.parquet",))
        res = ex.map(_work, jobs)
    for df, k, n in res:
        parts.append(df); pairs += k; npts += n
    out = pd.concat(parts).groupby(["cell", "adm0"], as_index=False)["pop"].sum()
    el = time.perf_counter() - t0
    out.to_parquet(a.out)
    rep = {"engine": f"shapely {shapely.__version__} / GEOS {shapely.geos_version_string} STRtree, prepared",
           "workers": a.workers, "points": npts, "pairs": pairs, "elapsed_s": el,
           "assigned_pop": float(out["pop"].sum()), "row_groups": len(rgs),
           "endpoint": "aggregated (cell, adm0, pop) in host memory, from Parquet on disk"}
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
