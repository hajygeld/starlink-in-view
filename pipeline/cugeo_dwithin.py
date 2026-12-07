"""Footprint proxy with cuGeo geography ST_DWithin (WGS 84 geodesic, per-row radius).

Runs in cuGeo's venv. Counts, for every population cell, the satellites whose
sub-satellite point lies within that satellite's footprint radius, then
compares with the exact elevation-test counts.

    python pipeline/cugeo_dwithin.py data/dwithin_e0 --reps 3 [--sphere]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cugeo.geometry as geo

geo.build_identity()  # load cuGeo's native library before pyarrow (OpenSSL soname clash)

import pyarrow.parquet as pq  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--sphere", action="store_true", help="use_spheroid=false")
    a = ap.parse_args()
    d = Path(a.dir)
    mode = "false" if a.sphere else "true"
    q = f"""
    SELECT p.cell AS cell, COUNT(*) AS n
    FROM points p JOIN sats s
      ON ST_DWithin(ST_GeomFromWKB(p.geometry, 4326)::geography,
                    ST_GeomFromWKB(s.geometry, 4326)::geography,
                    s.radius_m, {mode})
    GROUP BY p.cell
    """
    tables = {"points": geo.table_from_file(d / "points.parquet"), "sats": geo.table_from_file(d / "sats.parquet")}
    times, res = [], None
    for _ in range(a.reps):
        t0 = time.perf_counter()
        res = geo.sql(q, tables=tables).to_arrow()
        times.append(time.perf_counter() - t0)
    import numpy as np
    got = dict(zip(res["cell"].to_pylist(), res["n"].to_pylist()))
    if not a.sphere:
        (d / "unfiltered_counts.json").write_text(json.dumps({str(k): v for k, v in got.items()}))
    ex = pq.read_table(d / "exact.parquet")
    cells = ex["cell"].to_numpy()
    exact = ex["exact"].to_numpy()
    proxy = np.array([got.get(int(c), 0) for c in cells])
    diff = proxy - exact
    rep = {"query": "geography ST_DWithin join, per-row radius", "use_spheroid": not a.sphere,
           "times_s": times, "pairs_proxy": int(proxy.sum()), "pairs_exact": int(exact.sum()),
           "cells": int(len(cells)), "cells_equal": int((diff == 0).sum()),
           "cells_proxy_more": int((diff > 0).sum()), "cells_proxy_fewer": int((diff < 0).sum()),
           "max_abs_diff": int(abs(diff).max())}
    print(json.dumps(rep, indent=1))
    (d / f"cugeo_dwithin_{'sphere' if a.sphere else 'spheroid'}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
