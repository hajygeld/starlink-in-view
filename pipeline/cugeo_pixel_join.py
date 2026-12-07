"""42.6M populated 30" pixels -> countries on cuGeo, aggregated on the GPU to
(cell, adm0, pop, pixels). Same endpoint as baseline_pixel_join.py.

    python pipeline/cugeo_pixel_join.py data/join_pixels --reps 3 --out results/pixel_join_cugeo.parquet
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cugeo.geometry as geo

geo.build_identity()  # load cuGeo's native library before pyarrow (OpenSSL soname clash)

import pyarrow.parquet as pq  # noqa: E402

QUERY = """
SELECT p.cell AS cell, c.adm0 AS adm0, SUM(p.pop) AS pop, COUNT(*) AS pixels
FROM points p JOIN countries c
  ON ST_Intersects(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(c.geometry))
GROUP BY p.cell, c.adm0
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    tables = {"points": geo.table_from_file(d / "points.parquet"),
              "countries": geo.table_from_file(d / "countries.parquet")}
    times, res = [], None
    for _ in range(a.reps):
        t0 = time.perf_counter()
        res = geo.sql(QUERY, tables=tables).to_arrow()
        times.append(time.perf_counter() - t0)
    pq.write_table(res, a.out)
    pop = sum(v for v in res["pop"].to_pylist() if v is not None)
    pix = sum(res["pixels"].to_pylist())
    rep = {"engine": "cuGeo geometry (GPU)", "rows_out": res.num_rows, "matched_pixels": pix,
           "assigned_pop": pop, "times_s": times, "cold_s": times[0],
           "warm_median_s": sorted(times[1:])[len(times[1:]) // 2] if len(times) > 1 else None,
           "endpoint": "aggregated (cell, adm0, pop) Arrow table in host memory, from Parquet on disk"}
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
