"""Population cells -> countries with cuGeo geometry (GPU), via spatial SQL.

Runs in cuGeo's own venv (cugeo-geometry/.venv). Timing follows cuGeo's
"measure a spatial query" guidance: the endpoint is the answer delivered to host
memory as an Arrow table; each repetition is reported; the first is cold.

    python pipeline/cugeo_country_join.py data/join_populated --reps 5 --out results/join_cugeo_populated.parquet
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

# cuGeo's native library must load before pyarrow: the pyarrow wheel pulls in the
# system libssl.so.3 (OpenSSL 3.0 on Ubuntu 24.04), and cuGeo's env libcurl needs
# OPENSSL_3.2.0 from its own libssl.so.3. Whichever loads first wins the soname.
import cugeo.geometry as geo

geo.build_identity()

import pyarrow.parquet as pq  # noqa: E402

QUERY = """
SELECT p.cell AS cell, c.adm0 AS adm0
FROM points p JOIN countries c
  ON ST_Intersects(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(c.geometry))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    tables = {"points": geo.table_from_file(d / "points.parquet"),
              "countries": geo.table_from_file(d / "countries.parquet")}
    b = geo.build_identity()
    times, res = [], None
    for _ in range(a.reps):
        t0 = time.perf_counter()
        res = geo.sql(QUERY, tables=tables).to_arrow()
        times.append(time.perf_counter() - t0)
    pq.write_table(res, a.out)
    rep = {"engine": "cuGeo geometry (GPU)", "library": str(b.library),
           "cuda_sdk": [str(b.cuda_sdk.version), str(b.cuda_sdk.provider), str(b.cuda_sdk.profile)],
           "rows_out": res.num_rows, "times_s": times, "cold_s": times[0],
           "warm_median_s": sorted(times[1:])[len(times[1:]) // 2] if len(times) > 1 else None,
           "endpoint": "Arrow table in host memory, from Parquet files on disk (includes file read)"}
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
