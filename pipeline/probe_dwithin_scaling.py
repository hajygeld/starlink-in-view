"""How does cuGeo's geography ST_DWithin join scale? Times the same query on
growing subsets of points (all satellites), spheroid and sphere, and compares
with the planar point-in-polygon join path. Run with nothing else loading the CPU.

    python pipeline/probe_dwithin_scaling.py data/dwithin_e0 --sizes 1000,4000,16000 --out results/dwithin_scaling.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cugeo.geometry as geo

geo.build_identity()

import pyarrow.parquet as pq  # noqa: E402


def q(mode):
    return f"""
    SELECT p.cell AS cell, COUNT(*) AS n
    FROM points p JOIN sats s
      ON ST_DWithin(ST_GeomFromWKB(p.geometry, 4326)::geography,
                    ST_GeomFromWKB(s.geometry, 4326)::geography, s.radius_m, {mode})
    GROUP BY p.cell"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--sizes", default="1000,4000,16000")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    pts = pq.read_table(d / "points.parquet")
    nsat = pq.read_metadata(d / "sats.parquet").num_rows
    tmp = Path("/tmp/dwithin_probe"); tmp.mkdir(exist_ok=True)
    rows = []
    for n in map(int, a.sizes.split(",")):
        sub = pts.slice(0, n)
        pq.write_table(sub.replace_schema_metadata(pts.schema.metadata), tmp / f"points_{n}.parquet")
        tables = {"points": geo.table_from_file(tmp / f"points_{n}.parquet"),
                  "sats": geo.table_from_file(d / "sats.parquet")}
        for mode in ("true", "false"):
            geo.sql(q(mode), tables=tables).to_arrow()  # warm
            t0 = time.perf_counter()
            r = geo.sql(q(mode), tables=tables).to_arrow()
            el = time.perf_counter() - t0
            row = {"points": n, "sats": nsat, "pairs_tested": n * nsat, "use_spheroid": mode == "true",
                   "seconds": el, "pairs_per_s": n * nsat / el, "pairs_within": int(sum(r["n"].to_pylist()))}
            rows.append(row)
            print(json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
