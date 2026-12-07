"""Assign populated pixels that fall outside every Natural Earth polygon (coastline
generalisation) to the nearest country, with cuGeo.

  stage unmatched : cuGeo LEFT JOIN ... WHERE c.adm0 IS NULL -> unmatched.parquet (EPSG:4326)
  stage nearest   : cuGeo LATERAL nearest (ORDER BY <-> LIMIT 1) on layers projected to
                    EPSG:3857 by project_for_nearest.py -> nearest.parquet

    python pipeline/cugeo_nearest_fill.py unmatched data/join_pixels
    python pipeline/cugeo_nearest_fill.py nearest data/join_pixels
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cugeo.geometry as geo

geo.build_identity()  # load cuGeo's native library before pyarrow (OpenSSL soname clash)

import pyarrow.parquet as pq  # noqa: E402

UNMATCHED = """
SELECT p.cell AS cell, p.pop AS pop, p.geometry AS geometry
FROM points p LEFT JOIN countries c
  ON ST_Intersects(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(c.geometry))
WHERE c.adm0 IS NULL
"""

NEAREST = """
SELECT u.id AS id, n.adm0 AS adm0
FROM unmatched u
CROSS JOIN LATERAL (
    SELECT c.adm0
    FROM countries c
    ORDER BY ST_GeomFromWKB(u.geometry) <-> ST_GeomFromWKB(c.geometry)
    LIMIT 1
) n
"""


def run(query, tables, reps):
    times, res = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = geo.sql(query, tables=tables).to_arrow()
        times.append(time.perf_counter() - t0)
    return res, times


def main():
    stage, d = sys.argv[1], Path(sys.argv[2])
    if stage == "unmatched":
        tables = {"points": geo.table_from_file(d / "points.parquet"),
                  "countries": geo.table_from_file(d / "countries.parquet")}
        res, times = run(UNMATCHED, tables, 3)
        pq.write_table(res, d / "unmatched_raw.parquet")
        pop = sum(res["pop"].to_pylist())
        rep = {"stage": stage, "rows": res.num_rows, "pop": pop, "times_s": times}
    else:
        tables = {"unmatched": geo.table_from_file(d / "unmatched_3857.parquet"),
                  "countries": geo.table_from_file(d / "countries_3857.parquet")}
        res, times = run(NEAREST, tables, 3)
        pq.write_table(res, d / "nearest_cugeo.parquet")
        rep = {"stage": stage, "rows": res.num_rows, "times_s": times}
    print(json.dumps(rep, indent=1))
    (d / f"cugeo_{stage}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
