"""Geography ST_DWithin join with the conservative planar prefilter, entirely in
cuGeo SQL, compared with the unfiltered join (same answer required).

    python pipeline/cugeo_dwithin_prefilter.py data/dwithin_e0 --reps 3 [--subset 16000]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cugeo.geometry as geo

geo.build_identity()  # load cuGeo's native library before pyarrow (OpenSSL soname clash)

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

PREFILTERED = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM points p JOIN sats s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)
 AND ST_DWithin(ST_GeomFromWKB(p.geometry, 4326)::geography,
                ST_GeomFromWKB(s.geom_ll, 4326)::geography, s.radius_m, true)
GROUP BY p.cell
"""
TWO_STAGE = """
SELECT c.cell AS cell, COUNT(*) AS n
FROM (
  SELECT p.cell AS cell, p.geometry AS pg, s.geom_ll AS sg, s.radius_m AS radius_m
  FROM points p JOIN sats s
    ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)
) c
WHERE ST_DWithin(ST_GeomFromWKB(c.pg, 4326)::geography,
                 ST_GeomFromWKB(c.sg, 4326)::geography, c.radius_m, true)
GROUP BY c.cell
"""
PRECAST = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM (SELECT cell, ST_GeomFromWKB(geometry) AS g, ST_GeomFromWKB(geometry, 4326)::geography AS gg
      FROM points) p
JOIN (SELECT radius_m, rdeg, ST_GeomFromWKB(geom_pl) AS g, ST_GeomFromWKB(geom_ll, 4326)::geography AS gg
      FROM sats) s
  ON ST_DWithin(p.g, s.g, s.rdeg) AND ST_DWithin(p.gg, s.gg, s.radius_m, true)
GROUP BY p.cell
"""
PLANAR_ONLY = """
SELECT COUNT(*) AS candidates
FROM points p JOIN sats s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)
"""


def timed(q, tables, reps):
    ts, r = [], None
    for _ in range(reps):
        t0 = time.perf_counter(); r = geo.sql(q, tables=tables).to_arrow(); ts.append(time.perf_counter() - t0)
    return r, ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--subset", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.dir)
    pts_path = d / "points.parquet"
    if a.subset:
        t = pq.read_table(pts_path)
        pts_path = Path(f"/tmp/dwithin_probe/points_{a.subset}.parquet")
        pts_path.parent.mkdir(exist_ok=True)
        pq.write_table(t.slice(0, a.subset).replace_schema_metadata(t.schema.metadata), pts_path)
    tables = {"points": geo.table_from_file(pts_path), "sats": geo.table_from_file(d / "sats_pf.parquet")}

    cand, tc = timed(PLANAR_ONLY, tables, 1)
    res, ts = timed(PREFILTERED, tables, a.reps)
    got = dict(zip(res["cell"].to_pylist(), res["n"].to_pylist()))
    try:
        res2, ts2 = timed(TWO_STAGE, tables, a.reps)
        got2 = dict(zip(res2["cell"].to_pylist(), res2["n"].to_pylist()))
        two = {"two_stage_s": ts2, "two_stage_equals_prefiltered": got2 == got}
    except Exception as e:  # report refusals verbatim
        two = {"two_stage_error": f"{type(e).__name__}: {e}"[:600]}
    try:
        res3, ts3 = timed(PRECAST, tables, a.reps)
        got3 = dict(zip(res3["cell"].to_pylist(), res3["n"].to_pylist()))
        two.update({"precast_s": ts3, "precast_equals_prefiltered": got3 == got})
    except Exception as e:
        two["precast_error"] = f"{type(e).__name__}: {e}"[:600]

    ex = pq.read_table(d / "exact.parquet")
    cells = ex["cell"].to_numpy()[: a.subset or None]
    exact = ex["exact"].to_numpy()[: a.subset or None]
    pref = np.array([got.get(int(c), 0) for c in cells])
    rep = {"points": int(len(cells)), "candidates_after_prefilter": int(cand["candidates"][0].as_py()),
           "planar_prefilter_only_s": tc[0], "prefiltered_join_s": ts,
           "pairs_prefiltered": int(pref.sum()), "pairs_exact_elevation": int(exact.sum()), **two}
    unf = d / "unfiltered_counts.json"
    if unf.exists() and not a.subset:
        u = {int(k): v for k, v in json.loads(unf.read_text()).items()}
        un = np.array([u.get(int(c), 0) for c in cells])
        rep["identical_to_unfiltered_cells"] = int((un == pref).sum())
        rep["differs_from_unfiltered_cells"] = int((un != pref).sum())
    print(json.dumps(rep, indent=1))
    (d / f"cugeo_dwithin_prefilter{'_' + str(a.subset) if a.subset else ''}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
