"""cuGeo issue: the geography ST_DWithin join compares every pair.

Self-contained reproduction with seeded synthetic data shaped like the original workload
(the original used Starlink positions derived from SpaceX predictions; they are not needed here):
  places      173,251 random points (always generated; runs use the first N), uniform on the sphere
              within +/-72 degrees latitude, so the data never depends on the sizes requested
  satellites  11,178 random sub-satellite points within +/-82 degrees, radius 400 to 1,000 km each

It measures:
  1. the unfiltered geography join at growing sizes (spheroid and sphere): time should grow in
     proportion to places x satellites, at a roughly constant number of pairs per second;
  2. the same join with a conservative planar prefilter written in SQL: counts must be identical
     at every place, and it should be faster;
  3. the planar prefilter alone, and (optionally) two rewrites that give the same time.

The process exits with status 1 if any count differs. Run with cuGeo's Python environment
(see 1_bare_cmake.sh stage uv):
    export CUGEO_GEOMETRY_CUDF_LIBRARY=.../libcugeo_geometry_cudf.so
    .venv/bin/python repro/3_dwithin_join.py --sizes 1000,4000,16000 --compare-at 16000 [--full 173251] [--variants]
Run `nvidia-smi --query-gpu=utilization.gpu --format=csv -l 1` alongside to see GPU load.
"""
from __future__ import annotations

import argparse
import json
import struct
import tempfile
import time
from pathlib import Path

import cugeo.geometry as geo

geo.build_identity()  # load cuGeo before pyarrow (see issue 2)

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

R_MEAN_M = 6371008.8
MARGIN_DEG = 0.3


def wkb(lon, lat):
    return pa.array([struct.pack("<BIdd", 1, 1, float(x), float(y)) for x, y in zip(lon, lat)], pa.binary())


def sphere_points(rng, n, latmax):
    s = np.sin(np.radians(latmax))
    lat = np.degrees(np.arcsin(rng.uniform(-s, s, n)))
    lon = rng.uniform(-180, 180, n)
    return lon, lat


def prefilter_rows(lon, lat, radius_m):
    """Planar bound that never drops a true pair (see issue text), with antimeridian copies."""
    theta = np.degrees(radius_m / R_MEAN_M) + MARGIN_DEG
    polar = np.abs(lat) + theta >= 90.0
    ratio = np.sin(np.radians(theta)) / np.cos(np.radians(lat))
    dlon = np.where(polar | (ratio >= 1), 180.0, np.degrees(np.arcsin(np.clip(ratio, 0, 1))))
    rdeg = np.where(polar | (dlon >= 180.0), 1000.0, np.sqrt(theta ** 2 + dlon ** 2))
    idx = np.arange(len(lon))
    east = idx[(~polar) & (lon + dlon > 180.0)]
    west = idx[(~polar) & (lon - dlon < -180.0)]
    rows = np.concatenate([idx, east, west])
    plon = np.concatenate([lon, lon[east] - 360.0, lon[west] + 360.0])
    assert (rdeg[rows][rdeg[rows] < 1000] < 180).all()
    return rows, plon, rdeg


UNFILTERED = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM points p JOIN sats s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry, 4326)::geography,
                ST_GeomFromWKB(s.geometry, 4326)::geography, s.radius_m, {mode})
GROUP BY p.cell"""
PREFILTERED = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM points p JOIN sats_pf s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)
 AND ST_DWithin(ST_GeomFromWKB(p.geometry, 4326)::geography,
                ST_GeomFromWKB(s.geom_ll, 4326)::geography, s.radius_m, true)
GROUP BY p.cell"""
PLANAR_ONLY = """
SELECT COUNT(*) AS candidates FROM points p JOIN sats_pf s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)"""
TWO_STAGE = """
SELECT c.cell AS cell, COUNT(*) AS n FROM (
  SELECT p.cell AS cell, p.geometry AS pg, s.geom_ll AS sg, s.radius_m AS radius_m
  FROM points p JOIN sats_pf s ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)) c
WHERE ST_DWithin(ST_GeomFromWKB(c.pg, 4326)::geography, ST_GeomFromWKB(c.sg, 4326)::geography, c.radius_m, true)
GROUP BY c.cell"""
PRECAST = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM (SELECT cell, ST_GeomFromWKB(geometry) AS g, ST_GeomFromWKB(geometry, 4326)::geography AS gg FROM points) p
JOIN (SELECT radius_m, rdeg, ST_GeomFromWKB(geom_pl) AS g, ST_GeomFromWKB(geom_ll, 4326)::geography AS gg FROM sats_pf) s
  ON ST_DWithin(p.g, s.g, s.rdeg) AND ST_DWithin(p.gg, s.gg, s.radius_m, true)
GROUP BY p.cell"""


def timed(q, tables, reps=2):
    geo.sql(q, tables=tables).to_arrow()  # warm-up
    best, res = None, None
    for _ in range(reps):
        t0 = time.perf_counter(); res = geo.sql(q, tables=tables).to_arrow(); el = time.perf_counter() - t0
        best = el if best is None else min(best, el)
    return res, best


def counts(res):
    return dict(zip(res["cell"].to_pylist(), res["n"].to_pylist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,4000,16000")
    ap.add_argument("--compare-at", type=int, default=16000)
    ap.add_argument("--full", type=int, default=0, help="also run this many places once, unfiltered and prefiltered")
    ap.add_argument("--variants", action="store_true", help="also time the two-stage and pre-cast rewrites")
    ap.add_argument("--sats", type=int, default=11178)
    ap.add_argument("--places-total", type=int, default=173251, help="places generated from the seed")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", default="issue3_results.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sizes = [int(s) for s in a.sizes.split(",")]
    nmax = max(sizes + [a.compare_at, a.full, a.places_total])
    plon, plat = sphere_points(rng, nmax, 72)   # same data for any requested sizes
    slon, slat = sphere_points(rng, a.sats, 82)
    srad = rng.uniform(400e3, 1000e3, a.sats)
    tmp = Path(tempfile.mkdtemp(prefix="cugeo_issue3_"))
    pq.write_table(pa.table({"radius_m": srad, "geometry": wkb(slon, slat)}), tmp / "sats.parquet")
    rows, pl, rdeg = prefilter_rows(slon, slat, srad)
    pq.write_table(pa.table({"radius_m": srad[rows], "rdeg": rdeg[rows], "geom_ll": wkb(slon[rows], slat[rows]),
                             "geom_pl": wkb(pl, slat[rows])}), tmp / "sats_pf.parquet")

    def tables_for(n):
        f = tmp / f"points_{n}.parquet"
        if not f.exists():
            pq.write_table(pa.table({"cell": np.arange(n, dtype=np.int64), "geometry": wkb(plon[:n], plat[:n])}), f)
        return {"points": geo.table_from_file(f), "sats": geo.table_from_file(tmp / "sats.parquet"),
                "sats_pf": geo.table_from_file(tmp / "sats_pf.parquet")}

    b = geo.build_identity()
    rep = {"build": [str(b.cuda_sdk.version), str(b.cuda_sdk.provider), str(b.cuda_sdk.profile)],
           "satellites": a.sats, "satellite_rows_with_antimeridian_copies": int(len(rows)), "seed": a.seed, "scaling": []}
    print(f"{'places':>8} {'pairs':>14} {'spheroid s':>11} {'pairs/s':>12} {'sphere s':>9} {'pairs/s':>12} {'within':>10}")
    for n in sizes:
        t = tables_for(n)
        r1, s1 = timed(UNFILTERED.format(mode="true"), t)
        _, s2 = timed(UNFILTERED.format(mode="false"), t)
        pairs = n * a.sats
        within = int(sum(r1["n"].to_pylist()))
        rep["scaling"].append({"places": n, "pairs": pairs, "spheroid_s": s1, "sphere_s": s2, "pairs_within": within})
        print(f"{n:>8} {pairs:>14,} {s1:>11.2f} {pairs / s1:>12,.0f} {s2:>9.2f} {pairs / s2:>12,.0f} {within:>10,}")

    def compare(n, reps=2):
        t = tables_for(n)
        ru, su = timed(UNFILTERED.format(mode="true"), t, reps)
        rp, sp = timed(PREFILTERED, t, reps)
        rc, sc = timed(PLANAR_ONLY, t, 1)
        cu, cp = counts(ru), counts(rp)
        out = {"places": n, "unfiltered_s": su, "prefiltered_s": sp, "planar_only_s": sc,
               "candidates_after_prefilter": int(rc["candidates"][0].as_py()), "all_pairs": n * a.sats,
               "places_identical": int(sum(cu.get(i, 0) == cp.get(i, 0) for i in range(n))),
               "pairs_within": int(sum(cu.values()))}
        if a.variants:
            r2, s2 = timed(TWO_STAGE, t, reps); r3, s3 = timed(PRECAST, t, reps)
            out.update({"two_stage_s": s2, "two_stage_identical": counts(r2) == cp,
                        "precast_s": s3, "precast_identical": counts(r3) == cp})
        geo_rate = out["candidates_after_prefilter"] / max(sp - sc, 1e-9)
        out["geodesic_pairs_per_s_after_prefilter_estimate"] = geo_rate
        print(json.dumps(out, indent=1))
        problems = []
        if out["places_identical"] != n:
            problems.append(f"prefiltered counts differ at {n - out['places_identical']} of {n} places")
        if a.variants and not (out["two_stage_identical"] and out["precast_identical"]):
            problems.append("a rewritten query gave different counts")
        print(("FAIL: " + "; ".join(problems)) if problems else f"PASS: identical counts at all {n:,} places")
        failures.extend(problems)
        return out

    failures = []
    rep["prefilter_compare"] = compare(a.compare_at)
    if a.full:
        rep["full"] = compare(a.full, reps=1)
    rep["failures"] = failures
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("wrote", a.out)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
