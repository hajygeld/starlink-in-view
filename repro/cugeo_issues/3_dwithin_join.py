"""Geography ST_DWithin joins in cuGeo compare every pair.

Uses seeded synthetic data shaped like the original workload:
  places      random points within 72 degrees of the equator (173,251 are generated,
              and each run uses the first N, so the data does not depend on the sizes)
  satellites  11,178 random points within 82 degrees, each with a radius of 400 to 1,000 km

For each size it times the plain join with the spheroid and with the sphere. Then it runs the
same join with a planar prefilter written in SQL, checks that every place gets the same count,
and exits with status 1 if any count differs.

The venv from `uv sync --locked --no-default-groups` does not include pyarrow, so add it first
(cuGeo pins 25.0.1):

    uv pip install --python .venv/bin/python pyarrow==25.0.1
    export CUGEO_GEOMETRY_CUDF_LIBRARY=.../libcugeo_geometry_cudf.so
    python 3_dwithin_join.py --sizes 1000,4000,16000 --compare-at 16000 [--full 173251] [--variants]

To watch the GPU while it runs: nvidia-smi --query-gpu=utilization.gpu --format=csv -l 1
"""
import argparse
import json
import struct
import tempfile
import time
from pathlib import Path

import cugeo.geometry as geo

# Load cuGeo's native library before pyarrow pulls in the system OpenSSL (see the OpenSSL report).
geo.build_identity()

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

EARTH_RADIUS_M = 6371008.8
MARGIN_DEG = 0.3  # covers the difference between the sphere and the WGS 84 ellipsoid for these radii

PLAIN = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM points p JOIN sats s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry, 4326)::geography,
                ST_GeomFromWKB(s.geometry, 4326)::geography, s.radius_m, {spheroid})
GROUP BY p.cell"""

FILTERED = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM points p JOIN sats_pf s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)
 AND ST_DWithin(ST_GeomFromWKB(p.geometry, 4326)::geography,
                ST_GeomFromWKB(s.geom_ll, 4326)::geography, s.radius_m, true)
GROUP BY p.cell"""

PLANAR_ONLY = """
SELECT COUNT(*) AS candidates
FROM points p JOIN sats_pf s
  ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)"""

TWO_STAGE = """
SELECT c.cell AS cell, COUNT(*) AS n
FROM (SELECT p.cell AS cell, p.geometry AS pg, s.geom_ll AS sg, s.radius_m AS radius_m
      FROM points p JOIN sats_pf s
        ON ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(s.geom_pl), s.rdeg)) c
WHERE ST_DWithin(ST_GeomFromWKB(c.pg, 4326)::geography,
                 ST_GeomFromWKB(c.sg, 4326)::geography, c.radius_m, true)
GROUP BY c.cell"""

PRECAST = """
SELECT p.cell AS cell, COUNT(*) AS n
FROM (SELECT cell, ST_GeomFromWKB(geometry) AS g,
             ST_GeomFromWKB(geometry, 4326)::geography AS gg FROM points) p
JOIN (SELECT radius_m, rdeg, ST_GeomFromWKB(geom_pl) AS g,
             ST_GeomFromWKB(geom_ll, 4326)::geography AS gg FROM sats_pf) s
  ON ST_DWithin(p.g, s.g, s.rdeg) AND ST_DWithin(p.gg, s.gg, s.radius_m, true)
GROUP BY p.cell"""


def wkb_points(lon, lat):
    return pa.array([struct.pack("<BIdd", 1, 1, x, y) for x, y in zip(lon, lat)], pa.binary())


def random_points(rng, n, max_lat):
    s = np.sin(np.radians(max_lat))
    lat = np.degrees(np.arcsin(rng.uniform(-s, s, n)))  # uniform over the sphere's surface
    lon = rng.uniform(-180, 180, n)
    return lon, lat


def planar_bounds(lon, lat, radius_m):
    """A planar radius (degrees) per circle that never excludes a point inside it.

    Combines the circle's latitude half-width with its longitude half-width at its latitude.
    Circles that cross the antimeridian get an extra row shifted by 360 degrees; circles that
    reach a pole get a radius that covers the whole lon/lat plane.
    Returns the source row of each output row, its planar longitude and the radius per circle.
    """
    theta = np.degrees(radius_m / EARTH_RADIUS_M) + MARGIN_DEG
    reaches_pole = np.abs(lat) + theta >= 90
    ratio = np.sin(np.radians(theta)) / np.cos(np.radians(lat))
    half_width = np.where(reaches_pole | (ratio >= 1), 180.0, np.degrees(np.arcsin(np.clip(ratio, 0, 1))))
    radius_deg = np.where(reaches_pole | (half_width >= 180), 1000.0, np.hypot(theta, half_width))

    rows = np.arange(len(lon))
    east = rows[~reaches_pole & (lon + half_width > 180)]
    west = rows[~reaches_pole & (lon - half_width < -180)]
    source = np.concatenate([rows, east, west])
    planar_lon = np.concatenate([lon, lon[east] - 360, lon[west] + 360])
    # with radii under 180 degrees, a point cannot fall within both a circle and its shifted copy
    assert (radius_deg[source][radius_deg[source] < 1000] < 180).all()
    return source, planar_lon, radius_deg


def run(query, tables, repeats=2):
    """Run once to warm up, then `repeats` times; return the last result and the best time."""
    geo.sql(query, tables=tables).to_arrow()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        result = geo.sql(query, tables=tables).to_arrow()
        best = min(best, time.perf_counter() - start)
    return result, best


def counts_by_place(result):
    return dict(zip(result["cell"].to_pylist(), result["n"].to_pylist()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="1000,4000,16000")
    parser.add_argument("--compare-at", type=int, default=16000)
    parser.add_argument("--full", type=int, default=0, help="also compare at this many places (one timed run)")
    parser.add_argument("--variants", action="store_true", help="also run the two-stage and pre-cast rewrites")
    parser.add_argument("--sats", type=int, default=11178)
    parser.add_argument("--places-total", type=int, default=173251)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--out", default="issue3_results.json")
    args = parser.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    rng = np.random.default_rng(args.seed)
    place_lon, place_lat = random_points(rng, max(sizes + [args.compare_at, args.full, args.places_total]), 72)
    sat_lon, sat_lat = random_points(rng, args.sats, 82)
    sat_radius = rng.uniform(400e3, 1000e3, args.sats)

    workdir = Path(tempfile.mkdtemp(prefix="cugeo_dwithin_"))
    pq.write_table(pa.table({"radius_m": sat_radius, "geometry": wkb_points(sat_lon, sat_lat)}),
                   workdir / "sats.parquet")
    source, planar_lon, radius_deg = planar_bounds(sat_lon, sat_lat, sat_radius)
    pq.write_table(pa.table({"radius_m": sat_radius[source], "rdeg": radius_deg[source],
                             "geom_ll": wkb_points(sat_lon[source], sat_lat[source]),
                             "geom_pl": wkb_points(planar_lon, sat_lat[source])}),
                   workdir / "sats_pf.parquet")

    def tables(n):
        path = workdir / f"points_{n}.parquet"
        if not path.exists():
            pq.write_table(pa.table({"cell": np.arange(n), "geometry": wkb_points(place_lon[:n], place_lat[:n])}), path)
        return {"points": geo.table_from_file(path),
                "sats": geo.table_from_file(workdir / "sats.parquet"),
                "sats_pf": geo.table_from_file(workdir / "sats_pf.parquet")}

    build = geo.build_identity()
    report = {"build": [str(build.cuda_sdk.version), str(build.cuda_sdk.provider), str(build.cuda_sdk.profile)],
              "seed": args.seed, "satellites": args.sats, "satellite_rows_with_copies": len(source),
              "scaling": [], "comparisons": []}

    print(f"{'places':>8} {'pairs':>14} {'spheroid s':>11} {'pairs/s':>12} {'sphere s':>9} {'pairs/s':>12} {'matches':>10}")
    for n in sizes:
        result, spheroid_s = run(PLAIN.format(spheroid="true"), tables(n))
        _, sphere_s = run(PLAIN.format(spheroid="false"), tables(n))
        pairs = n * args.sats
        matches = sum(result["n"].to_pylist())
        report["scaling"].append({"places": n, "pairs": pairs, "spheroid_s": spheroid_s,
                                  "sphere_s": sphere_s, "matches": matches})
        print(f"{n:>8} {pairs:>14,} {spheroid_s:>11.2f} {pairs / spheroid_s:>12,.0f} "
              f"{sphere_s:>9.2f} {pairs / sphere_s:>12,.0f} {matches:>10,}")

    failures = []
    for n, repeats in [(args.compare_at, 2)] + ([(args.full, 1)] if args.full else []):
        plain, plain_s = run(PLAIN.format(spheroid="true"), tables(n), repeats)
        filtered, filtered_s = run(FILTERED, tables(n), repeats)
        candidates, planar_s = run(PLANAR_ONLY, tables(n), 1)
        expected = counts_by_place(plain)
        got = counts_by_place(filtered)
        same = sum(expected.get(i, 0) == got.get(i, 0) for i in range(n))
        row = {"places": n, "plain_s": plain_s, "filtered_s": filtered_s, "planar_only_s": planar_s,
               "candidates": candidates["candidates"][0].as_py(), "pairs": n * args.sats,
               "matches": sum(expected.values()), "places_with_same_count": same}
        row["candidates_per_s_beyond_planar_step"] = row["candidates"] / max(filtered_s - planar_s, 1e-9)
        if same != n:
            failures.append(f"{n - same} of {n} places got a different count with the filter")
        if args.variants:
            two_stage, row["two_stage_s"] = run(TWO_STAGE, tables(n), repeats)
            precast, row["precast_s"] = run(PRECAST, tables(n), repeats)
            if counts_by_place(two_stage) != got or counts_by_place(precast) != got:
                failures.append(f"a rewritten query gave different counts at {n} places")
        report["comparisons"].append(row)
        print(json.dumps(row, indent=1))
        print(f"speedup with the filter: {plain_s / filtered_s:.1f}x; same count at {same:,} of {n:,} places")

    report["failures"] = failures
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("\n".join(f"FAIL: {f}" for f in failures) if failures else "PASS: the filter never changed a count")
    print("wrote", args.out)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
