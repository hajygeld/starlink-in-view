"""Extract one UTC day of Starlink states from the ephemcap archive.

For every satellite, the newest SpaceX prediction first listed at or before
the start of the day (``as_of`` = day 00:00 UTC) is interpolated at a fixed
step. That is the constellation as SpaceX forecast it when the day began.
Satellites whose prediction does not span the whole day are left out.

Output (npz): norad (n,), t (m,) Unix s, r_eme2000_km (n, m, 3) float64,
alt0_km (n,), sig24_m (n,).

    python pipeline/extract_day.py 2026-12-04 --step 60 --out data/states_2026-12-04_60s.npz
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FEED = Path(os.environ.get("EPHEMCAP_REPO", "../ephemcap"))  # the private ephemcap archive reader; set EPHEMCAP_REPO
CONFIG = FEED / "config.toml"
sys.path.insert(0, str(FEED))

_archive = None


def _worker_init():
    global _archive
    from ephemcap.reader import Archive
    _archive = Archive.open(str(CONFIG))


def _one(args):
    norad, a, b, step = args
    s = _archive.ephemeris(norad, a, b, step=step, as_of=a)
    if not s.covered.all():
        return norad, None
    return norad, s.r.astype(np.float64)


def candidates(root: Path, a: float, b: float) -> list[dict]:
    c = sqlite3.connect(f"file:{(root / 'index.sqlite').as_posix()}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    q = """WITH latest AS (
             SELECT norad, t0, t1, alt0_km, sig24_m,
                    ROW_NUMBER() OVER (PARTITION BY norad ORDER BY start_utc DESC, first_listed DESC) rk
             FROM files WHERE state='captured' AND norad IS NOT NULL
                          AND first_listed IS NOT NULL AND first_listed <= ?)
           SELECT norad, alt0_km, sig24_m FROM latest
           WHERE rk = 1 AND t0 <= ? AND t1 >= ? ORDER BY norad"""
    rows = [dict(r) for r in c.execute(q, (a, a, b))]
    c.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day", help="UTC date, YYYY-MM-DD")
    ap.add_argument("--step", type=float, default=60.0)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--limit", type=int, default=0, help="first N satellites only (testing)")
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() - 2, 1))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ephemcap import config as config_mod
    root = Path(config_mod.load(str(CONFIG)).root)

    a = dt.datetime.fromisoformat(args.day).replace(tzinfo=dt.timezone.utc).timestamp()
    b = a + args.hours * 3600.0
    rows = candidates(root, a, b)
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} satellites with a prediction spanning {args.day} (+{args.hours} h)", flush=True)

    t = a + np.arange(int(round((b - a) / args.step)) + 1) * args.step
    out_r = {}
    t_start = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as ex:
        jobs = ((r["norad"], a, b, args.step) for r in rows)
        for i, (norad, r) in enumerate(ex.map(_one, jobs, chunksize=16), 1):
            if r is not None:
                out_r[norad] = r
            if i % 1000 == 0:
                print(f"  {i}/{len(rows)}  {time.time() - t_start:.0f} s", flush=True)

    keep = [r for r in rows if r["norad"] in out_r]
    norad = np.array([r["norad"] for r in keep], dtype=np.int64)
    R = np.stack([out_r[n] for n in norad])
    meta = {r["norad"]: r for r in keep}
    alt0 = np.array([meta[n]["alt0_km"] for n in norad], dtype=np.float64)
    sig24 = np.array([meta[n]["sig24_m"] if meta[n]["sig24_m"] is not None else np.nan for n in norad])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, norad=norad, t=t, r_eme2000_km=R, alt0_km=alt0, sig24_m=sig24,
             as_of=np.float64(a), source=np.array("SpaceX public ephemerides via ephemcap"))
    print(f"wrote {args.out}: {R.shape} in {time.time() - t_start:.0f} s "
          f"(dropped {len(rows) - len(keep)} not fully covered)")


if __name__ == "__main__":
    main()
