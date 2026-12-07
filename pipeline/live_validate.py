"""Compare live SupGP/SGP4 positions with SpaceX's own current ephemerides, downloading
only the byte range of each file that covers the window (HTTP Range; the feed supports it).

A MEME file is 4 header lines, then per minute one state line ("YYYYDDDHHMMSS.sss x y z vx vy vz",
EME2000 km) followed by three covariance lines, about 473 bytes per minute. We read the header
(first 400 bytes) for ephemeris_start, then fetch [start of window - margin, end + margin].

    python pipeline/live_validate.py live/data --tag 2026-12-07T0140 --sample 300 --minutes 60 --out live/data/validate_positions.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import re
import urllib.request
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_export import lagrange_window  # noqa: E402

BASE = "https://api.starlink.com/public-files/ephemerides/"
UA = {"User-Agent": "starlink-in-view/0.1"}
STATE = re.compile(rb"^(\d{13}\.\d{3}) +(\S+) +(\S+) +(\S+) +(\S+) +(\S+) +(\S+)\s*$", re.M)
BYTES_PER_MIN = 473


def get(url, rng=None, timeout=60):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
        return r.read()


def parse_t(s: bytes) -> float:
    s = s.decode()
    d = dt.datetime.strptime(s[:4] + " " + s[4:7] + " " + s[7:13], "%Y %j %H%M%S").replace(tzinfo=dt.timezone.utc)
    return d.timestamp() + float("0" + s[13:])


def fetch_window(name, t0, minutes):
    head = get(BASE + name, (0, 399)).decode("ascii", "replace")
    m = re.search(r"ephemeris_start:(\S+ \S+) UTC", head)
    start = dt.datetime.fromisoformat(m.group(1)).replace(tzinfo=dt.timezone.utc).timestamp()
    k = int((t0 - start) // 60)
    if k < 0:
        return None
    lo = max(0, 150 + k * BYTES_PER_MIN - 4000 - k * 2)
    hi = 150 + (k + minutes + 2) * BYTES_PER_MIN + 4000 + k * 2
    body = get(BASE + name, (lo, hi))
    out = {}
    for mm in STATE.finditer(body):
        out[round(parse_t(mm.group(1)))] = [float(mm.group(i)) for i in (2, 3, 4)]
    return start, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    st = np.load(Path(a.data) / f"states_{a.tag}.npz")
    t, norad, R = st["t"], st["norad"], st["r_eme2000_km"]
    t0 = float(t[0])
    manifest = get(BASE + "MANIFEST.txt").decode().split()
    by_norad = {}
    for name in manifest:
        p = name.split("_")
        if len(p) > 2 and p[0] == "MEME" and p[1].isdigit():
            by_norad[int(p[1])] = name
    common = [n for n in norad if int(n) in by_norad]
    rng = np.random.default_rng(7)
    pick = rng.choice(common, min(a.sample, len(common)), replace=False)
    idx = {int(n): i for i, n in enumerate(norad)}
    errs, ages, used, fetched_bytes = [], [], 0, 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_window, by_norad[int(n)], t0, a.minutes): int(n) for n in pick}
        for f in cf.as_completed(futs):
            n = futs[f]
            try:
                res = f.result()
            except Exception:
                continue
            if not res:
                continue
            start, states = res
            i = idx[n]
            ts = np.array(sorted(states), dtype=float)
            if ts.size < 10:
                continue
            xs = np.array([states[int(k)] for k in ts])
            e = []
            for m in range(a.minutes + 1):
                tt = t0 + 60 * m
                if ts[0] + 240 <= tt <= ts[-1] - 240:   # SpaceX epochs are at :42 s; interpolate (8-point Lagrange)
                    ref = lagrange_window(ts, xs, np.array([tt]))[0]
                    e.append(np.linalg.norm(ref - R[i, m]))
            if e:
                errs.append(e); ages.append((t0 - start) / 3600); used += 1
    allerr = np.concatenate(errs)
    rep = {"tag": a.tag, "window_start_utc": dt.datetime.fromtimestamp(t0, dt.timezone.utc).isoformat(),
           "satellites_compared": used, "minutes": a.minutes, "comparisons": int(allerr.size),
           "position_diff_km": {"median": float(np.median(allerr)), "p90": float(np.quantile(allerr, 0.9)),
                                "p99": float(np.quantile(allerr, 0.99)), "max": float(allerr.max())},
           "spacex_prediction_age_h_at_window_start": {"median": float(np.median(ages)), "max": float(np.max(ages))},
           "method": "SpaceX MEME EME2000 states via HTTP Range vs SupGP+SGP4 converted to GCRS"}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
