"""Compare live SupGP/SGP4 positions with SpaceX's own current ephemerides across the
whole window, downloading only small byte ranges (HTTP Range; one range per request,
because the server answers multi-range requests with the whole file).

A MEME file is 4 header lines, then per minute one state line ("YYYYDDDHHMMSS.sss x y z vx vy vz",
EME2000 km) followed by three covariance lines, about 473 bytes per minute. The file name
carries the start (day of year and HHMM, e.g. _3401942_ = day 340, 19:42 UTC); the header is
read only if the name does not parse. For each check time (default +0, +6, +12, +18, +23 h)
we fetch about 10 minutes of states with a margin, interpolate SpaceX's states (8-point
Lagrange, they are stamped at :42 s) to whole minutes and compare.

Nothing is stored except the JSON summary.

    python pipeline/live_validate.py work/live --tag 2026-12-07T0200 --sample 300 --out work/live/validate_positions.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_export import lagrange_window  # noqa: E402

BASE = "https://api.starlink.com/public-files/ephemerides/"
UA = {"User-Agent": "starlink-in-view/0.1"}
STATE = re.compile(rb"^(\d{13}\.\d{3}) +(\S+) +(\S+) +(\S+) +(\S+) +(\S+) +(\S+)\s*$", re.M)
BYTES_PER_MIN = 473
HEADER_BYTES = 150


def get(url, rng=None, timeout=60):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
        if rng and r.status != 206:
            raise RuntimeError(f"server ignored the range ({r.status})")
        return r.read()


def parse_t(s: bytes) -> float:
    s = s.decode()
    d = dt.datetime.strptime(s[:4] + " " + s[4:7] + " " + s[7:13], "%Y %j %H%M%S").replace(tzinfo=dt.timezone.utc)
    return d.timestamp() + float("0" + s[13:])


def start_from_name(name, year):
    m = re.match(r"MEME_\d+_[^_]+_(\d{3})(\d{2})(\d{2})_", name)
    if not m:
        return None
    doy, hh, mm = map(int, m.groups())
    return dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc).timestamp() + (doy - 1) * 86400 + hh * 3600 + mm * 60


def fetch_states(name, t0, offsets_min, span_min, year):
    start = start_from_name(name, year)
    if start is None:
        head = get(BASE + name, (0, 399)).decode("ascii", "replace")
        start = dt.datetime.fromisoformat(re.search(r"ephemeris_start:(\S+ \S+) UTC", head).group(1)) \
            .replace(tzinfo=dt.timezone.utc).timestamp()
    states = {}
    for off in offsets_min:
        k = int((t0 + off * 60 - start) // 60)
        if k < 0:
            continue
        lo = max(0, HEADER_BYTES + (k - 6) * BYTES_PER_MIN - 2000 - k * 3)
        hi = HEADER_BYTES + (k + span_min + 6) * BYTES_PER_MIN + 2000 + k * 3
        for mm in STATE.finditer(get(BASE + name, (lo, hi))):
            states[round(parse_t(mm.group(1)))] = [float(mm.group(i)) for i in (2, 3, 4)]
    return start, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--offsets-h", default="0,6,12,18,23")
    ap.add_argument("--span-min", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    st = np.load(Path(a.data) / f"states_{a.tag}.npz")
    t, norad, R = st["t"], st["norad"], st["r_eme2000_km"]
    t0 = float(t[0])
    prop = json.loads((Path(a.data) / f"propagate_{a.tag}.json").read_text())
    epoch = {int(k): v for k, v in prop.get("epoch_unix_by_norad", {}).items()}
    year = dt.datetime.fromtimestamp(t0, dt.timezone.utc).year
    offsets = [int(round(float(h) * 60)) for h in a.offsets_h.split(",")]

    manifest = get(BASE + "MANIFEST.txt").decode().split()
    by_norad = {}
    for name in manifest:
        p = name.split("_")
        if len(p) > 2 and p[0] == "MEME" and p[1].isdigit():
            by_norad[int(p[1])] = name
    rng = np.random.default_rng(int(t0) // 3600)
    pick = rng.choice(norad, min(a.sample, len(norad)), replace=False)
    idx = {int(n): i for i, n in enumerate(norad)}
    per_off = {o: {"err": [], "age": []} for o in offsets}
    attempted, missing, failed, compared = len(pick), 0, 0, 0
    sp_age = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {}
        for n in pick:
            name = by_norad.get(int(n))
            if name is None:
                missing += 1
                continue
            futs[ex.submit(fetch_states, name, t0, offsets, a.span_min, year)] = int(n)
        for f in cf.as_completed(futs):
            n = futs[f]
            try:
                start, states = f.result()
            except Exception:
                failed += 1
                continue
            ts = np.array(sorted(states), dtype=float)
            if ts.size < 10:
                failed += 1
                continue
            xs = np.array([states[int(k)] for k in ts])
            i = idx[n]
            got = False
            for o in offsets:
                for m in range(o, min(o + a.span_min, len(t) - 1) + 1):
                    tt = t0 + 60 * m
                    j = np.searchsorted(ts, tt)
                    if j < 4 or j > ts.size - 4 or ts[j + 3] - ts[j - 4] > 8 * 60 + 5:
                        continue  # need 8 contiguous SpaceX states around tt
                    ref = lagrange_window(ts, xs, np.array([tt]))[0]
                    per_off[o]["err"].append(float(np.linalg.norm(ref - R[i, m])))
                    if n in epoch:
                        per_off[o]["age"].append((tt - epoch[n]) / 3600)
                    got = True
            if got:
                compared += 1
                sp_age.append((t0 - start) / 3600)
            else:
                failed += 1

    rows = []
    for o in offsets:
        e = np.array(per_off[o]["err"])
        if e.size == 0:
            continue
        ag = np.array(per_off[o]["age"]) if per_off[o]["age"] else np.array([np.nan])
        rows.append({"hours_into_window": o / 60, "comparisons": int(e.size),
                     "orbit_age_h_median": float(np.nanmedian(ag)),
                     "diff_km": {"median": float(np.median(e)), "p90": float(np.quantile(e, 0.9)),
                                 "p99": float(np.quantile(e, 0.99)), "max": float(e.max())}})
    rep = {"tag": a.tag, "window_start_utc": dt.datetime.fromtimestamp(t0, dt.timezone.utc).isoformat(),
           "satellites_attempted": int(attempted), "not_in_spacex_manifest": int(missing),
           "failed_or_unusable": int(failed), "satellites_compared": int(compared),
           "span_minutes_per_check": a.span_min, "by_check_time": rows,
           "spacex_file_age_h_at_window_start": {"median": float(np.median(sp_age)) if sp_age else None},
           "method": "SpaceX EME2000 states from single byte-range requests, interpolated to whole minutes, "
                     "against SupGP propagated with SGP4 and converted to GCRS"}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
