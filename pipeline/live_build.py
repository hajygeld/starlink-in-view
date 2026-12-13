"""Build one live window of the site from a propagated SupGP window.

  run_day (25°, 40°; counts saved once) -> web_export (positions, grids, check sample)
  -> web_tables (cities, countries) -> pack into <site>/data/<tag>/
  -> browser-code check on the served files (node) -> methods.json -> <site>/latest.json

Each build lives under its own path (the window's tag plus the build time), so a browser can
never mix files from two builds, even when the same window is rebuilt; latest.json is the only
file that changes name-for-name and the page fetches it uncached.

    python pipeline/live_build.py --tag 2026-12-07T0200 --data work/live --validated static/methods_validated.json \
        --pop static/pop_0.25.npy --assign static/cell_country_pop.parquet --places static/places.csv \
        --ne static/countries.csv --static-dir static --engine cpu --site site [--binary]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def run(*args, exe=sys.executable):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([exe, *map(str, args)], check=True)


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def position_check(d, tag):
    """This period's comparison with SpaceX's predictions, or None; a result for another period is never used."""
    pc = load(d / "validate_positions.json")
    if pc is not None and pc.get("tag") != tag:
        print(f"WARNING: position check is for {pc.get('tag')}, not {tag}; leaving it out", file=sys.stderr)
        return None
    return pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--validated", required=True)
    ap.add_argument("--pop", required=True)
    ap.add_argument("--assign", required=True)
    ap.add_argument("--places", required=True)
    ap.add_argument("--ne", required=True)
    ap.add_argument("--static-dir", required=True, help="borders.json, cividis.json")
    ap.add_argument("--engine", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--site", required=True)
    ap.add_argument("--binary", action="store_true", help="serve gzip files (.gz) instead of base64 text")
    ap.add_argument("--node", default="node")
    a = ap.parse_args()
    d, site = Path(a.data), Path(a.site)
    raw = d / f"build_{a.tag}"; raw.mkdir(parents=True, exist_ok=True)
    build_id = f"{a.tag}_b{dt.datetime.now(dt.timezone.utc):%H%M%S}"
    served = site / "data" / build_id
    states, itrf = d / f"states_{a.tag}.npz", d / f"itrf_{a.tag}.npz"
    eng = ["--engine", a.engine]

    runs = []
    for e in (25, 40):
        rd = d / f"run_{a.tag}_e{e}"
        run(HERE / "run_day.py", itrf, "--pop", a.pop, "--eps", e, "--out", rd, "--save-counts", *eng)
        runs.append(rd)
    run(HERE / "web_export.py", "--states", states, "--itrf", itrf, "--runs", *runs, "--pop", a.pop, "--out", raw, *eng)
    run(HERE / "web_tables.py", "--itrf", itrf, "--assign", a.assign, "--places", a.places, "--ne", a.ne,
        "--runs", *runs, "--out", raw, *eng)
    for f in ("borders.json", "cividis.json"):
        shutil.copy(Path(a.static_dir) / f, raw / f)
    np.load(a.pop).astype(np.float32).tofile(raw / "pop_025.bin")   # hover readout; one source of truth
    for rd in runs:                                                  # 1.5 GB per mask, no longer needed
        (rd / "counts.u8").unlink(missing_ok=True)

    if served.exists():
        shutil.rmtree(served)
    run(HERE / "web_pack.py", raw, served, *(["--binary"] if a.binary else []))

    browser = None
    try:
        run(ROOT / "web" / "test_skycalc.mjs", served, raw, raw / "browser_check.json", exe=a.node)
        browser = load(raw / "browser_check.json")
    except Exception as e:  # noqa: BLE001
        # the page then reports the check as not run instead of quoting an older result
        print("WARNING: browser-code check did not run:", e, file=sys.stderr)

    prop = load(d / f"propagate_{a.tag}.json")
    prop.pop("epoch_unix_by_norad", None)
    live = {"tag": a.tag, "t0_utc": prop["t0_utc"], "hours": prop["hours"], "built_utc": prop.get("built_utc"),
            "engine": a.engine, "propagation": prop, "position_check": position_check(d, a.tag),
            "checks": load(raw / "checks.json"), "browser_check": browser,
            "positions_encoding": load(served / "sats.json")["positions"], "summary": {}}
    for e, rd in zip((25, 40), runs):
        s = load(rd / "summary.json")
        live["summary"][str(e)] = {k: s[k] for k in ("n_sats", "pop_mean_day", "worst_minute_pop_ge_1",
                                                     "worst_minute_min_populated", "pop_in_cells_ever_zero",
                                                     "populated_cells_ever_zero", "pair_tests", "kernel_s_total")}
    z = np.load(runs[1] / "cell_zero_minutes.npy"); pop = np.load(a.pop)
    lat = -90 + 0.125 + 0.25 * np.arange(z.shape[0]); gp = (pop * (z > 0)).sum(axis=1)
    live["gap40_by_latitude"] = {"total": float(gp.sum()), "north_of_56": float(gp[lat >= 56].sum()),
                                 "56_to_62": float(gp[(lat >= 56) & (lat < 62)].sum()),
                                 "north_of_62": float(gp[lat >= 62].sum()),
                                 "equatorial_pm5": float(gp[np.abs(lat) < 5].sum())}
    m = load(a.validated)
    m["live"] = live
    (served / "methods.json").write_text(json.dumps(m, indent=1))
    latest = {"tag": a.tag, "build": build_id, "t0_utc": live["t0_utc"], "built_utc": live["built_utc"],
              "data": f"data/{build_id}/"}
    (site / "latest.json").write_text(json.dumps(latest))
    print(json.dumps(latest | {"summary": live["summary"]}, indent=1))


if __name__ == "__main__":
    main()
