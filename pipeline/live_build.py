"""Build the live dataset for the page from a propagated SupGP window.

Steps (all reuse the validated pipeline):
  run_day (25°, 40°) -> web_export (positions, grids) -> web_tables (cities, countries)
  -> live block merged into the validated methods.json -> pack -> page

    python pipeline/live_build.py --tag 2026-12-07T0140 --data live/data --validated web/data/methods.json \
        --pop data/pop_0.25.npy --assign results/cell_country_pop.parquet --places ext/places/ne_10m_populated_places_simple.shp \
        --ne ext/ne/ne_10m_admin_0_countries.shp --out live/site_data [--engine gpu|cpu]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--validated", required=True)
    ap.add_argument("--pop", required=True)
    ap.add_argument("--assign", required=True)
    ap.add_argument("--places", required=True)
    ap.add_argument("--ne", required=True)
    ap.add_argument("--static-dir", default="web/data", help="borders.json, cividis.json, pop_025.bin")
    ap.add_argument("--engine", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)
    raw = out.parent / (out.name + "_raw"); raw.mkdir(parents=True, exist_ok=True)
    states, itrf = d / f"states_{a.tag}.npz", d / f"itrf_{a.tag}.npz"
    runs = []
    eng = ["--engine", a.engine]
    for e in (25, 40):
        rd = d / f"run_{a.tag}_e{e}"
        run(HERE / "run_day.py", itrf, "--pop", a.pop, "--eps", e, "--out", rd, *eng)
        runs.append(rd)
    run(HERE / "web_export.py", "--states", states, "--itrf", itrf, "--runs", *runs, "--out", raw, *eng)
    run(HERE / "web_tables.py", "--itrf", itrf, "--assign", a.assign, "--places", a.places, "--ne", a.ne,
        "--runs", *runs, "--out", raw, *eng)
    for f in ("borders.json", "cividis.json", "pop_025.bin"):
        shutil.copy(Path(a.static_dir) / f, raw / f)

    # live block: same summaries as the validated day, for this window
    prop = json.loads((d / f"propagate_{a.tag}.json").read_text())
    val = d / "validate_positions.json"
    live = {"tag": a.tag, "t0_utc": prop["t0_utc"], "hours": prop["hours"], "propagation": prop, "engine": a.engine,
            "position_check": json.loads(val.read_text()) if val.exists() else None, "summary": {}}
    for e, rd in zip((25, 40), runs):
        s = json.loads((rd / "summary.json").read_text())
        live["summary"][str(e)] = {k: s[k] for k in ("n_sats", "pop_mean_day", "worst_minute_pop_ge_1",
                                                     "worst_minute_min_populated", "pop_in_cells_ever_zero",
                                                     "populated_cells_ever_zero", "pair_tests")}
    z = np.load(runs[1] / "cell_zero_minutes.npy"); pop = np.load(a.pop)
    lat = -90 + 0.125 + 0.25 * np.arange(z.shape[0]); gp = (pop * (z > 0)).sum(axis=1)
    live["gap40_by_latitude"] = {"total": float(gp.sum()), "north_of_56": float(gp[lat >= 56].sum())}
    m = json.loads(Path(a.validated).read_text())
    m["live"] = live
    (raw / "methods.json").write_text(json.dumps(m, indent=1))
    for f in ("checks.json",):
        if not (raw / f).exists():
            shutil.copy(Path(a.static_dir) / f, raw / f)
    shutil.copy(Path(a.static_dir) / "browser_vs_kernel.json", raw / "browser_vs_kernel.json")
    run(HERE / "web_pack.py", raw, out)
    print(json.dumps({k: live[k] for k in ("tag", "t0_utc")} | {"summary": live["summary"]}, indent=1))


if __name__ == "__main__":
    main()
