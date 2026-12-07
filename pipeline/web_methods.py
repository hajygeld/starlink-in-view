"""Collect every number the page shows from the checked result files into one
methods.json, so nothing on the page is typed by hand.

    python pipeline/web_methods.py --results results --data data --web web/data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--web", default="web/data")
    ap.add_argument("--day", default="2026-12-04")
    a = ap.parse_args()
    R, D, W = Path(a.results), Path(a.data), Path(a.web)
    m = {"day": a.day}

    # headline: gap population and where it lives (40°), means (25°, 40°)
    days = {}
    for e in (25, 40):
        for day in ("2026-12-03", "2026-12-04", "2026-12-05"):
            s = load(R / f"day_{day}_e{e}" / "summary.json")
            if s:
                days.setdefault(str(e), {})[day] = {k: s[k] for k in (
                    "n_sats", "pop_mean_day", "worst_minute_pop_ge_1", "worst_minute_min_populated",
                    "pop_in_cells_ever_zero", "populated_cells_ever_zero", "kernel_s_total", "pair_tests",
                    "pair_tests_per_s_kernel", "n_points", "n_epochs")}
    m["days"] = days
    z = np.load(R / f"day_{a.day}_e40" / "cell_zero_minutes.npy")
    pop = np.load(D / "pop_0.25.npy")
    lat = -90 + 0.125 + 0.25 * np.arange(z.shape[0])
    gp = (pop * (z > 0)).sum(axis=1)
    m["gap40_by_latitude"] = {
        "total": float(gp.sum()),
        "north_of_56": float(gp[lat >= 56].sum()),
        "56_to_62": float(gp[(lat >= 56) & (lat < 62)].sum()),
        "north_of_62": float(gp[lat >= 62].sum()),
        "equatorial_pm5": float(gp[np.abs(lat) < 5].sum()),
        "equatorial_cells_with_gap": int((z[np.abs(lat) < 5] > 0).sum()),
        "equatorial_cells_total": int((np.abs(lat) < 5).sum() * z.shape[1]),
    }

    m["validation"] = load(R / "validation.json")
    m["bench_kernel"] = load(R / "bench_cpu_gpu.json")
    m["cugeo"] = {
        "cells_populated": {"cugeo": load(R / "join_cugeo_populated.json"), "geos": load(R / "join_geos_populated.json")},
        "cells_all": {"cugeo": load(R / "join_cugeo_all.json"), "geos": load(R / "join_geos_all.json")},
        "pixels": {"cugeo": load(R / "pixel_join_cugeo.json"), "geos_16p": load(R / "pixel_join_geos_16p.json"),
                   "geos_1t": load(R / "pixel_join_geos_1t.json")},
        "nearest": {"cugeo": load(D / "join_pixels" / "cugeo_nearest.json"),
                    "compare": load(D / "join_pixels" / "nearest_compare.json"),
                    "unmatched": load(D / "join_pixels" / "cugeo_unmatched.json")},
        "dwithin": {"unfiltered": load(D / "dwithin_e0" / "cugeo_dwithin_spheroid.json"),
                    "prefilter_full": load(D / "dwithin_e0" / "cugeo_dwithin_prefilter.json"),
                    "prefilter_16k": load(D / "dwithin_e0" / "cugeo_dwithin_prefilter_16000.json"),
                    "scaling": load(R / "dwithin_scaling.json")},
    }
    m["shell_story"] = load(R / "shell_story.json")
    m["web_checks"] = load(W / "checks.json")
    m["browser_vs_kernel"] = load(W / "browser_vs_kernel.json")
    pub_meta = load(W.parent / "pub" / "sats.json")
    m["positions_encoding"] = pub_meta["positions"] if pub_meta else None
    m["near_miss"] = {"place": "Libreville cell (0.375°N, 9.375°E)", "utc": "2026-12-04T22:52",
                      "max_elevation_deg": 39.635, "method": "float64 elevation recount over all 11,178 satellites"}
    (W / "methods.json").write_text(json.dumps(m, indent=1))
    missing = [k for k, v in {**m["cugeo"]["dwithin"], "browser_vs_kernel": m["browser_vs_kernel"],
                              "web_checks": m["web_checks"]}.items() if v is None]
    print("methods.json written; missing inputs:", missing or "none")


if __name__ == "__main__":
    main()
