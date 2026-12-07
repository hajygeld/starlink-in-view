"""Per-country, population-weighted in-view statistics.

Cells whose centre falls in a country carry that cell's population. Cells whose
centre lands in the sea (coastal cells) are reported separately as unassigned
population rather than silently dropped.

    python pipeline/country_stats.py --join results/join_cugeo_populated.parquet --pop data/pop_0.25.npy \
        --runs results/day_2026-12-04_e25 results/day_2026-12-04_e40 --ne ext/ne/ne_10m_admin_0_countries.shp \
        --out results/country_stats.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--join", required=True)
    ap.add_argument("--pop", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ne", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    pop = np.load(a.pop).ravel()
    j = pq.read_table(a.join).to_pandas()
    if "pop" not in j.columns:
        # cell-centre assignment: a centre exactly on a shared border matches two countries;
        # split its population evenly
        j["w"] = 1.0 / j.groupby("cell")["cell"].transform("size")
        j["pop"] = pop[j["cell"].to_numpy()] * j["w"]
    # else: (cell, adm0, pop) from the 30" pixel assignment, already population-exact
    names = gpd.read_file(a.ne, ignore_geometry=True)[["ADM0_A3", "NAME"]].rename(columns={"ADM0_A3": "adm0", "NAME": "name"})

    out = j.groupby("adm0", as_index=False)["pop"].sum()
    for run in a.runs:
        s = json.loads((Path(run) / "summary.json").read_text())
        e = int(s["eps_deg"])
        mean = np.load(Path(run) / "cell_mean.npy").ravel()
        zero = np.load(Path(run) / "cell_zero_minutes.npy").ravel()
        mn = np.load(Path(run) / "cell_min.npy").ravel()
        c = j["cell"].to_numpy()
        j[f"m{e}"] = mean[c] * j["pop"]
        j[f"z{e}"] = (zero[c] > 0) * j["pop"]
        j[f"zm{e}"] = zero[c] * j["pop"]
        g = j.groupby("adm0").agg(**{f"mean_inview_e{e}": (f"m{e}", "sum"),
                                     f"pop_with_gap_e{e}": (f"z{e}", "sum"),
                                     f"gap_person_minutes_e{e}": (f"zm{e}", "sum")}).reset_index()
        out = out.merge(g, on="adm0")
        out[f"mean_inview_e{e}"] /= out["pop"]
        worst = j.assign(mn=mn[c]).groupby("adm0")["mn"].min().rename(f"worst_cell_min_e{e}")
        out = out.merge(worst, on="adm0")
    out = names.merge(out, on="adm0", how="right").sort_values("pop", ascending=False)
    out.to_csv(a.out, index=False, float_format="%.3f")
    assigned = j["pop"].sum()
    print(f"countries {len(out)}; population assigned {assigned:,.0f} of {pop.sum():,.0f} "
          f"({assigned / pop.sum():.2%}); unassigned (centre at sea) {pop.sum() - assigned:,.0f}")
    cols = ["name", "pop"] + [c for c in out.columns if c.startswith(("mean_inview", "pop_with_gap"))]
    print(out[cols].head(12).to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    gap = out[out.filter(like="pop_with_gap_e40").iloc[:, 0] > 0].sort_values(out.filter(like="pop_with_gap_e40").columns[0], ascending=False)
    print("\nlargest populations with any minute empty above 40°:")
    print(gap[["name", "pop", "pop_with_gap_e40"]].head(10).to_string(index=False, float_format=lambda v: f"{v:,.0f}"))


if __name__ == "__main__":
    main()
