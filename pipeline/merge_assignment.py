"""Combine the cuGeo point-in-polygon pixel join and the nearest-country fill into
one (cell, adm0, pop) table that carries 100% of the population.

    python pipeline/merge_assignment.py data/join_pixels --pop data/pop_0.25.npy --out results/cell_country_pop.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--pop", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    inside = pd.read_parquet("results/pixel_join_cugeo.parquet")[["cell", "adm0", "pop"]]
    u = pd.read_parquet(f"{a.dir}/unmatched_3857.parquet", columns=["id", "cell", "pop"])
    n = pd.read_parquet(f"{a.dir}/nearest_cugeo.parquet")
    n = n.drop_duplicates("id")  # one assignment per pixel (ties are rare; keep the first)
    fill = u.merge(n, on="id")[["cell", "adm0", "pop"]]
    out = pd.concat([inside, fill]).groupby(["cell", "adm0"], as_index=False)["pop"].sum()
    out.to_parquet(a.out)
    total = np.load(a.pop).sum()
    print(f"inside {inside['pop'].sum():,.0f} + nearest {fill['pop'].sum():,.0f} = {out['pop'].sum():,.0f} "
          f"of {total:,.0f} ({out['pop'].sum() / total:.6%}); rows {len(out):,}")


if __name__ == "__main__":
    main()
