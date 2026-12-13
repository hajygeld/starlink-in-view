"""City summaries (float64, exact city coordinates) and the country table for the page.

cities.json: name, country, lat, lon, pop_max and per mask: mean in view, minutes with
             zero, min and the UTC minutes that were empty (float64 elevation test)
countries.json: population (30" assignment + nearest fill), pop-weighted mean in view,
             people in cells with any empty minute, worst-minute share covered (per mask)

    python pipeline/web_tables.py --itrf data/itrf_2026-12-04_60s.npz --assign results/cell_country_pop.parquet \
        --places ext/places/ne_10m_populated_places_simple.shp --ne ext/ne/ne_10m_admin_0_countries.shp \
        --runs results/day_2026-12-04_e25 results/day_2026-12-04_e40 --out web/data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import array_module, geodetic_to_ecef, ground_grid, make_counter, open_counts, point_counts_f64  # noqa: E402


def read_table(path):
    """Shapefile (via geopandas) or a CSV extract of it (no geopandas needed)."""
    if str(path).endswith(".csv"):
        return pd.read_csv(path, keep_default_na=False, na_values=[""])
    import geopandas as gpd
    return gpd.read_file(path, ignore_geometry=True)


def city_counts_f64(cp, P, U, sats, eps_list, chunk=1000):
    """float64 exact counts for k ground points at one epoch -> {eps: (k,)}"""
    s = cp.asarray(sats[np.isfinite(sats).all(axis=1)])
    out = {e: np.zeros(len(P), dtype=np.int32) for e in eps_list}
    for i in range(0, len(P), chunk):
        p = cp.asarray(P[i:i + chunk]); u = cp.asarray(U[i:i + chunk])
        D = s[None, :, :] - p[:, None, :]
        sin_el = cp.einsum("kns,ks->kn", D, u) / cp.linalg.norm(D, axis=2)
        for e in eps_list:
            out[e][i:i + chunk] = cp.asnumpy((sin_el >= np.sin(np.radians(e))).sum(axis=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--itrf", required=True)
    ap.add_argument("--assign", required=True)
    ap.add_argument("--places", required=True)
    ap.add_argument("--ne", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="gpu", choices=["gpu", "cpu"])
    a = ap.parse_args()
    cp, to_np = array_module(a.engine)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.itrf)
    R, t = d["r_itrf_km"], d["t"]
    m = len(t)
    runs = {int(json.loads((Path(r) / "summary.json").read_text())["eps_deg"]): Path(r) for r in a.runs}
    eps_list = sorted(runs)

    # official country names (pipeline/country_names.py), used for the cities and the country table
    ne = read_table(a.ne)
    names = ne[["ADM0_A3", "NAME"]].rename(columns={"ADM0_A3": "adm0", "NAME": "name"})
    if "SEARCH" in ne:                           # other names the page's country filter should find
        names["alt"] = ne["SEARCH"].where(ne["SEARCH"].fillna("") != "")
    elif "NAME_SHORT" in ne:
        names["alt"] = ne["NAME_SHORT"].where(ne["NAME_SHORT"] != ne["NAME"])
    name_of = dict(zip(names.adm0, names.name))
    # the places file uses ISO codes where Natural Earth's country table uses its own
    ISO_TO_NE = {"SSD": "SDS", "PSE": "PSX", "ESH": "SAH", "ALA": "ALD"}

    # ---- cities (float64, exact coordinates)
    pl = read_table(a.places)
    pl = pl[["name", "nameascii", "namealt", "namepar", "adm0name", "adm0_a3", "latitude", "longitude", "pop_max"]].copy()
    pl["name"] = pl["name"].map(lambda s: " ".join(str(s).split()))

    def alts(row):
        out = {str(row.nameascii)} if isinstance(row.nameascii, str) else set()
        for f in (row.namealt, row.namepar):
            if isinstance(f, str):
                out.update(x.strip() for x in f.split("|") if x.strip())
        if row.name.startswith("St. "):
            out.add("Saint " + row.name[4:])
        out.discard(row.name)
        return sorted(out)
    P, U = geodetic_to_ecef(pl["longitude"].to_numpy(), pl["latitude"].to_numpy())
    counts = {e: np.zeros((m, len(pl)), dtype=np.uint8) for e in eps_list}
    for k in range(m):
        c = city_counts_f64(cp, P, U, R[:, k, :], eps_list) if a.engine == "gpu" else point_counts_f64(P, U, R[:, k, :], eps_list)
        for e in eps_list:
            counts[e][k] = np.minimum(c[e], 255)
    cities = []
    for j, row in enumerate(pl.itertuples(index=False)):
        rec = {"name": row.name, "alt": alts(row), "country": name_of.get(ISO_TO_NE.get(row.adm0_a3, row.adm0_a3), row.adm0name), "adm0": row.adm0_a3,
               "lat": round(float(row.latitude), 4), "lon": round(float(row.longitude), 4), "pop": int(row.pop_max)}
        for e in eps_list:
            col = counts[e][:, j]
            zm = np.flatnonzero(col == 0)
            # zero_min lists every minute with none, so the page's text and strip use one calculation
            rec[f"e{e}"] = {"mean": round(float(col.mean()), 2), "min": int(col.min()), "zero_minutes": int(zm.size),
                            "zero_utc": [str(np.datetime64(int(t[i]), "s"))[11:16] for i in zm[:20]],
                            "zero_min": [int(i) for i in zm]}
        cities.append(rec)
    cities.sort(key=lambda r: -r["pop"])
    (out / "cities.json").write_text(json.dumps(cities, separators=(",", ":"), ensure_ascii=False))

    # ---- countries: worst-minute share covered needs per-minute grid counts
    asg = pd.read_parquet(a.assign)
    codes, cidx = np.unique(asg["adm0"].to_numpy(), return_inverse=True)
    cell_d = cp.asarray(asg["cell"].to_numpy()); cidx_d = cp.asarray(cidx); pop_d = cp.asarray(asg["pop"].to_numpy())
    cpop = cp.bincount(cidx_d, weights=pop_d, minlength=len(codes))
    lon, lat, p, u = ground_grid(0.25)
    gc = make_counter(p, u, a.engine)
    worst = {e: cp.full(len(codes), 2.0) for e in eps_list}
    saved = {e: open_counts(runs[e]) for e in eps_list}
    for k in range(m):
        sd = None if all(saved[e] is not None for e in eps_list) else gc.upload_sats(R[:, k, :])
        for e in eps_list:
            c = cp.asarray(saved[e][k]) if saved[e] is not None else gc.counts(sd, e)
            cov = cp.bincount(cidx_d, weights=pop_d * (c[cell_d] >= 1), minlength=len(codes)) / cpop
            cp.minimum(worst[e], cov, out=worst[e])
    tab = pd.DataFrame({"adm0": codes, "pop": to_np(cpop)})
    for e in eps_list:
        mean = np.load(runs[e] / "cell_mean.npy").ravel()
        zero = np.load(runs[e] / "cell_zero_minutes.npy").ravel()
        cc = asg["cell"].to_numpy()
        g = pd.DataFrame({"adm0": asg["adm0"], "m": mean[cc] * asg["pop"], "z": (zero[cc] > 0) * asg["pop"]}) \
            .groupby("adm0", as_index=False).sum()
        tab = tab.merge(g.rename(columns={"m": f"mean_e{e}", "z": f"pop_gap_e{e}"}), on="adm0")
        tab[f"mean_e{e}"] /= tab["pop"]
        tab[f"worst_share_e{e}"] = to_np(worst[e])
    tab = names.merge(tab, on="adm0", how="right")
    tab["name"] = tab["name"].fillna(tab["adm0"])
    # missing values (a country with no separate short name) are written as null, never as NaN
    rows = [{k: (None if isinstance(v, float) and v != v else round(v, 4) if isinstance(v, float) else v)
             for k, v in r.items()} for r in tab.to_dict("records")]
    (out / "countries.json").write_text(json.dumps(rows, separators=(",", ":"), ensure_ascii=False))
    print(f"cities {len(cities)}; countries {len(rows)}; population {tab['pop'].sum():,.0f}")
    show = tab.sort_values("pop", ascending=False).head(8)
    print(show[["name", "pop"] + [c for c in tab.columns if c.startswith(("mean_", "worst_"))]].to_string(index=False))


if __name__ == "__main__":
    main()
