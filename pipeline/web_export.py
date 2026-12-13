"""Export compact data for the "Your sky" page and the video, with the checks
the page's methods panel reports.

Outputs (under --out):
  sats.bin        float32 EME2000 positions, 5-minute nodes, layout [epoch][sat][xyz], km
  rot.bin         float32 GCRS->ITRS matrices for every minute [minute][3][3]
  sats.json       norad list, shell label per satellite, node times, interpolation settings
  grid_e{E}.bin   1° x 10-min animation frames per elevation mask:
                  uint8 mean count over the window's 16 sub-cells x 10 minutes,
                  then a bit-packed "any zero in window" plane (so 1-minute gaps survive)
  checks.json     interpolation error, gap-preservation check, shell summary

    python pipeline/web_export.py --states data/states_2026-12-04_60s.npz --itrf data/itrf_2026-12-04_60s.npz \
        --runs results/day_2026-12-04_e25 results/day_2026-12-04_e40 --out web/data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import array_module, ground_grid, make_counter, open_counts, point_counts_f64  # noqa: E402
from to_itrf import rotation_matrices  # noqa: E402

NODE_STEP_MIN = 5    # satellite position nodes (5 min: max interpolation error ~40 m, see checks)
GRID_WIN_MIN = 10    # animation window
LAGRANGE_N = 8


def lagrange_window(tn, yn, tq, n=LAGRANGE_N):
    """Interpolate yn (nodes, ...) at tq with an n-point window centered on tq.
    The browser implements exactly this (same window rule)."""
    out = np.empty((len(tq),) + yn.shape[1:])
    for k, t in enumerate(tq):
        i = int(np.clip(np.searchsorted(tn, t) - n // 2, 0, len(tn) - n))
        ts, ys = tn[i:i + n], yn[i:i + n]
        w = np.ones(n)
        for a in range(n):
            for b in range(n):
                if a != b:
                    w[a] *= (t - ts[b]) / (ts[a] - ts[b])
        out[k] = np.tensordot(w, ys, axes=(0, 0))
    return out


def shell_labels(r_eme):
    """Inclination from the orbit normal (r(t) x r(t+1 min)), binned to Starlink shells."""
    h = np.cross(r_eme[:, 0, :], r_eme[:, 1, :])
    inc = np.degrees(np.arccos(np.clip(h[:, 2] / np.linalg.norm(h, axis=1), -1, 1)))
    bins = [(0, 38, "33°"), (38, 48, "43°"), (48, 60, "53°"), (60, 80, "70°"), (80, 180, "97.6° polar")]
    lab = np.empty(len(inc), dtype=object)
    for a, b, name in bins:
        lab[(inc >= a) & (inc < b)] = name
    return lab, inc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--itrf", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-sats", type=int, default=600)
    ap.add_argument("--pop")
    ap.add_argument("--sample-cells", type=int, default=1000)
    ap.add_argument("--engine", default="gpu", choices=["gpu", "cpu"])
    a = ap.parse_args()
    cp, to_np = array_module(a.engine)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    checks = {}

    s = np.load(a.states)
    t, r = s["t"], s["r_eme2000_km"]                         # (m,), (n,m,3)
    norad = s["norad"]
    m = len(t)
    nodes = np.arange(0, m, NODE_STEP_MIN)
    allpos = np.ascontiguousarray(r[:, nodes, :].transpose(1, 0, 2), dtype=np.float32)
    # published binaries are capped at 15 MB each: split along the node axis
    nfiles = int(np.ceil(allpos.nbytes / 13e6))
    splits = np.array_split(np.arange(len(nodes)), nfiles)
    files, per = [], []
    for k, idx in enumerate(splits):
        allpos[idx[0]:idx[-1] + 1].tofile(out / f"sats_{k}.bin")
        files.append(f"sats_{k}.bin"); per.append(int(len(idx)))
    for old in out.glob("sats_*.bin"):
        if old.name not in files:
            old.unlink()
    R, *_ = rotation_matrices(t)
    R.astype(np.float32).tofile(out / "rot.bin")

    # interpolation error vs the 60 s source, on a random sample of satellites, every minute
    rng = np.random.default_rng(1)
    pick = rng.choice(r.shape[0], min(a.check_sats, r.shape[0]), replace=False)
    tn = t[nodes].astype(np.float64)
    errs = []
    for i in pick:
        yi = lagrange_window(tn, r[i, nodes, :].astype(np.float32).astype(np.float64), t)
        errs.append(np.linalg.norm(yi - r[i], axis=1))
    errs = np.array(errs)
    checks["interpolation"] = {"node_step_min": NODE_STEP_MIN, "lagrange_points": LAGRANGE_N, "storage": "float32",
                               "sats_checked": int(len(pick)), "epochs_checked": int(m),
                               "max_err_km": float(errs.max()), "p99_err_km": float(np.quantile(errs, 0.99)),
                               "median_err_km": float(np.median(errs))}

    lab, inc = shell_labels(r)
    names, counts = np.unique(lab.astype(str), return_counts=True)
    checks["shells"] = {k: int(v) for k, v in zip(names, counts)}
    (out / "sats.json").write_text(json.dumps({
        "norad": norad.tolist(), "shell": lab.astype(str).tolist(), "inclination_deg": np.round(inc, 2).tolist(),
        "t0_unix": float(t[0]), "node_step_s": NODE_STEP_MIN * 60, "n_nodes": int(len(nodes)),
        "sats_files": files, "nodes_per_file": per,
        "n_minutes": int(m), "lagrange_points": LAGRANGE_N, "frame": "EME2000 (treated as GCRS)",
        "rot": "rot.bin: per-minute GCRS->ITRS, row-major 3x3 float32 (IAU 2006/2000A, IERS EOP)"}))

    # gap-preserving 1° x 10-min animation frames, per mask
    itrf = np.load(a.itrf)["r_itrf_km"]
    lon, lat, p, u = ground_grid(0.25)
    gc = make_counter(p, u, a.engine)
    nwin = (m - 1) // GRID_WIN_MIN + 1
    for run in a.runs:
        eps = json.loads((Path(run) / "summary.json").read_text())["eps_deg"]
        sums = cp.zeros((nwin, 720, 1440), dtype=cp.float32)
        anyz = cp.zeros((nwin, 720, 1440), dtype=cp.bool_)
        nin = np.zeros(nwin)
        saved = open_counts(run)
        for e in range(m):
            w = e // GRID_WIN_MIN if e < m - 1 else nwin - 1
            if saved is not None:
                c = cp.asarray(saved[e]).reshape(720, 1440)
            else:
                c = gc.counts(gc.upload_sats(itrf[:, e, :]), eps).reshape(720, 1440)
            sums[w] += c
            anyz[w] |= (c == 0)
            nin[w] += 1
        mean1 = (sums.reshape(nwin, 180, 4, 360, 4).sum(axis=(2, 4)) / (16 * cp.asarray(nin)[:, None, None]))
        zero1 = anyz.reshape(nwin, 180, 4, 360, 4).any(axis=(2, 4))
        mean_u8 = to_np(cp.clip(cp.rint(mean1), 0, 255).astype(cp.uint8))
        zero_bits = np.packbits(to_np(zero1).reshape(nwin, -1), axis=1)
        with open(out / f"grid_e{int(eps)}.bin", "wb") as f:
            f.write(mean_u8.tobytes()); f.write(zero_bits.tobytes())
        # static 0.25° layers: mean x100 (uint16), minutes with zero (uint16), minimum (uint8)
        with open(out / f"static_e{int(eps)}.bin", "wb") as f:
            f.write(np.rint(np.load(Path(run) / "cell_mean.npy") * 100).astype(np.uint16).tobytes())
            f.write(np.load(Path(run) / "cell_zero_minutes.npy").astype(np.uint16).tobytes())
            f.write(np.load(Path(run) / "cell_min.npy").astype(np.uint8).tobytes())
        # check: every 0.25° cell with a zero minute shows orange in some 1° window
        z025 = np.load(Path(run) / "cell_zero_minutes.npy") > 0
        ever1 = to_np(zero1.any(axis=0))
        covered = ever1[np.nonzero(z025)[0] // 4, np.nonzero(z025)[1] // 4].all() if z025.any() else True
        checks[f"grid_e{int(eps)}"] = {"windows": int(nwin), "shape": [180, 360],
                                       "cells_025_with_gap": int(z025.sum()),
                                       "all_gap_cells_flagged_in_animation": bool(covered),
                                       "bytes": int(mean_u8.nbytes + zero_bits.nbytes)}
        print(json.dumps(checks[f"grid_e{int(eps)}"]))
    # kernel counts at 1,000 random populated cells, every minute, for the browser-vs-kernel test
    if a.pop:
        pop = np.load(a.pop).ravel()
        cells = np.sort(rng.choice(np.flatnonzero(pop > 0), a.sample_cells, replace=False))
        # reference counts at the sample: the CUDA kernel on a GPU, float64 exact on the CPU
        eps_all = [int(json.loads((Path(r) / "summary.json").read_text())["eps_deg"]) for r in a.runs]
        sample = {"cells": cells.tolist(), "lon": lon[cells].tolist(), "lat": lat[cells].tolist(), "eps": eps_all,
                  "reference": "CUDA kernel (float32)" if a.engine == "gpu" else "float64 exact test (CPU)"}
        arrs = {e: np.zeros((m, len(cells)), dtype=np.uint8) for e in eps_all}
        if a.engine == "gpu":
            from inview import GpuCounter
            gs = GpuCounter(p[cells], u[cells])
        for e in range(m):
            if a.engine == "gpu":
                sd = gs.upload_sats(itrf[:, e, :])
                for q in eps_all:
                    arrs[q][e] = to_np(gs.counts(sd, q))
            else:
                c = point_counts_f64(p[cells], u[cells], itrf[:, e, :], eps_all)
                for q in eps_all:
                    arrs[q][e] = np.minimum(c[q], 255)
        for q in eps_all:
            arrs[q].tofile(out / f"sample_counts_e{q}.bin")
        (out / "sample.json").write_text(json.dumps(sample))
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps({k: v for k, v in checks.items() if not k.startswith("grid")}, indent=1))


if __name__ == "__main__":
    main()
