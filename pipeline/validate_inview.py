"""Validate the GPU in-view kernel against float64 references and time both.

Three-way check on sampled epochs of one day:
  1. brute force float64 (every satellite x a random subset of ground points)
  2. CPU reference (cKDTree candidates + exact test, all ground points)
  3. GPU kernel (float32, all ground points)

    python pipeline/validate_inview.py data/itrf_2026-12-04_60s.npz --eps 25 --grid 0.25
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import GpuCounter, cpu_counts, ground_grid  # noqa: E402


def brute64(p, u, sats, eps_deg):
    sats = sats[np.isfinite(sats).all(axis=1)]
    sin_e = np.sin(np.radians(eps_deg))
    out = np.zeros(len(p), dtype=np.int32)
    for i0 in range(0, len(p), 2000):
        d = sats[None, :, :] - p[i0:i0 + 2000, None, :]
        dot = np.einsum("ijk,ik->ij", d, u[i0:i0 + 2000])
        out[i0:i0 + 2000] = (dot >= np.linalg.norm(d, axis=2) * sin_e).sum(axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("itrf")
    ap.add_argument("--eps", type=float, default=25.0)
    ap.add_argument("--grid", type=float, default=0.25)
    ap.add_argument("--epochs", default="0,360,720,1080,1440")
    ap.add_argument("--brute-n", type=int, default=20000)
    ap.add_argument("--out", default="results/validation.json")
    a = ap.parse_args()

    d = np.load(a.itrf)
    R = d["r_itrf_km"]
    lon, lat, p, u = ground_grid(a.grid)
    print(f"grid {a.grid} deg: {len(p):,} points; {R.shape[0]:,} satellites; eps {a.eps} deg")
    gc = GpuCounter(p, u)
    import cupy as cp
    rng = np.random.default_rng(0)
    sub = rng.choice(len(p), a.brute_n, replace=False)

    rep = {"grid_deg": a.grid, "n_points": int(len(p)), "n_sats": int(R.shape[0]), "eps_deg": a.eps, "epochs": []}
    tree = None
    for e in map(int, a.epochs.split(",")):
        sats = R[:, e, :]
        # GPU (warm-up on first epoch excluded from timing by a second run)
        sd = gc.upload_sats(sats)
        g = gc.counts(sd, a.eps); cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            g = gc.counts(sd, a.eps)
        cp.cuda.Device().synchronize()
        t_gpu = (time.perf_counter() - t0) / 5
        g = cp.asnumpy(g).astype(np.int32)

        t0 = time.perf_counter()
        c, tree = cpu_counts(p, u, sats, a.eps, tree)
        t_cpu = time.perf_counter() - t0

        b = brute64(p[sub], u[sub], sats, a.eps)
        r = {
            "epoch_index": e,
            "utc": str(np.datetime64(int(d["t"][e]), "s")),
            "gpu_s": t_gpu, "cpu_s": t_cpu,
            "gpu_vs_cpu_mismatch_points": int((g != c).sum()),
            "gpu_vs_cpu_max_abs_diff": int(np.abs(g - c).max()),
            "cpu_vs_brute_mismatch_points": int((c[sub] != b).sum()),
            "mean_count": float(c.mean()), "max_count": int(c.max()),
            "frac_points_zero": float((c == 0).mean()),
            "pair_tests_gpu": int(len(p)) * int(R.shape[0]),
        }
        rep["epochs"].append(r)
        print(json.dumps(r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
