"""Like-for-like timing: the same exact in-view algorithm on CPU (Numba, all
cores, float32) and GPU (CUDA kernel, float32), plus the KD-tree float64
reference. Results agree to within float32 rounding at the elevation boundary.

    python pipeline/bench_cpu_gpu.py data/itrf_2026-12-04_60s.npz --epochs 0,480,960
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import GpuCounter, cpu_counts, cpu_counts_numba, ground_grid  # noqa: E402


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("itrf")
    ap.add_argument("--eps", type=float, default=25.0)
    ap.add_argument("--grid", type=float, default=0.25)
    ap.add_argument("--epochs", default="0,480,960")
    ap.add_argument("--out", default="results/bench_cpu_gpu.json")
    a = ap.parse_args()
    import cupy as cp
    import numba

    d = np.load(a.itrf)
    R = d["r_itrf_km"]
    lon, lat, p, u = ground_grid(a.grid)
    gc = GpuCounter(p, u)
    dev = cp.cuda.runtime.getDeviceProperties(0)
    rep = {"cpu": cpu_name(), "cpu_threads": numba.get_num_threads(), "gpu": dev["name"].decode(),
           "n_points": len(p), "n_sats": int(R.shape[0]), "eps_deg": a.eps, "runs": []}
    cpu_counts_numba(p[:1000], u[:1000], R[:, 0, :], a.eps)  # JIT compile
    tree = None
    for e in map(int, a.epochs.split(",")):
        s = R[:, e, :]
        sd = gc.upload_sats(s)
        gc.counts(sd, a.eps); cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            g = gc.counts(sd, a.eps)
        cp.cuda.Device().synchronize()
        tg = (time.perf_counter() - t0) / 10
        g = cp.asnumpy(g).astype(np.int32)

        t0 = time.perf_counter(); c32 = cpu_counts_numba(p, u, s, a.eps); tn = time.perf_counter() - t0
        t0 = time.perf_counter(); c64, tree = cpu_counts(p, u, s, a.eps, tree); tk = time.perf_counter() - t0
        r = {"epoch": e, "gpu_kernel_s": tg, "cpu_numba_s": tn, "cpu_kdtree_f64_s": tk,
             "speedup_vs_numba": tn / tg, "speedup_vs_kdtree": tk / tg,
             "gpu_vs_numba_mismatch": int((g != c32).sum()),
             "gpu_vs_f64_mismatch": int((g != c64).sum()),
             "numba_vs_f64_mismatch": int((c32 != c64).sum())}
        rep["runs"].append(r)
        print(json.dumps(r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
