"""Check the binned CPU engine against the float64 KD-tree reference and the GPU kernel.

    python pipeline/validate_cpu_grid.py data/itrf_2026-12-04_60s.npz --epochs 0,480,960 --out results/validate_cpu_grid.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import CpuGridCounter, GpuCounter, cpu_counts, ground_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("itrf")
    ap.add_argument("--epochs", default="0,480,960")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cupy as cp
    import numba
    R = np.load(a.itrf)["r_itrf_km"]
    lon, lat, p, u = ground_grid(0.25)
    cc = CpuGridCounter(p, u); gc = GpuCounter(p, u)
    cc.counts(cc.upload_sats(R[:, 0, :]), 25)  # JIT
    rows, tree = [], None
    for e in map(int, a.epochs.split(",")):
        for eps in (25, 40):
            s = R[:, e, :]
            t0 = time.perf_counter(); c = cc.counts(cc.upload_sats(s), eps).astype(np.int32); tc = time.perf_counter() - t0
            ref, tree = cpu_counts(p, u, s, eps, tree)
            g = cp.asnumpy(gc.counts(gc.upload_sats(s), eps)).astype(np.int32)
            rows.append({"epoch": e, "eps": eps, "cpu_binned_s": tc, "threads": numba.get_num_threads(),
                         "binned_vs_f64_ref_mismatch": int((c != ref).sum()),
                         "binned_vs_gpu_mismatch": int((c != g).sum())})
            print(json.dumps(rows[-1]))
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
