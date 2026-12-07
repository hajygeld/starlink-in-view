"""Full-day satellites-in-view run on the GPU.

Per epoch (every minute): exact in-view counts on the whole grid, then
population- and area-weighted summaries. Per cell over the day: mean, min,
minutes with zero satellites. Frames every --frame-every minutes for animation.

    python pipeline/run_day.py data/itrf_2026-12-04_60s.npz --pop data/pop_0.25.npy --eps 25 --out results/day_2026-12-04_e25
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import array_module, ground_grid, make_counter  # noqa: E402

THRESH = (1, 5, 10, 20, 40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("itrf")
    ap.add_argument("--pop", required=True)
    ap.add_argument("--eps", type=float, default=25.0)
    ap.add_argument("--grid", type=float, default=0.25)
    ap.add_argument("--frame-every", type=int, default=5)
    ap.add_argument("--min-height-km", type=float, default=0.0,
                    help="exclude satellites below this height at each epoch (0 = keep all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--save-counts", action="store_true", help="write every minute's counts to <out>/counts.u8 for later steps")
    a = ap.parse_args()
    cp, to_np = array_module(a.engine)

    t_load = time.perf_counter()
    d = np.load(a.itrf)
    R, t = d["r_itrf_km"], d["t"]
    hgt = d["h_km"]
    lon, lat, p, u = ground_grid(a.grid)
    pop = np.load(a.pop).ravel()
    assert pop.size == len(p)
    area_w = np.cos(np.radians(lat))
    t_load = time.perf_counter() - t_load

    gc = make_counter(p, u, a.engine)
    pop_d = cp.asarray(pop)
    area_d = cp.asarray(area_w / area_w.sum())
    pop_tot = float(pop.sum())
    n = len(p)
    csum = cp.zeros(n, dtype=cp.uint32)
    cmin = cp.full(n, 255, dtype=cp.uint8)
    czero = cp.zeros(n, dtype=cp.uint16)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frame_idx = list(range(0, len(t), a.frame_every))
    frames = np.zeros((len(frame_idx), n), dtype=np.uint8)
    saved = np.memmap(out / "counts.u8", dtype=np.uint8, mode="w+", shape=(len(t), n)) if a.save_counts else None

    rows = []
    buf = cp.empty(n, dtype=cp.uint8)
    gpu = a.engine == "gpu"
    ev0, ev1 = (cp.cuda.Event(), cp.cuda.Event()) if gpu else (None, None)
    kern_ms = 0.0
    t_run = time.perf_counter()
    for e in range(len(t)):
        sats = R[:, e, :]
        if a.min_height_km > 0:
            sats = sats[hgt[:, e] >= a.min_height_km]
        sd = gc.upload_sats(sats)
        tk = time.perf_counter()
        if gpu: ev0.record()
        c = gc.counts(sd, a.eps, out=buf)
        if gpu:
            ev1.record(); ev1.synchronize()
            kern_ms += cp.cuda.get_elapsed_time(ev0, ev1)
        else:
            kern_ms += (time.perf_counter() - tk) * 1000.0
        cf = c.astype(cp.float64)
        csum += c
        cp.minimum(cmin, c, out=cmin)
        czero += (c == 0)
        row = {"t": float(t[e]),
               "pop_mean": float((cf * pop_d).sum() / pop_tot),
               "area_mean": float((cf * area_d).sum()),
               "min_populated": int(c[pop_d > 0].min()),
               "max": int(c.max())}
        for k in THRESH:
            row[f"pop_ge_{k}"] = float(pop_d[c >= k].sum() / pop_tot)
            row[f"area_ge_{k}"] = float(area_d[c >= k].sum())
        rows.append(row)
        if e in frame_idx:
            frames[frame_idx.index(e)] = to_np(c)
        if saved is not None:
            saved[e] = to_np(c)
    if gpu: cp.cuda.Device().synchronize()
    if saved is not None:
        saved.flush(); del saved
    t_run = time.perf_counter() - t_run

    m = len(t)
    np.save(out / "cell_mean.npy", (to_np(csum) / m).astype(np.float32).reshape(-1, int(round(360 / a.grid))))
    np.save(out / "cell_min.npy", to_np(cmin).reshape(-1, int(round(360 / a.grid))))
    np.save(out / "cell_zero_minutes.npy", to_np(czero).reshape(-1, int(round(360 / a.grid))))
    np.save(out / "frames_u8.npy", frames)
    np.save(out / "frame_t.npy", t[frame_idx])
    (out / "epochs.json").write_text(json.dumps(rows))
    summ = {
        "eps_deg": a.eps, "grid_deg": a.grid, "engine": a.engine, "n_points": n, "n_sats": int(R.shape[0]), "n_epochs": m,
        "min_height_km": a.min_height_km,
        "pair_tests": int(n) * int(R.shape[0]) * m,
        "kernel_s_total": kern_ms / 1000.0, "loop_s_total": t_run, "load_s": t_load,
        "pair_tests_per_s_kernel": int(n) * int(R.shape[0]) * m / (kern_ms / 1000.0),
        "pop_total": pop_tot,
        "pop_mean_day": float(np.mean([r["pop_mean"] for r in rows])),
        "worst_minute_pop_ge_1": min(r["pop_ge_1"] for r in rows),
        "worst_minute_min_populated": min(r["min_populated"] for r in rows),
        "cells_ever_zero": int((to_np(czero) > 0).sum()),
        "populated_cells_ever_zero": int(((to_np(czero) > 0) & (pop > 0)).sum()),
        "pop_in_cells_ever_zero": float(pop[to_np(czero) > 0].sum()),
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
