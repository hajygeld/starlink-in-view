"""Aggregate GHS-POP 2025 (30 arcsec, EPSG:4326) to the analysis grid.

Each source pixel is assigned by its centre to one grid cell, so the global
total is preserved exactly. Output rows run south->north, columns west->east,
matching inview.ground_grid (cell centres at -180+s/2 ... and -90+s/2 ...).

    python pipeline/pop_grid.py ext/ghs/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.tif --grid 0.25 --out data/pop_0.25.npy
"""
from __future__ import annotations

import argparse

import numpy as np
import rasterio
from rasterio.windows import Window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tif")
    ap.add_argument("--grid", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=1024)
    a = ap.parse_args()

    nlat, nlon = int(round(180 / a.grid)), int(round(360 / a.grid))
    acc = np.zeros(nlat * nlon, dtype=np.float64)
    total_src = 0.0
    with rasterio.open(a.tif) as src:
        T = src.transform
        cols = np.arange(src.width)
        lon_c = T.c + (cols + 0.5) * T.a
        lon_c = (lon_c + 180.0) % 360.0 - 180.0
        ci = np.clip(np.floor((lon_c + 180.0) / a.grid).astype(np.int64), 0, nlon - 1)
        for r0 in range(0, src.height, a.rows):
            h = min(a.rows, src.height - r0)
            blk = src.read(1, window=Window(0, r0, src.width, h)).astype(np.float64)
            blk[~np.isfinite(blk) | (blk < 0)] = 0.0
            total_src += blk.sum()
            lat_c = T.f + (np.arange(r0, r0 + h) + 0.5) * T.e
            ri = np.clip(np.floor((lat_c + 90.0) / a.grid).astype(np.int64), 0, nlat - 1)
            idx = (ri[:, None] * nlon + ci[None, :]).ravel()
            acc += np.bincount(idx, weights=blk.ravel(), minlength=nlat * nlon)
    pop = acc.reshape(nlat, nlon)
    np.save(a.out, pop)
    print(f"source total {total_src:,.0f}; grid total {pop.sum():,.0f}; "
          f"populated cells {(pop > 0).sum():,} of {pop.size:,}; max cell {pop.max():,.0f}")


if __name__ == "__main__":
    main()
