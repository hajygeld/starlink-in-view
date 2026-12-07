"""Basemap and lookup assets for the page.

  borders.json  Natural Earth 1:10m admin-0 boundaries, simplified (0.05°), as lon/lat
                polylines quantized to 0.01° (integers), for an equirectangular canvas
  cividis.json  256-entry Cividis ramp from matplotlib (same colors as the working figures)
  pop_025.bin   GHS-POP 2025 per 0.25° cell, float32, rows south->north (hover readout)

    python pipeline/web_basemap.py --ne ext/ne/ne_10m_admin_0_countries.shp --pop data/pop_0.25.npy --out web/data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import shapely


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ne", required=True)
    ap.add_argument("--pop", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    w = gpd.read_file(a.ne)
    lines = []
    for g in shapely.simplify(w.geometry.boundary.values, a.tol):
        for part in getattr(g, "geoms", [g]):
            c = np.asarray(part.coords)
            if len(c) < 2:
                continue
            q = np.rint(c * 100).astype(int)
            keep = np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]
            q = q[keep]
            if len(q) >= 2:
                lines.append(q.ravel().tolist())
    (out / "borders.json").write_text(json.dumps(lines, separators=(",", ":")))

    cmap = matplotlib.colormaps["cividis"]
    lut = [[int(round(255 * v)) for v in cmap(i / 255)[:3]] for i in range(256)]
    (out / "cividis.json").write_text(json.dumps(lut, separators=(",", ":")))

    np.load(a.pop).astype(np.float32).tofile(out / "pop_025.bin")
    print(f"borders: {len(lines)} polylines, {(out / 'borders.json').stat().st_size / 1e3:.0f} kB; cividis 256; pop grid written")


if __name__ == "__main__":
    main()
