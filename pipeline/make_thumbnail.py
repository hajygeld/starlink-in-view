"""Link-preview image (1200x630) in the page's console style, from validated December 4th results.

    python pipeline/make_thumbnail.py results/day_2026-12-04_e40 --methods web/data/methods.json \
        --borders web/data/borders.json --out web/thumb.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

BG, FG, DIM, ZERO = "#0E1116", "#C9D1D9", "#8B949E", "#FF5A36"


def fonts(folder):
    """The page's typefaces if they are available, otherwise matplotlib's defaults."""
    from matplotlib import font_manager
    names = []
    for f, fallback in (("IBMPlexSans-VF.ttf", "sans-serif"), ("IBMPlexMono-Regular.ttf", "monospace")):
        path = Path(folder) / f if folder else None
        if path and path.exists():
            font_manager.fontManager.addfont(str(path))
            names.append(font_manager.FontProperties(fname=str(path)).get_name())
        else:
            names.append(fallback)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--methods", required=True)
    ap.add_argument("--borders", required=True)
    ap.add_argument("--pop", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fonts", default="", help="folder with IBM Plex Sans and Mono, as on the page (optional)")
    a = ap.parse_args()
    m = json.loads(Path(a.methods).read_text())
    g = m["gap40_by_latitude"]
    mean = np.load(Path(a.run) / "cell_mean.npy")
    zero = np.load(Path(a.run) / "cell_zero_minutes.npy")
    cmap = matplotlib.colormaps["cividis"]
    img = cmap(np.clip(mean / 36.0, 0, 1))[..., :3] * 0.55 + np.array([14, 17, 22]) / 255 * 0.45
    zr = np.array(matplotlib.colors.to_rgb(ZERO))
    pop = np.load(a.pop)
    dimz = zr * 0.35 + np.array([14, 17, 22]) / 255 * 0.65
    img[(zero > 0) & (pop <= 0)] = dimz      # gap, nobody lives there
    img[(zero > 0) & (pop > 0)] = zr         # gap where people live

    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0]); ax.set_facecolor(BG)
    ax.imshow(img, origin="lower", extent=(-180, 180, -90, 90), interpolation="nearest")
    for line in json.loads(Path(a.borders).read_text()):
        q = np.array(line).reshape(-1, 2) / 100
        brk = np.flatnonzero(np.abs(np.diff(q[:, 0])) > 180) + 1
        for seg in np.split(q, brk):
            ax.plot(seg[:, 0], seg[:, 1], color=FG, lw=0.25, alpha=0.45)
    ax.axhline(56, color=FG, lw=0.8, ls=(0, (4, 4)), alpha=0.7)
    ax.text(-168, 57.5, "56°N", color=FG, fontsize=11, family="monospace")
    ax.set_xlim(-170, 180); ax.set_ylim(-15, 80); ax.set_aspect(1.35); ax.axis("off")

    tx = fig.add_axes([0.62, 0, 0.38, 1]); tx.axis("off"); tx.set_facecolor(BG)
    sans, mono = fonts(a.fonts)
    tx.text(0.06, 0.88, "STARLINK IN VIEW", color=DIM, fontsize=12, family=mono)
    tx.text(0.06, 0.70, f"{g['total'] / 1e6:.1f} million", color=ZERO, fontsize=38, family=mono)
    tx.text(0.06, 0.64, "people live where, at some moment\non December 4th, 2026, no Starlink\n"
            "satellite was 40 degrees or more\nabove the horizon.", color="#E6EDF3", fontsize=15, family=sans,
            va="top", linespacing=1.35)
    tx.text(0.06, 0.33, f"{100 * g['north_of_56'] / g['total']:.0f}% of them live north of 56°N.", color=FG,
            fontsize=13, family=sans)
    tx.text(0.06, 0.25, "Bright orange: where people live.\nDim orange: where nobody lives.", color=DIM,
            fontsize=11, family=sans, va="top", linespacing=1.4)
    tx.text(0.06, 0.15, "SpaceX's own predictions for 11,178 satellites, checked\nevery minute at every 0.25-degree "
            "grid square.", color=DIM, fontsize=9.5, family=sans, va="top", linespacing=1.4)
    tx.text(0.06, 0.055, "Population: GHS-POP 2025, European Commission JRC (CC BY 4.0).", color=DIM,
            fontsize=9.5, family=sans, va="top")
    fig.savefig(a.out, facecolor=BG, dpi=100)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
