"""Working figures (not the final public visual).

    python pipeline/plot_maps.py results/day_2026-12-04_e25 results/day_2026-12-04_e40 --ne ext/ne/ne_10m_admin_0_countries.shp
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Sequential single-hue ramp (light -> dark), steps 100..700 of the reference blue.
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE)
SURFACE, INK, INK2, EDGE = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"


def base(ax, world):
    ax.set_facecolor(SURFACE)
    world.boundary.plot(ax=ax, color=EDGE, linewidth=0.25)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
    ax.tick_params(colors=INK2, labelsize=7, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("e25"); ap.add_argument("e40")
    ap.add_argument("--ne", required=True)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    world = gpd.read_file(a.ne)
    ext = (-180, 180, -90, 90)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2})

    for run in (a.e25, a.e40):
        s = json.loads((Path(run) / "summary.json").read_text())
        m = np.load(Path(run) / "cell_mean.npy")
        fig, ax = plt.subplots(figsize=(11, 5.8), facecolor=SURFACE)
        base(ax, world)
        im = ax.imshow(m, origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=np.percentile(m, 99.5),
                       interpolation="nearest", zorder=0)
        cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01)
        cb.outline.set_visible(False); cb.ax.tick_params(colors=INK2, labelsize=7, length=0)
        cb.set_label(f"satellites above {s['eps_deg']:.0f}° (24 h mean)", color=INK2)
        ax.set_title(f"Starlink satellites in view, 2026-12-04 UTC: elevation ≥ {s['eps_deg']:.0f}°  "
                     f"({s['n_sats']:,} satellites, SpaceX ephemerides)", loc="left", color=INK, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"mean_inview_e{int(s['eps_deg'])}.png", dpi=170)
        plt.close(fig)

    # minutes with zero satellites above 40 deg
    z = np.load(Path(a.e40) / "cell_zero_minutes.npy").astype(float)
    z[z == 0] = np.nan
    fig, ax = plt.subplots(figsize=(11, 5.8), facecolor=SURFACE)
    base(ax, world)
    im = ax.imshow(z, origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=np.nanpercentile(z, 99),
                   interpolation="nearest", zorder=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01)
    cb.outline.set_visible(False); cb.ax.tick_params(colors=INK2, labelsize=7, length=0)
    cb.set_label("minutes in the day with no satellite above 40°", color=INK2)
    ax.set_title("Where the sky went empty above 40°, 2026-12-04 UTC (blank = never)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "zero_minutes_e40.png", dpi=170); plt.close(fig)

    # population-weighted mean over the day, one series per elevation -> two separate panels share no axis
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2), facecolor=SURFACE)
    for ax, run in zip(axs, (a.e25, a.e40)):
        rows = json.loads((Path(run) / "epochs.json").read_text())
        s = json.loads((Path(run) / "summary.json").read_text())
        h = (np.array([r["t"] for r in rows]) - rows[0]["t"]) / 3600
        ax.plot(h, [r["pop_mean"] for r in rows], color=BLUE[4], linewidth=2)
        ax.set_facecolor(SURFACE)
        ax.set_title(f"Average person: satellites above {s['eps_deg']:.0f}°", loc="left", fontsize=10)
        ax.set_xlabel("hours UTC"); ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 6))
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6); ax.tick_params(colors=INK2, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(); fig.savefig(out / "pop_mean_timeseries.png", dpi=170); plt.close(fig)
    print("figures in", out)


if __name__ == "__main__":
    main()
