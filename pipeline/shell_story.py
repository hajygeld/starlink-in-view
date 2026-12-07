"""Which shells supply the satellites above 40° on either side of the 56°N edge?
float64 elevation test at exact city coordinates, every minute of the day.

    python pipeline/shell_story.py data/itrf_2026-12-04_60s.npz web/data/sats.json --out results/shell_story.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inview import geodetic_to_ecef  # noqa: E402

CITIES = [("Copenhagen", 12.5615, 55.6805), ("Moscow", 37.6156, 55.7522),
          ("Stockholm", 18.0973, 59.3508), ("Saint Petersburg", 30.3165, 59.9411)]


def main():
    itrf, meta, out = sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--out") + 1]
    R = np.load(itrf)["r_itrf_km"]
    sh = np.array(json.loads(Path(meta).read_text())["shell"])
    grp = np.where(sh == "53°", "53", np.where((sh == "70°") | np.char.startswith(sh, "97.6"), "70+polar", "33/43"))
    rows = []
    for name, lon, lat in CITIES:
        p, u = geodetic_to_ecef(np.array([lon]), np.array([lat]))
        D = R - p[0]
        el = np.degrees(np.arcsin(np.einsum("nmk,k->nm", D, u[0]) / np.linalg.norm(D, axis=2)))
        above = el >= 40
        tot = int(above.sum())
        rows.append({"city": name, "lat": lat, "sat_minutes_above_40": tot,
                     **{f"share_{g}": float(above[grp == g].sum() / tot) for g in ("53", "70+polar", "33/43")},
                     "median_highest_53_deg": float(np.median(np.max(np.where(grp[:, None] == "53", el, -90), axis=0)))})
    Path(out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
