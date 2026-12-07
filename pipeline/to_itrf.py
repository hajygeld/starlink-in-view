"""EME2000 states -> Earth-fixed (ITRS) positions and WGS 84 sub-satellite points.

Rotation: IAU 2006/2000A celestial-to-terrestrial matrix (erfa.c2t06a) per epoch,
with UT1-UTC and polar motion from the IERS tables astropy downloads
(finals2000A). EME2000 is treated as GCRS; the frame bias between them is
~23 mas (~1 m at LEO), far below anything this analysis resolves.

    python pipeline/to_itrf.py IN.npz OUT.npz
Output adds: r_itrf_km (n,m,3) f64, lon_deg/lat_deg (n,m) f64, h_km (n,m) f32,
dut1_s (m,), xp_rad/yp_rad (m,).
"""
from __future__ import annotations

import sys
import time

import erfa
import numpy as np
from astropy.time import Time
from astropy.utils import iers


def rotation_matrices(t_unix: np.ndarray):
    tm = Time(t_unix, format="unix", scale="utc")
    try:
        tab = iers.IERS_Auto.open()
        dut1 = np.asarray(tab.ut1_utc(tm).to_value("s"))
        xp, yp = (np.asarray(q.to_value("rad")) for q in tab.pm_xy(tm))
        src = "IERS_Auto (finals2000A)"
    except Exception as e:  # offline: dUT1 error is <0.9 s, i.e. <0.42 km at the equator
        print(f"WARNING: IERS tables unavailable ({e}); using dUT1=0 and no polar motion")
        dut1 = np.zeros_like(t_unix)
        xp = yp = np.zeros_like(t_unix)
        src = "none"
    tm.delta_ut1_utc = dut1
    tt, ut1 = tm.tt, tm.ut1
    R = erfa.c2t06a(tt.jd1, tt.jd2, ut1.jd1, ut1.jd2, xp, yp)  # (m,3,3), GCRS -> ITRS
    return R, dut1, xp, yp, src


def main(inp: str, out: str):
    t0 = time.time()
    d = np.load(inp)
    t, r = d["t"], d["r_eme2000_km"]
    R, dut1, xp, yp, src = rotation_matrices(t)
    print(f"{len(t)} rotation matrices ({src}); dUT1 range {dut1.min():+.4f}..{dut1.max():+.4f} s")
    r_itrf = np.einsum("mij,nmj->nmi", R, r, optimize=True)
    lon, lat, h = erfa.gc2gd(1, r_itrf * 1000.0)  # 1 = WGS84; metres in, radians/metres out
    np.savez(out, norad=d["norad"], t=t, r_itrf_km=r_itrf,
             lon_deg=np.degrees(lon), lat_deg=np.degrees(lat), h_km=(h / 1000.0).astype(np.float32),
             dut1_s=dut1, xp_rad=xp, yp_rad=yp, as_of=d["as_of"], alt0_km=d["alt0_km"])
    hk = h / 1000.0
    print(f"wrote {out} {r_itrf.shape} in {time.time() - t0:.0f} s; "
          f"height km min/median/max {hk.min():.1f}/{np.median(hk):.1f}/{hk.max():.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
