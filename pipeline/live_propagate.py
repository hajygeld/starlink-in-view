"""Live positions from CelesTrak SupGP (OMM fitted to SpaceX's public Starlink ephemerides).

Propagates every OMM with SGP4 (vectorized sgp4 SatrecArray) at 60 s over the window
[t0, t0 + hours], converts TEME -> ITRS (GMST 1982 + polar motion, the frame SGP4
is defined in) and ITRS -> GCRS with the same IAU 2006/2000A matrices the rest of the
pipeline uses. Writes the two files the pipeline already consumes:

  states_<tag>.npz : norad, t, r_eme2000_km (treated as GCRS), alt0_km, sig24_m (nan), as_of
  itrf_<tag>.npz   : norad, t, r_itrf_km, lon_deg, lat_deg, h_km, dut1_s, xp_rad, yp_rad

    python pipeline/live_propagate.py live/raw/supgp_starlink.json --t0 auto --hours 24 --out-dir live/data
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import erfa
import numpy as np
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from to_itrf import rotation_matrices  # noqa: E402


def load_omm(path):
    """Parse every OMM record. Records that SGP4 cannot initialize are counted, not hidden, and
    when a satellite appears more than once only its newest element set is kept."""
    recs = json.loads(Path(path).read_text())
    parsed, failed = {}, 0
    duplicates = 0
    for r in recs:
        try:
            s = Satrec()
            omm.initialize(s, {k: str(v) for k, v in r.items()})
            n = int(r["NORAD_CAT_ID"])
            epoch = dt.datetime.fromisoformat(r["EPOCH"]).timestamp()
        except Exception:
            failed += 1
            continue
        if n in parsed:
            duplicates += 1
            if epoch <= parsed[n][0]:
                continue
        parsed[n] = (epoch, s, r)
    keep = [parsed[n] for n in sorted(parsed)]
    counts = {"n_records": len(recs), "n_parse_failed": failed, "n_duplicate_records": duplicates}
    return [s for _, s, _ in keep], [r for _, _, r in keep], counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("omm")
    ap.add_argument("--t0", default="auto", help="UTC start, ISO, or 'auto' = now floored to 10 min")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-height-km", type=float, default=150.0, help="drop decayed/invalid propagations")
    ap.add_argument("--downloaded", type=float, default=None, help="Unix time the SupGP file was downloaded")
    ap.add_argument("--reused-download", type=float, default=None,
                    help="Unix time of an earlier SupGP download reused because CelesTrak could not be reached")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    if a.t0 == "auto":
        now = dt.datetime.now(dt.timezone.utc)
        t0 = now.replace(minute=now.minute - now.minute % 10, second=0, microsecond=0)
    else:
        t0 = dt.datetime.fromisoformat(a.t0).replace(tzinfo=dt.timezone.utc)
    t = t0.timestamp() + np.arange(int(round(a.hours * 60)) + 1) * 60.0
    tag = t0.strftime("%Y-%m-%dT%H%M")

    sats, recs, counts = load_omm(a.omm)
    if len(sats) < 1000:
        sys.exit(f"only {len(sats)} usable orbits in {a.omm}; refusing to build a period from it")
    arr = SatrecArray(sats)
    jd = 2440587.5 + t / 86400.0
    jd_i = np.floor(jd); jd_f = jd - jd_i
    err, r_teme, _ = arr.sgp4(jd_i, jd_f)                      # (n, m, 3) km, TEME
    r_teme = np.where(err[..., None] == 0, r_teme, np.nan)

    # TEME -> PEF (GMST 1982 on UT1) -> ITRS (polar motion); IERS values from the same tables
    R_c2t, dut1, xp, yp, src = rotation_matrices(t)
    ut1 = jd + dut1 / 86400.0
    gmst = erfa.gmst82(np.floor(ut1), ut1 - np.floor(ut1))
    c, s = np.cos(gmst), np.sin(gmst)
    Rz = np.zeros((len(t), 3, 3)); Rz[:, 0, 0] = c; Rz[:, 0, 1] = s; Rz[:, 1, 0] = -s; Rz[:, 1, 1] = c; Rz[:, 2, 2] = 1
    W = erfa.pom00(xp, yp, np.zeros_like(xp))                  # (m,3,3), PEF->ITRS
    M = np.einsum("mij,mjk->mik", W, Rz)
    r_itrf = np.einsum("mij,nmj->nmi", M, r_teme)
    r_gcrs = np.einsum("mji,nmj->nmi", R_c2t, r_itrf)          # transpose of GCRS->ITRS

    lon, lat, h = erfa.gc2gd(1, np.nan_to_num(r_itrf) * 1000.0)
    h = np.where(np.isfinite(r_itrf).all(axis=2), h / 1000.0, np.nan)
    ok = np.isfinite(h).all(axis=1) & (np.nanmin(h, axis=1) >= a.min_height_km)
    # a file that parses but leaves few usable satellites after propagation is refused before anything
    # is written, so refresh.sh can fall back to the last good download
    if ok.sum() < max(1000, 0.9 * len(recs)):
        sys.exit(f"only {int(ok.sum())} of {len(recs)} satellites survive propagation; refusing to build a period from {a.omm}")
    norad = np.array([int(r["NORAD_CAT_ID"]) for r in recs])
    epochs = np.array([dt.datetime.fromisoformat(r["EPOCH"]).replace(tzinfo=dt.timezone.utc).timestamp() for r in recs])
    rms = np.array([float(r.get("RMS") or "nan") for r in recs])

    np.savez(out / f"states_{tag}.npz", norad=norad[ok], t=t, r_eme2000_km=r_gcrs[ok], alt0_km=h[ok, 0],
             sig24_m=np.full(ok.sum(), np.nan), as_of=np.float64(t0.timestamp()),
             source=np.array("CelesTrak SupGP (SpaceX-E), SGP4"))
    np.savez(out / f"itrf_{tag}.npz", norad=norad[ok], t=t, r_itrf_km=r_itrf[ok], lon_deg=np.degrees(lon[ok]),
             lat_deg=np.degrees(lat[ok]), h_km=h[ok].astype(np.float32), dut1_s=dut1, xp_rad=xp, yp_rad=yp,
             as_of=np.float64(t0.timestamp()), alt0_km=h[ok, 0])
    age_h = (t0.timestamp() - epochs[ok]) / 3600
    info = {"tag": tag, "t0_utc": t0.isoformat(), "hours": a.hours, **counts, "n_omm": len(recs), "n_used": int(ok.sum()),
            "dropped": int((~ok).sum()), "eop": src,
            "epoch_age_h_at_t0": {"min": float(age_h.min()), "median": float(np.median(age_h)), "max": float(age_h.max())},
            "fit_rms_km": {"median": float(np.nanmedian(rms[ok])), "p95": float(np.nanquantile(rms[ok], 0.95))},
            "built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "downloaded_utc": (dt.datetime.fromtimestamp(a.downloaded, dt.timezone.utc).isoformat(timespec="minutes")
                               if a.downloaded else None),
            "reused_download_utc": (dt.datetime.fromtimestamp(a.reused_download, dt.timezone.utc).isoformat(timespec="minutes")
                                    if a.reused_download else None),
            "epoch_unix_by_norad": {str(int(n)): float(e) for n, e in zip(norad[ok], epochs[ok])}}
    (out / f"propagate_{tag}.json").write_text(json.dumps(info, indent=1))
    (out / "latest.txt").write_text(tag)
    print(json.dumps({k: v for k, v in info.items() if k != "epoch_unix_by_norad"}, indent=1))


if __name__ == "__main__":
    main()
