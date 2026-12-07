"""Pack page data into served files: gzip binaries, or gzip and base64 text for hosts that serve only text.

Every binary becomes gzip -> base64 text, decoded in the browser with DecompressionStream.
Satellite positions use an exact-error-bounded predictive code:

  For each satellite, an order-P linear predictor x_k = sum_j a_j x_{k-j} (same a for x, y, z;
  least squares over the day's 5-minute EME2000 nodes) predicts each node from the
  *reconstructed* previous nodes. The prediction error is quantized to Q and stored as int16.
  Because prediction uses the reconstruction (closed loop), the error never accumulates:
  |reconstructed - source| <= Q/2 per coordinate. The decoder in web/skycalc.js
  (decodePositions) runs the same float64 operations in the same order.

  pos.txt layout (after base64 + gunzip):
    float64 coef   [sat][P]
    float32 init   [sat][P][3]        (first P nodes, exact)
    int16 resid    [sat][xyz][K-P]    byte-plane shuffled: all low bytes, then all high bytes

    python pipeline/web_pack.py web/data web/pub [--binary]

  --binary writes plain gzip files (.gz) instead of gzip+base64 text (.txt). Use it where
  the host serves binary files (GitHub Pages); some static hosts serve only text types.
"""
from __future__ import annotations

import base64
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np

P = 8
Q_KM = 0.002


def b64gz(raw: bytes) -> str:
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode("ascii")


def write_packed(path_noext: Path, raw: bytes, binary: bool) -> str:
    if binary:
        path_noext.with_suffix(".gz").write_bytes(gzip.compress(raw, 9, mtime=0))
        return path_noext.name + ".gz"
    path_noext.with_suffix(".txt").write_text(b64gz(raw))
    return path_noext.name + ".txt"


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    binary = "--binary" in sys.argv[3:]
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "sats.json").read_text())
    n = len(meta["norad"])
    X = np.concatenate([np.fromfile(src / f, dtype=np.float32) for f in meta["sats_files"]]).reshape(-1, n, 3)
    K = X.shape[0]
    Xd = X.astype(np.float64)

    A = np.stack([Xd[P - j - 1:K - j - 1] for j in range(P)], axis=-1)
    A2 = A.transpose(1, 0, 2, 3).reshape(n, -1, P)
    y2 = Xd[P:].transpose(1, 0, 2).reshape(n, -1)
    coef = np.stack([np.linalg.lstsq(A2[i], y2[i], rcond=None)[0] for i in range(n)])  # (n, P)

    R = np.zeros((K, n, 3)); Xh = np.zeros_like(Xd); Xh[:P] = Xd[:P]
    for k in range(P, K):
        pred = np.zeros((n, 3))
        for j in range(P):
            pred = pred + coef[:, j, None] * Xh[k - j - 1]
        q = np.rint((Xd[k] - pred) / Q_KM)
        R[k] = q
        Xh[k] = pred + q * Q_KM
    res = R[P:]
    assert np.abs(res).max() < 32767, "residual exceeds int16"
    err_m = float(np.abs(Xh - Xd).max() * 1000)
    r16 = np.ascontiguousarray(res.transpose(1, 2, 0)).astype("<i2")
    shuffled = r16.view(np.uint8).reshape(-1, 2).T.copy().tobytes()
    init = np.ascontiguousarray(X[:P].transpose(1, 0, 2)).astype("<f4")
    blob = coef.astype("<f8").tobytes() + init.tobytes() + shuffled
    pos_name = write_packed(dst / "pos", blob, binary)
    np.ascontiguousarray(Xh[:, :50, :]).astype("<f8").tofile(src / "pos_reference_check.f64")  # first 50 sats, [node][sat][xyz], for the JS decode check

    meta2 = {k: v for k, v in meta.items() if k not in ("sats_files", "nodes_per_file")}
    meta2["positions"] = {"file": pos_name, "encoding": "gzip" if binary else "gzip+base64", "order": P, "quantum_km": Q_KM,
                          "n_sats": n, "n_nodes": int(K), "max_reconstruction_error_m": err_m}
    (dst / "sats.json").write_text(json.dumps(meta2))

    sizes = {pos_name: (dst / pos_name).stat().st_size}
    files = {"positions": pos_name}
    for f in ["rot.bin", "pop_025.bin", "static_e25.bin", "static_e40.bin", "grid_e25.bin", "grid_e40.bin"]:
        if (src / f).exists():
            name = write_packed(dst / f.replace(".bin", ""), (src / f).read_bytes(), binary)
            files[f.replace(".bin", "")] = name
            sizes[name] = (dst / name).stat().st_size
    for f in ["cities.json", "countries.json", "borders.json", "cividis.json", "checks.json", "browser_vs_kernel.json", "methods.json"]:
        if (src / f).exists():
            shutil.copy(src / f, dst / f)
    (dst / "files.json").write_text(json.dumps(files))
    print(f"positions: order {P}, quantum {Q_KM * 1000:.0f} m, max reconstruction error {err_m:.3f} m")
    for k, v in sizes.items():
        print(f"  {k:16s} {v / 1e6:6.2f} MB")
    print(f"total served: {sum(p.stat().st_size for p in dst.iterdir()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
