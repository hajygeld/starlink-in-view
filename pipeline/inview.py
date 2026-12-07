"""Satellites in view: exact elevation test on a ground grid.

A ground point P on the WGS 84 ellipsoid (height 0) with geodetic up vector u
sees satellite S when the elevation of S above P's horizon is >= eps_min:

    (S - P) . u  >=  |S - P| * sin(eps_min)

Two implementations of the same test:
  * gpu_counts  - CUDA kernel (CuPy RawKernel), float32, brute force over every
                  satellite with shared-memory tiling. Author's own kernel.
  * cpu_counts  - float64 NumPy + scipy cKDTree candidate search on the unit
                  sphere (conservative chord radius), then the exact test.
                  Reference for validation and the CPU timing baseline.
"""
from __future__ import annotations

import numpy as np

A_WGS84 = 6378.137
F_WGS84 = 1 / 298.257223563
E2 = F_WGS84 * (2 - F_WGS84)


def ground_grid(step_deg: float = 0.25):
    """Cell-centre grid. Returns lon, lat (deg, flattened) and ECEF p, up u (km)."""
    lon = np.arange(-180 + step_deg / 2, 180, step_deg)
    lat = np.arange(-90 + step_deg / 2, 90, step_deg)
    LON, LAT = np.meshgrid(lon, lat)
    LON, LAT = LON.ravel(), LAT.ravel()
    p, u = geodetic_to_ecef(LON, LAT)
    return LON, LAT, p, u


def geodetic_to_ecef(lon_deg, lat_deg, h_km=0.0):
    lo, la = np.radians(lon_deg), np.radians(lat_deg)
    N = A_WGS84 / np.sqrt(1 - E2 * np.sin(la) ** 2)
    p = np.stack([(N + h_km) * np.cos(la) * np.cos(lo),
                  (N + h_km) * np.cos(la) * np.sin(lo),
                  (N * (1 - E2) + h_km) * np.sin(la)], axis=-1)
    u = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
    return p, u


def footprint_central_angle(h_km, eps_deg, R=6371.0088):
    """Earth central angle (rad) of the in-view cap on a sphere of radius R."""
    e = np.radians(eps_deg)
    return np.arccos(R * np.cos(e) / (R + h_km)) - e


# ----------------------------------------------------------------------- CPU

def cpu_counts(p, u, sats, eps_deg, tree=None):
    """float64 reference. p,u (n,3) ground; sats (k,3) ECEF km at one epoch."""
    from scipy.spatial import cKDTree
    sats = sats[np.isfinite(sats).all(axis=1)]
    pn = p / np.linalg.norm(p, axis=1, keepdims=True)
    tree = tree or cKDTree(pn)
    h = np.linalg.norm(sats, axis=1) - 6356.0  # conservative (polar radius) height
    # Conservative cap: smallest Earth radius + generous margin for ellipsoid/geodetic-up effects.
    lam = footprint_central_angle(h, eps_deg, R=6356.0) + np.radians(0.6)
    chord = 2 * np.sin(np.minimum(lam, np.pi / 2) / 2)
    sn = sats / np.linalg.norm(sats, axis=1, keepdims=True)
    sin_e = np.sin(np.radians(eps_deg))
    counts = np.zeros(len(p), dtype=np.int32)
    cand = tree.query_ball_point(sn, chord, workers=-1)
    for s, idx in zip(sats, cand):
        if not idx:
            continue
        idx = np.asarray(idx)
        d = s - p[idx]
        ok = np.einsum("ij,ij->i", d, u[idx]) >= np.linalg.norm(d, axis=1) * sin_e
        counts[idx[ok]] += 1
    return counts, tree


_numba_kernel = None


def cpu_counts_numba(p, u, sats, eps_deg, dtype=np.float32):
    """Same brute-force algorithm as the GPU kernel, multithreaded on all CPU
    cores with Numba (fastmath, SIMD). This is the like-for-like CPU baseline."""
    global _numba_kernel
    if _numba_kernel is None:
        import numba as nb

        @nb.njit(parallel=True, fastmath=True, cache=True)
        def k(p, u, s, sin2, out):
            n, m = p.shape[0], s.shape[0]
            for i in nb.prange(n):
                x, y, z = p[i, 0], p[i, 1], p[i, 2]
                a, b, c = u[i, 0], u[i, 1], u[i, 2]
                cnt = 0
                for j in range(m):
                    dx, dy, dz = s[j, 0] - x, s[j, 1] - y, s[j, 2] - z
                    dot = dx * a + dy * b + dz * c
                    d2 = dx * dx + dy * dy + dz * dz
                    if dot > 0 and dot * dot >= d2 * sin2:
                        cnt += 1
                out[i] = cnt
        _numba_kernel = k
    s = np.ascontiguousarray(sats[np.isfinite(sats).all(axis=1)], dtype=dtype)
    out = np.zeros(len(p), dtype=np.int32)
    _numba_kernel(np.ascontiguousarray(p, dtype=dtype), np.ascontiguousarray(u, dtype=dtype), s,
                  dtype(np.sin(np.radians(eps_deg)) ** 2), out)
    return out


_numba_grid = None


def _build_grid_kernel():
    import numba as nb

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def k(px, py, pz, ux, uy, uz, nlat, nlon, step, sats, lam, sin2, chunks, out):
        # out: (nchunks, nlat*nlon) int16 partial counts; each chunk owns one row of out
        nch = chunks.shape[0] - 1
        for ch in nb.prange(nch):
            for j in range(chunks[ch], chunks[ch + 1]):
                sx, sy, sz = sats[j, 0], sats[j, 1], sats[j, 2]
                rs = np.sqrt(sx * sx + sy * sy + sz * sz)
                phs = np.arcsin(sz / rs)
                lms = np.arctan2(sy, sx)
                lj = lam[j]
                lo = max(0, int(np.floor((np.degrees(phs - lj) + 90.0) / step)))
                hi = min(nlat - 1, int(np.floor((np.degrees(phs + lj) + 90.0) / step)))
                cl, sl = np.cos(lj), np.sin(phs)
                cs = np.cos(phs)
                for r in range(lo, hi + 1):
                    phr = np.radians(-90.0 + (r + 0.5) * step)
                    den = cs * np.cos(phr)
                    full = False
                    dl = 0.0
                    if den <= 1e-12:
                        full = True
                    else:
                        cdl = (cl - sl * np.sin(phr)) / den
                        if cdl <= -1.0:
                            full = True
                        elif cdl > 1.0:
                            continue
                        else:
                            dl = np.degrees(np.arccos(cdl))
                    if full or dl >= 180.0:
                        c0, c1 = 0, nlon - 1
                    else:
                        c0 = int(np.floor((np.degrees(lms) - dl + 180.0) / step))
                        c1 = int(np.floor((np.degrees(lms) + dl + 180.0) / step))
                        if c1 - c0 + 1 >= nlon:   # span reaches all the way round: visit each column once
                            c0, c1 = 0, nlon - 1
                    for cc in range(c0, c1 + 1):
                        c = cc % nlon
                        i = r * nlon + c
                        dx, dy, dz = sx - px[i], sy - py[i], sz - pz[i]
                        dot = dx * ux[i] + dy * uy[i] + dz * uz[i]
                        if dot > 0.0 and dot * dot >= (dx * dx + dy * dy + dz * dz) * sin2:
                            out[ch, i] += 1
    return k


class CpuGridCounter:
    """Exact float64 in-view counts on the regular lat/lon grid of ground_grid(step), on the CPU.

    For each satellite only the grid rows and longitude spans that can lie inside its in-view
    cap are tested (spherical-cap bound with a margin for the ellipsoid and geodetic up), then
    the same exact elevation test as the other implementations. Same interface as GpuCounter."""

    def __init__(self, p, u, step=0.25, margin_deg=0.6):
        import numba
        global _numba_grid
        if _numba_grid is None:
            _numba_grid = _build_grid_kernel()
        self.k = _numba_grid
        self.step = step
        self.nlat, self.nlon = int(round(180 / step)), int(round(360 / step))
        assert len(p) == self.nlat * self.nlon, "CpuGridCounter needs the full ground_grid"
        f = lambda a: np.ascontiguousarray(a, dtype=np.float64)
        self.px, self.py, self.pz = f(p[:, 0]), f(p[:, 1]), f(p[:, 2])
        self.ux, self.uy, self.uz = f(u[:, 0]), f(u[:, 1]), f(u[:, 2])
        self.n = len(p)
        self.margin = np.radians(margin_deg)
        self.nch = max(1, numba.get_num_threads()) * 4
        self.buf = np.zeros((self.nch, self.n), dtype=np.int16)

    def upload_sats(self, sats_km):
        return np.ascontiguousarray(sats_km[np.isfinite(sats_km).all(axis=1)], dtype=np.float64)

    def counts(self, sats, eps_deg, out=None):
        h = np.linalg.norm(sats, axis=1) - 6356.0
        lam = footprint_central_angle(h, eps_deg, R=6356.0) + self.margin
        chunks = np.linspace(0, len(sats), self.nch + 1).astype(np.int64)
        self.buf[:] = 0
        self.k(self.px, self.py, self.pz, self.ux, self.uy, self.uz, self.nlat, self.nlon, self.step,
               sats, lam, np.sin(np.radians(eps_deg)) ** 2, chunks, self.buf)
        c = self.buf.sum(axis=0)
        res = np.minimum(c, 255).astype(np.uint8)
        if out is not None:
            out[:] = res
            return out
        return res


def array_module(engine):
    """(xp, to_numpy) for the chosen engine: CuPy on the GPU, NumPy on the CPU."""
    if engine == "gpu":
        import cupy as cp
        return cp, cp.asnumpy
    return np, np.asarray


_point_numba = None


def point_counts_f64(P, U, sats, eps_list):
    """float64 exact counts at arbitrary ground points (cities, check samples) on the CPU."""
    global _point_numba
    if _point_numba is None:
        import numba as nb

        @nb.njit(parallel=True, cache=True)
        def k(P, U, S, sins, out):
            for i in nb.prange(P.shape[0]):
                for j in range(S.shape[0]):
                    dx, dy, dz = S[j, 0] - P[i, 0], S[j, 1] - P[i, 1], S[j, 2] - P[i, 2]
                    se = (dx * U[i, 0] + dy * U[i, 1] + dz * U[i, 2]) / np.sqrt(dx * dx + dy * dy + dz * dz)
                    for q in range(sins.shape[0]):
                        if se >= sins[q]:
                            out[q, i] += 1
        _point_numba = k
    S = np.ascontiguousarray(sats[np.isfinite(sats).all(axis=1)], dtype=np.float64)
    out = np.zeros((len(eps_list), len(P)), dtype=np.int32)
    _point_numba(np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(U, dtype=np.float64), S,
                 np.sin(np.radians(np.array(eps_list, float))), out)
    return {e: out[q] for q, e in enumerate(eps_list)}


def open_counts(run_dir):
    """Per-minute counts saved by run_day.py (uint8 memmap [minute][cell]), or None."""
    from pathlib import Path
    import json
    run_dir = Path(run_dir)
    f, s = run_dir / "counts.u8", run_dir / "summary.json"
    if not (f.exists() and s.exists()):
        return None
    sm = json.loads(s.read_text())
    return np.memmap(f, dtype=np.uint8, mode="r", shape=(sm["n_epochs"], sm["n_points"]))


def make_counter(p, u, engine="gpu"):
    return GpuCounter(p, u) if engine == "gpu" else CpuGridCounter(p, u)


# ----------------------------------------------------------------------- GPU

_KERNEL = r"""
extern "C" __global__
void count_inview(const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
                  const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
                  int npts, const float4* __restrict__ sats, int nsat, float sin2_e,
                  unsigned char* __restrict__ out)
{
    extern __shared__ float4 tile[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = 0.f, y = 0.f, z = 0.f, a = 0.f, b = 0.f, c = 0.f;
    if (i < npts) { x = px[i]; y = py[i]; z = pz[i]; a = ux[i]; b = uy[i]; c = uz[i]; }
    int cnt = 0;
    for (int base = 0; base < nsat; base += blockDim.x) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = (j < nsat) ? sats[j] : make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        int lim = min((int)blockDim.x, nsat - base);
        #pragma unroll 8
        for (int k = 0; k < lim; ++k) {
            float4 s = tile[k];
            float dx = s.x - x, dy = s.y - y, dz = s.z - z;
            float dot = dx * a + dy * b + dz * c;
            float d2 = dx * dx + dy * dy + dz * dz;
            cnt += (s.w > 0.f) & (dot > 0.f) & (dot * dot >= d2 * sin2_e);
        }
        __syncthreads();
    }
    if (i < npts) out[i] = (unsigned char)min(cnt, 255);
}
"""


class GpuCounter:
    """Holds the ground grid on the GPU; call per epoch with satellite ECEF (k,3)."""

    def __init__(self, p, u, block=256):
        import cupy as cp
        self.cp = cp
        self.k = cp.RawKernel(_KERNEL, "count_inview")
        f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
        self.px, self.py, self.pz = f(p[:, 0]), f(p[:, 1]), f(p[:, 2])
        self.ux, self.uy, self.uz = f(u[:, 0]), f(u[:, 1]), f(u[:, 2])
        self.n = len(p)
        self.block = block
        self.grid = (self.n + block - 1) // block

    def upload_sats(self, sats_km):
        """(k,3) float64 -> device float4 with w=1 for valid rows."""
        s = np.zeros((len(sats_km), 4), dtype=np.float32)
        ok = np.isfinite(sats_km).all(axis=1)
        s[ok, :3] = sats_km[ok]
        s[ok, 3] = 1.0
        return self.cp.asarray(s)

    def counts(self, sats_dev, eps_deg, out=None):
        cp = self.cp
        out = out if out is not None else cp.empty(self.n, dtype=cp.uint8)
        sin2 = np.float32(np.sin(np.radians(eps_deg)) ** 2)
        nsat = np.int32(sats_dev.shape[0])
        self.k((self.grid,), (self.block,),
               (self.px, self.py, self.pz, self.ux, self.uy, self.uz, np.int32(self.n),
                sats_dev, nsat, sin2, out),
               shared_mem=self.block * 16)
        return out
