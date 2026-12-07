// Sky geometry shared by the "Your sky" page and its Node test.
// Same method as pipeline/inview.py and pipeline/web_export.py:
//   positions: EME2000 nodes every 5 min (node_step_s in sats.json), 8-point Lagrange window (same window rule)
//   frame:     per-minute GCRS->ITRS matrices; sub-minute times add Earth rotation
//   test:      elevation above the WGS 84 geodetic horizon of the observer

const A = 6378.137, F = 1 / 298.257223563, E2 = F * (2 - F);
const OMEGA = 7.292115146706979e-5; // rad/s, Earth rotation rate

// Decode pos.txt (after base64 + gunzip) into Float32Array [node][sat][xyz], km EME2000.
// Mirrors pipeline/web_pack.py: closed-loop order-P linear prediction, int16 residuals x Q.
export function decodePositions(pm, buf) {
  const n = pm.n_sats, K = pm.n_nodes, P = pm.order, Q = pm.quantum_km;
  const coef = new Float64Array(buf, 0, n * P);
  const initOff = n * P * 8;
  const init = new Float32Array(buf, initOff, n * P * 3);
  const rOff = initOff + n * P * 3 * 4, M = K - P, L = n * 3 * M;
  const bytes = new Uint8Array(buf, rOff, 2 * L);
  const out = new Float32Array(K * n * 3), xh = new Float64Array(K * 3);
  for (let s = 0; s < n; s++) {
    for (let k = 0; k < P; k++) for (let c = 0; c < 3; c++) xh[k * 3 + c] = init[(s * P + k) * 3 + c];
    for (let k = P; k < K; k++) for (let c = 0; c < 3; c++) {
      let pred = 0;
      for (let j = 0; j < P; j++) pred = pred + coef[s * P + j] * xh[(k - j - 1) * 3 + c];
      const i = (s * 3 + c) * M + (k - P);
      const v = (((bytes[L + i] << 8) | bytes[i]) << 16) >> 16;
      xh[k * 3 + c] = pred + v * Q;
    }
    for (let k = 0; k < K; k++) for (let c = 0; c < 3; c++) out[(k * n + s) * 3 + c] = xh[k * 3 + c];
  }
  return out;
}

export function observer(lonDeg, latDeg) {
  const lo = lonDeg * Math.PI / 180, la = latDeg * Math.PI / 180;
  const N = A / Math.sqrt(1 - E2 * Math.sin(la) ** 2);
  return {
    p: [N * Math.cos(la) * Math.cos(lo), N * Math.cos(la) * Math.sin(lo), N * (1 - E2) * Math.sin(la)],
    u: [Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)],
    e: [-Math.sin(lo), Math.cos(lo), 0],
    n: [-Math.sin(la) * Math.cos(lo), -Math.sin(la) * Math.sin(lo), Math.cos(la)],
  };
}

export class Sky {
  // meta: sats.json; sats: Float32Array [node][sat][3]; rot: Float32Array [minute][9]
  constructor(meta, sats, rot) {
    this.meta = meta; this.sats = sats; this.rot = rot;
    this.n = meta.norad.length; this.nodes = meta.n_nodes;
    this.step = meta.node_step_s; this.L = meta.lagrange_points;
    this.buf = new Float64Array(this.n * 3);
    this.out = new Float64Array(this.n * 3);
    this.w = new Float64Array(this.L);
  }

  // ITRS positions (km) of every satellite at t seconds after t0 (0 <= t <= 86400).
  // Returns an internal buffer that the next call overwrites (copy it to keep it).
  positions(t) {
    const { n, nodes, step, L, sats, buf, w } = this;
    // searchsorted-left of t in node times, then centre an L-point window (clipped)
    let k = Math.ceil(t / step - 1e-9);
    let i0 = Math.min(Math.max(k - (L >> 1), 0), nodes - L);
    for (let a = 0; a < L; a++) {
      let v = 1, ta = (i0 + a) * step;
      for (let b = 0; b < L; b++) if (b !== a) { const tb = (i0 + b) * step; v *= (t - tb) / (ta - tb); }
      w[a] = v;
    }
    buf.fill(0);
    for (let a = 0; a < L; a++) {
      const base = (i0 + a) * n * 3, wa = w[a];
      for (let j = 0; j < n * 3; j++) buf[j] += wa * sats[base + j];
    }
    // GCRS -> ITRS: matrix of the containing minute, plus Earth rotation for the remainder
    const minute = Math.min(Math.floor(t / 60), this.meta.n_minutes - 1);
    const R = this.rot.subarray(minute * 9, minute * 9 + 9);
    const th = OMEGA * (t - minute * 60), c = Math.cos(th), s = Math.sin(th);
    const out = this.out;
    for (let j = 0; j < n; j++) {
      const x = buf[3 * j], y = buf[3 * j + 1], z = buf[3 * j + 2];
      const X = R[0] * x + R[1] * y + R[2] * z, Y = R[3] * x + R[4] * y + R[5] * z, Z = R[6] * x + R[7] * y + R[8] * z;
      out[3 * j] = c * X + s * Y; out[3 * j + 1] = -s * X + c * Y; out[3 * j + 2] = Z;
    }
    return out;
  }

  // elevation (deg) and azimuth (deg, from north through east) of every satellite for an observer
  look(pos, obs) {
    const { n } = this, el = new Float32Array(n), az = new Float32Array(n);
    const [px, py, pz] = obs.p, [ux, uy, uz] = obs.u, [ex, ey, ez] = obs.e, [nx, ny, nz] = obs.n;
    for (let j = 0; j < n; j++) {
      const dx = pos[3 * j] - px, dy = pos[3 * j + 1] - py, dz = pos[3 * j + 2] - pz;
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      el[j] = Math.asin((dx * ux + dy * uy + dz * uz) / d) * 180 / Math.PI;
      az[j] = (Math.atan2(dx * ex + dy * ey + dz * ez, dx * nx + dy * ny + dz * nz) * 180 / Math.PI + 360) % 360;
    }
    return { el, az };
  }

  count(pos, obs, epsDeg) {
    const s = Math.sin(epsDeg * Math.PI / 180);
    const [px, py, pz] = obs.p, [ux, uy, uz] = obs.u;
    let c = 0;
    for (let j = 0; j < this.n; j++) {
      const dx = pos[3 * j] - px, dy = pos[3 * j + 1] - py, dz = pos[3 * j + 2] - pz;
      if (dx * ux + dy * uy + dz * uz >= Math.sqrt(dx * dx + dy * dy + dz * dz) * s) c++;
    }
    return c;
  }
}
