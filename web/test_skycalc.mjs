// End-to-end check of the page's sky code (skycalc.js) on the data actually served.
//   1. decode the packed positions with decodePositions and compare with Python's
//      reconstruction (first 50 satellites, every node; must match exactly at float32)
//   2. count satellites above 25° and 40° in the browser code for every minute at 1,000 random
//      populated cells, and compare with the reference counts written by web_export.py
//   node web/test_skycalc.mjs <served data dir> <build dir with sample + reference> <out.json>
import { readFileSync, writeFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { Sky, observer, decodePositions } from "./skycalc.js";

const pub = process.argv[2], raw = process.argv[3], outPath = process.argv[4] ?? join(raw, "browser_vs_kernel.json");
const unpack = (name) => {
  const f = readFileSync(join(pub, name));
  const b = gunzipSync(name.endsWith(".txt") ? Buffer.from(f.toString("utf8"), "base64") : f);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const meta = JSON.parse(readFileSync(join(pub, "sats.json")));
const files = JSON.parse(readFileSync(join(pub, "files.json")));
const sample = JSON.parse(readFileSync(join(raw, "sample.json")));

const t0 = Date.now();
const sats = decodePositions(meta.positions, unpack(meta.positions.file));
const decodeS = (Date.now() - t0) / 1000;
const refB = readFileSync(join(raw, "pos_reference_check.f64"));
const ref = new Float64Array(refB.buffer, refB.byteOffset, refB.byteLength / 8);
const n = meta.positions.n_sats, K = meta.positions.n_nodes;
let decodeMismatch = 0;
for (let k = 0; k < K; k++) for (let s = 0; s < 50; s++) for (let c = 0; c < 3; c++)
  if (Math.fround(ref[(k * 50 + s) * 3 + c]) !== sats[(k * n + s) * 3 + c]) decodeMismatch++;

const sky = new Sky(meta, sats, new Float32Array(unpack(files.rot)));
const obs = sample.lon.map((lo, i) => observer(lo, sample.lat[i]));
const kernel = Object.fromEntries(sample.eps.map((e) => [e, new Uint8Array(readFileSync(join(raw, `sample_counts_e${e}.bin`)))]));
const res = {};
for (const e of sample.eps) res[e] = { compared: 0, mismatched: 0, maxAbs: 0, zeroKernel: 0, zeroBoth: 0, zeroBrowserOnly: 0 };
for (let m = 0; m < meta.n_minutes; m++) {
  const pos = sky.positions(m * 60);
  for (let i = 0; i < obs.length; i++) for (const e of sample.eps) {
    const b = sky.count(pos, obs[i], e), k = kernel[e][m * obs.length + i], r = res[e];
    r.compared++;
    if (b !== k) { r.mismatched++; r.maxAbs = Math.max(r.maxAbs, Math.abs(b - k)); }
    if (k === 0) { r.zeroKernel++; if (b === 0) r.zeroBoth++; } else if (b === 0) r.zeroBrowserOnly++;
  }
}
for (const e of sample.eps) res[e].mismatch_rate = res[e].mismatched / res[e].compared;
const out = { reference: sample.reference ?? "CUDA kernel (float32)",
  decode: { seconds: decodeS, checked_values: K * 50 * 3, mismatches: decodeMismatch },
  cells: obs.length, minutes: meta.n_minutes, seconds: (Date.now() - t0) / 1000, by_eps: res };
writeFileSync(outPath, JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
