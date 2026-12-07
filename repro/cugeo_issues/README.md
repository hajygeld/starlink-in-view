# Reproductions for three NVIDIA cuGeo reports

All three use cuGeo at commit `d0a34a0` on Ubuntu 24.04 (x86_64) and print PASS or FAIL for each
expected result. They were run on the original machine and again, independently, from a fresh
checkout and build.

| Script | Report | Needs |
|---|---|---|
| `1_bare_cmake.sh` | The build fails without a system `cmake` on PATH | A host with no `cmake`; stages `static`, `fail`, `shim`, `uv` |
| `2_openssl_import_order.sh` | The native library fails to load after Python has loaded the system OpenSSL | The build from script 1; the distribution's Python |
| `3_dwithin_join.py` | Geography `ST_DWithin` joins compare every pair | The build from script 1 and an NVIDIA GPU; uses seeded synthetic data |

Set `WORK` to choose the working directory (default `~/cugeo-review`).

```bash
bash 1_bare_cmake.sh static && bash 1_bare_cmake.sh fail && bash 1_bare_cmake.sh shim && bash 1_bare_cmake.sh uv
bash 2_openssl_import_order.sh
export CUGEO_GEOMETRY_CUDF_LIBRARY=~/cugeo-review/cugeo/cugeo-geometry/build/review/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so
~/cugeo-review/cugeo/cugeo-geometry/.venv/bin/python 3_dwithin_join.py --sizes 1000,4000,16000 --compare-at 16000 --variants
```
