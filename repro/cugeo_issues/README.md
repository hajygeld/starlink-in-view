# Reproductions for three NVIDIA cuGeo reports

Scripts for three problems found while building on cuGeo at commit `d0a34a0` (Ubuntu 24.04, x86_64).
Each one prints PASS or FAIL for every expected result. They have been run on two separate fresh
checkouts and builds.

| Script | Report | Needs |
|---|---|---|
| `1_bare_cmake.sh` | [NVIDIA/cugeo#3](https://github.com/NVIDIA/cugeo/issues/3): the build fails without a system `cmake` on PATH | A host with no `cmake`; stages `static`, `fail`, `shim`, `uv` |
| `2_openssl_import_order.sh` | [NVIDIA/cugeo#4](https://github.com/NVIDIA/cugeo/issues/4): the native library fails to load after Python has loaded the system OpenSSL | The build from script 1; the distribution's Python |
| `3_dwithin_join.py` | [NVIDIA/cugeo#5](https://github.com/NVIDIA/cugeo/issues/5): geography `ST_DWithin` joins compare every pair | The build and venv from script 1 plus `pyarrow`; an NVIDIA GPU; uses seeded synthetic data |

Set `WORK` to choose the working directory (default `~/cugeo-review`).

```bash
bash 1_bare_cmake.sh static && bash 1_bare_cmake.sh fail && bash 1_bare_cmake.sh shim && bash 1_bare_cmake.sh uv
bash 2_openssl_import_order.sh
uv pip install --python ~/cugeo-review/cugeo/cugeo-geometry/.venv/bin/python pyarrow==25.0.1   # not in the base venv
export CUGEO_GEOMETRY_CUDF_LIBRARY=~/cugeo-review/cugeo/cugeo-geometry/build/review/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so
~/cugeo-review/cugeo/cugeo-geometry/.venv/bin/python 3_dwithin_join.py --sizes 1000,4000,16000 --compare-at 16000 --variants
```
