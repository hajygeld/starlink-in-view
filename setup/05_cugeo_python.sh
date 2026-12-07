#!/usr/bin/env bash
# cuGeo geometry Python SQL interface (documented "Query with Python SQL" path).
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
G=$HOME/src/cugeo/cugeo-geometry
export CUGEO_GEOMETRY_CUDF_LIBRARY=$G/build/geometry-local/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so
# Same bare-"cmake" bug as the native cudf step (tools/abi_build.rs -> abi_mirrors.py):
# expose only the build env's cmake.
if ! command -v cmake >/dev/null 2>&1; then
  mkdir -p "$HOME/.local/cugeo-cmake-shim"
  ln -sf "$G/build/geometry-local/env/bin/cmake" "$HOME/.local/cugeo-cmake-shim/cmake"
  export PATH="$HOME/.local/cugeo-cmake-shim:$PATH"
fi
cd "$G"
uv sync --locked --no-default-groups
.venv/bin/python -c 'from cugeo.geometry import build_identity; b = build_identity(); print(b.library, b.cuda_sdk.version, b.cuda_sdk.provider, b.cuda_sdk.profile)'
