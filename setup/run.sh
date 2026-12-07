#!/usr/bin/env bash
# Run a command inside WSL with the project environment.
#   wsl.exe -d Ubuntu-24.04 -- bash <path to this repo>/setup/run.sh <cmd...>
# "py" as the first word runs the analysis venv's python on pipeline/<script>.
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$HOME/venvs/sat/bin:$PATH"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
export PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
export WORK=$HOME/cugeo-work
mkdir -p "$WORK"
cd "$WORK"
CG=$HOME/src/cugeo/cugeo-geometry
export CUGEO_GEOMETRY_CUDF_LIBRARY=$CG/build/geometry-local/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so
# "cg" runs pipeline/<script> with cuGeo's own venv (cugeo-geometry/.venv).
if [ "${1:-}" = "cg" ]; then
  shift
  exec "$CG/.venv/bin/python" "$PROJECT/pipeline/$1" "${@:2}"
fi
if [ "${1:-}" = "py" ]; then
  shift
  exec "$HOME/venvs/sat/bin/python" "$PROJECT/pipeline/$1" "${@:2}"
fi
exec bash -c "$*"
