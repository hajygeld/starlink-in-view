#!/usr/bin/env bash
# CPU reference / analysis environment (separate from cuGeo's own build venv).
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
VENV=$HOME/venvs/sat
[ -d "$VENV" ] || uv venv -q --python 3.12 "$VENV"
uv pip install -q --python "$VENV/bin/python" \
  numpy pyerfa astropy pyarrow pandas shapely pyproj geopandas "cupy-cuda13x[ctk]" matplotlib
"$VENV/bin/python" - <<'EOF'
import numpy, erfa, astropy, shapely, pyproj, geopandas, cupy
print("numpy", numpy.__version__, "erfa", erfa.__version__, "astropy", astropy.__version__)
print("shapely", shapely.__version__, "geos", shapely.geos_version_string, "pyproj", pyproj.__version__, "geopandas", geopandas.__version__)
d = cupy.cuda.runtime.getDeviceProperties(0)
print("cupy", cupy.__version__, d["name"].decode(), f"sm_{d['major']}{d['minor']}", cupy.cuda.runtime.runtimeGetVersion())
print("cupy check:", float((cupy.arange(10, dtype=cupy.float64) ** 2).sum()))
EOF
