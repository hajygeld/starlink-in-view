#!/usr/bin/env bash
# cuGeo issue: the native library fails to load after Python has loaded the system OpenSSL
# (Ubuntu 24.04 with the distribution's Python). Needs the native build and the Python environment
# from 1_bare_cmake.sh (stages fail, shim and uv). Loading the library needs no GPU.
#
#   bash 2_openssl_import_order.sh
#
# Every case runs in a fresh interpreter; each prints PASS or FAIL against its expected result.
set -uo pipefail
WORK=${WORK:-$HOME/cugeo-review}
G="$WORK/cugeo/cugeo-geometry"
PREFIX="$G/build/review"
PY="$G/.venv/bin/python"
export PATH="$HOME/.local/bin:$PATH"
export CUGEO_GEOMETRY_CUDF_LIBRARY="$PREFIX/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so"
[ -x "$PY" ] || { echo "no cuGeo venv; run 1_bare_cmake.sh uv first"; exit 2; }
uv pip install -q --python "$PY" "pyarrow==25.0.1" "pandas==3.1.2" "geopandas==1.2.1" || { echo "package install failed"; exit 2; }

echo "== environment"
. /etc/os-release && echo "$PRETTY_NAME"
"$PY" -c 'import sys; print("python", sys.version.split()[0], sys.base_prefix)'
dpkg-query -W 'libssl3*' 2>/dev/null
ls "$PREFIX/env/conda-meta" | grep -E '^(openssl|libcurl)-[0-9]'
"$PY" -c 'import pyarrow, pandas, geopandas; print("pyarrow", pyarrow.__version__, "pandas", pandas.__version__, "geopandas", geopandas.__version__)'
echo "symbol versions the env's libcurl needs from OpenSSL:"
readelf --dyn-syms -W "$PREFIX/env/lib/libcurl.so.4" | grep -o '[A-Za-z0-9_]*@OPENSSL_3\.[2-9]\.[0-9]*' | sort -u

ok=1
run_case() {  # run_case <first statement> <expected: loads | substring of the error>
  local first="$1" expect="$2" out st
  out=$("$PY" -c "$first
import cugeo.geometry as g
g.build_identity()
print('loads')" 2>&1); st=$?
  local last; last=$(printf '%s\n' "$out" | tail -1)
  if [ "$expect" = "loads" ]; then
    if [ $st -eq 0 ] && [ "$last" = "loads" ]; then echo "PASS  $first -> loads"; else echo "FAIL  $first -> expected to load; got: $last"; ok=0; fi
  else
    if [ $st -ne 0 ] && printf '%s' "$out" | grep -q "$expect"; then echo "PASS  $first -> fails ($expect)"; else echo "FAIL  $first -> expected '$expect'; exit $st; got: $last"; ok=0; fi
  fi
}

echo; echo "== loading order"
run_case "pass" loads
run_case "import cugeo.geometry as g0; g0.build_identity(); import pyarrow.parquet, pandas, ssl, hashlib" loads
run_case "import pyarrow" loads
run_case "import ssl" "libssl.so.3: version \`OPENSSL_3.2.0' not found"
run_case "import hashlib" "libcrypto.so.3: version \`OPENSSL_3.3.0' not found"
run_case "import pyarrow.parquet" "libssl.so.3: version \`OPENSSL_3.2.0' not found"
run_case "import pyarrow.fs" "libssl.so.3: version \`OPENSSL_3.2.0' not found"
run_case "import pandas" "libcrypto.so.3: version \`OPENSSL_3.3.0' not found"
run_case "import geopandas" "libssl.so.3: version \`OPENSSL_3.2.0' not found"
run_case "import cugeo.geometry as g0; import pyarrow.parquet" "libssl.so.3: version \`OPENSSL_3.2.0' not found"

echo; echo "== OpenSSL libraries mapped after each first import"
for first in "import pyarrow" "import ssl" "import hashlib" "import pyarrow.parquet" "import pandas"; do
  "$PY" -c "$first
print('$first:', sorted({l.split()[-1] for l in open('/proc/self/maps') if 'libssl' in l or 'libcrypto' in l}))"
done

echo
[ "$ok" -eq 1 ] && echo "all cases matched" || { echo "some cases did not match"; exit 1; }
