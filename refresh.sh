#!/usr/bin/env bash
# Rebuild the live site for the next 24 h. Used by .github/workflows/refresh.yml.
#   SUPGP_FILE=path  reuse an already downloaded SupGP file (CelesTrak asks for one download per update)
#   ENGINE=cpu|gpu   in-view engine (GitHub runners have no GPU)
set -euo pipefail
cd "$(dirname "$0")"
ENGINE=${ENGINE:-cpu}
mkdir -p work/raw work/live site
if [ -n "${SUPGP_FILE:-}" ]; then
  cp "$SUPGP_FILE" work/raw/supgp.json
else
  curl -fsS --retry 3 -A "starlink-in-view/0.1" -o work/raw/supgp.json \
    "https://celestrak.org/NORAD/elements/supplemental/sup-gp.php?FILE=starlink&FORMAT=json"
fi
python pipeline/live_propagate.py work/raw/supgp.json --t0 auto --hours 24 --out-dir work/live
TAG=$(cat work/live/latest.txt)

# Positions against SpaceX's own forecast at +0, +6, +12, +18 and +23 h (small byte ranges only)
python pipeline/live_validate.py work/live --tag "$TAG" --sample 300 --offsets-h 0,6,12,18,23 --span-min 10 \
  --out work/live/validate_positions.json || echo "position check against SpaceX skipped"

python pipeline/live_build.py --tag "$TAG" --data work/live --validated static/methods_validated.json \
  --pop static/pop_0.25.npy --assign static/cell_country_pop.parquet \
  --places static/places.csv --ne static/countries.csv --static-dir static \
  --engine "$ENGINE" --site site --binary
python web/build_page.py site/index.html
cp web/thumb.png site/thumb.png
echo "site built for window $TAG"
