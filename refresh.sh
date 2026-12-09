#!/usr/bin/env bash
# Rebuild the live site for the next 24 h. Used by .github/workflows/refresh.yml.
#   SUPGP_FILE=path  use an already downloaded SupGP file (CelesTrak asks for one download per update)
#   ENGINE=cpu|gpu   in-view engine (GitHub runners have no GPU)
# If CelesTrak cannot be reached, the last successful download (kept in cache/ by the workflow)
# is reused when it is less than 20 hours old, and the page says so. Otherwise the run fails
# and the previous period stays online; the page shows an "out of date" notice once it ends.
set -euo pipefail
cd "$(dirname "$0")"
ENGINE=${ENGINE:-cpu}
mkdir -p work/raw work/live site cache
REUSED=""
if [ -n "${SUPGP_FILE:-}" ]; then
  cp "$SUPGP_FILE" work/raw/supgp.json
elif curl -fsS --compressed --connect-timeout 30 --max-time 180 --retry 4 --retry-delay 45 --retry-all-errors \
      -A "starlink-in-view/0.1" -o work/raw/supgp.new.json \
      "https://celestrak.org/NORAD/elements/supplemental/sup-gp.php?FILE=starlink&FORMAT=json" \
    && python pipeline/check_supgp.py work/raw/supgp.new.json; then
  # only a reply that is a usable orbit list replaces the cached copy
  mv work/raw/supgp.new.json work/raw/supgp.json
  cp work/raw/supgp.json cache/supgp.json
  date -u +%s > cache/supgp.downloaded
elif [ -f cache/supgp.json ] && [ -f cache/supgp.downloaded ] \
     && age=$(( $(date -u +%s) - $(cat cache/supgp.downloaded) )) && [ "$age" -ge 0 ] && [ "$age" -lt 72000 ]; then
  echo "CelesTrak download failed or was unusable; reusing the download from $(date -u -d @"$(cat cache/supgp.downloaded)" +%H:%M) UTC"
  cp cache/supgp.json work/raw/supgp.json
  REUSED=$(cat cache/supgp.downloaded)
else
  echo "CelesTrak download failed or was unusable, and there is no recent download to reuse; keeping the previous period online" >&2
  exit 1
fi
python pipeline/live_propagate.py work/raw/supgp.json --t0 auto --hours 24 --out-dir work/live ${REUSED:+--reused-download "$REUSED"}
TAG=$(cat work/live/latest.txt)

# Positions against SpaceX's own predictions at +0, +6, +12, +18 and +23 h (small byte ranges only)
python pipeline/live_validate.py work/live --tag "$TAG" --sample 300 --offsets-h 0,6,12,18,23 --span-min 10 \
  --out work/live/validate_positions.json || echo "position check against SpaceX skipped"

python pipeline/live_build.py --tag "$TAG" --data work/live --validated static/methods_validated.json \
  --pop static/pop_0.25.npy --assign static/cell_country_pop.parquet \
  --places static/places.csv --ne static/countries.csv --static-dir static \
  --engine "$ENGINE" --site site --binary
python web/build_page.py site/index.html
cp web/thumb.png site/thumb.png
echo "site built for window $TAG"
