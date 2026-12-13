#!/usr/bin/env bash
# Rebuild the live site for the next 24 h. Used by .github/workflows/refresh.yml.
#   SUPGP_FILE=path  use an already downloaded SupGP file
#   ENGINE=cpu|gpu   in-view engine (GitHub runners have no GPU)
# CelesTrak asks for one download per update and at least two hours between SupGP downloads, so
# a download less than two hours old (kept in cache/ by the workflow) is always reused, even on a
# forced rebuild. If CelesTrak cannot be reached, or its reply fails the full check, a download
# less than 20 hours old is reused and the page says so. Otherwise the run fails and the previous
# period stays online; the page shows an "out of date" notice once it ends.
set -euo pipefail
cd "$(dirname "$0")"
ENGINE=${ENGINE:-cpu}
mkdir -p work/raw work/live site cache
REUSED=""        # set only when a failed download forced the reuse
DOWNLOADED=""    # when the orbits in use were downloaded (Unix time)
NOW=$(date -u +%s)
AGE=-1
PREVIOUS=()     # the cached file, which a new download is compared with
if [ -f cache/supgp.json ] && [ -f cache/supgp.downloaded ]; then
  AGE=$(( NOW - $(cat cache/supgp.downloaded) )); PREVIOUS=(--previous cache/supgp.json)
fi

if [ -n "${SUPGP_FILE:-}" ]; then
  cp "$SUPGP_FILE" work/raw/supgp.json
elif [ "$AGE" -ge 0 ] && [ "$AGE" -lt 7200 ]; then
  echo "Reusing the orbits downloaded $(( AGE / 60 )) minutes ago (CelesTrak asks for two hours between downloads)"
  cp cache/supgp.json work/raw/supgp.json
  DOWNLOADED=$(cat cache/supgp.downloaded)
elif curl -fsS --compressed --connect-timeout 30 --max-time 180 --retry 4 --retry-delay 45 --retry-all-errors \
      -A "starlink-in-view/0.1" -o work/raw/supgp.new.json \
      "https://celestrak.org/NORAD/elements/supplemental/sup-gp.php?FILE=starlink&FORMAT=json" \
    && python pipeline/check_supgp.py work/raw/supgp.new.json "${PREVIOUS[@]}"; then
  # only a reply that passes the full check replaces the cached copy, together with its time
  mv work/raw/supgp.new.json work/raw/supgp.json
  cp work/raw/supgp.json cache/supgp.json
  date -u +%s > cache/supgp.downloaded
  DOWNLOADED=$(cat cache/supgp.downloaded)
elif [ "$AGE" -ge 0 ] && [ "$AGE" -lt 72000 ]; then
  echo "CelesTrak download failed or was unusable; reusing the download from $(date -u -d @"$(cat cache/supgp.downloaded)" +%H:%M) UTC"
  cp cache/supgp.json work/raw/supgp.json
  REUSED=$(cat cache/supgp.downloaded)
  DOWNLOADED=$REUSED
else
  echo "CelesTrak download failed or was unusable, and there is no recent download to reuse; keeping the previous period online" >&2
  exit 1
fi
python pipeline/live_propagate.py work/raw/supgp.json --t0 auto --hours 24 --out-dir work/live \
  ${DOWNLOADED:+--downloaded "$DOWNLOADED"} ${REUSED:+--reused-download "$REUSED"}
TAG=$(cat work/live/latest.txt)

# Positions against SpaceX's own predictions at +0, +6, +12, +18 and +23 h (small byte ranges only).
# An earlier result is removed first, so a failed check can never be published as this period's.
rm -f work/live/validate_positions.json
python pipeline/live_validate.py work/live --tag "$TAG" --sample 300 --offsets-h 0,6,12,18,23 --span-min 10 \
  --out work/live/validate_positions.json || echo "position check against SpaceX skipped"

python pipeline/live_build.py --tag "$TAG" --data work/live --validated static/methods_validated.json \
  --pop static/pop_0.25.npy --assign static/cell_country_pop.parquet \
  --places static/places.csv --ne static/countries.csv --static-dir static \
  --engine "$ENGINE" --site site --binary
python web/build_page.py site/index.html
cp web/thumb.png site/thumb.png
echo "site built for window $TAG"
