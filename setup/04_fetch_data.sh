#!/usr/bin/env bash
# Public reference datasets. Kept in their own directory, apart from code.
set -euo pipefail
EXT=$HOME/cugeo-work/ext
mkdir -p "$EXT"
cd "$EXT"
GHS=GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0
[ -f "$GHS.zip" ] || curl -fsSL -o "$GHS.zip" \
  "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/GHS_POP_E2025_GLOBE_R2023A_4326_30ss/V1-0/$GHS.zip"
[ -f ne_10m_admin_0_countries.zip ] || curl -fsSL -o ne_10m_admin_0_countries.zip \
  "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
mkdir -p ghs ne
unzip -oq "$GHS.zip" -d ghs
unzip -oq ne_10m_admin_0_countries.zip -d ne
ls -la ghs ne
sha256sum "$GHS.zip" ne_10m_admin_0_countries.zip

# City list for the "Your sky" page
cd "$EXT"
[ -f ne_10m_populated_places_simple.zip ] || curl -fsSL -o ne_10m_populated_places_simple.zip \
  "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_populated_places_simple.zip"
mkdir -p places && unzip -oq ne_10m_populated_places_simple.zip -d places
sha256sum ne_10m_populated_places_simple.zip
