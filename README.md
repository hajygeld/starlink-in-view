# Starlink in view

How many Starlink satellites can be seen from each place on Earth, minute by minute?
For every point on a 0.25-degree grid (1,036,800 points) and every minute of a 24-hour
period, this project counts the satellites that are at least 25 or 40 degrees above the
horizon, weights the result by where people live and shows it on a page with a sky view
for any place.

Live page: <https://hajygeld.github.io/starlink-in-view/>. It is recalculated about every 4 hours
by `.github/workflows/refresh.yml`, which runs every hour and rebuilds when the published data
is more than 3.5 hours old.

> This is geometry, not service. A satellite high in the sky is necessary for a Starlink
> connection but not sufficient: beams, ground stations, capacity, licensing and the
> user's dish all matter.

## Two parts

**The 4 December study** used SpaceX's own published position predictions, captured from
SpaceX's public feed. It holds the validated results and the benchmarks, including the NVIDIA
cuGeo work. The days on either side (3 and 5 December) were run the same way as a check.

**The live page** uses CelesTrak's orbits for Starlink, which CelesTrak fits to the same
SpaceX predictions, and runs the same calculation about every 4 hours on GitHub's servers. Every
refresh also measures how far its positions are from SpaceX's own current predictions, at
5 points across the 24-hour period, by downloading small byte ranges of SpaceX's files.

## Where each claim comes from

| Claim on the page | Code | Evidence |
|---|---|---|
| Satellite positions, 4 Dec (SpaceX predictions, 60 s) | `pipeline/extract_day.py` (needs the private ephemcap archive), `pipeline/to_itrf.py` | `evidence/day/*.summary.json` |
| Elevation test on every grid point, every minute | `pipeline/inview.py`, `pipeline/run_day.py` | `evidence/day/*.summary.json` |
| CUDA program agrees with double precision (differences of 1, at the height limit) | `pipeline/validate_inview.py` | `evidence/validation.json` |
| CUDA program 119 to 166 times faster than the same method on 16 processor threads | `pipeline/bench_cpu_gpu.py` | `evidence/bench_cpu_gpu.json` |
| The processor version used for the live page matches double precision exactly | `pipeline/validate_cpu_grid.py` | `evidence/validate_cpu_grid.json` |
| Population squares placed in countries with cuGeo; identical to GEOS | `pipeline/make_pixel_points.py`, `pipeline/cugeo_pixel_join.py`, `pipeline/baseline_pixel_join.py` | `evidence/cugeo/pixel_join_*.json` |
| Grid squares placed in countries; identical to GEOS | `pipeline/make_join_inputs.py`, `pipeline/cugeo_country_join.py`, `pipeline/baseline_country_join.py` | `evidence/cugeo/join_*.json` |
| Squares just off the coast given the nearest country (cuGeo and GeoPandas agree) | `pipeline/cugeo_nearest_fill.py`, `pipeline/project_for_nearest.py`, `pipeline/merge_assignment.py` | `evidence/cugeo/cugeo_nearest.json`, `nearest_compare.json` |
| Footprint-circle shortcut with cuGeo `ST_DWithin`; time grows with places times satellites; prefilter gives the same answer faster | `pipeline/make_dwithin_inputs.py`, `pipeline/cugeo_dwithin.py`, `pipeline/probe_dwithin_scaling.py`, `pipeline/make_dwithin_prefilter.py`, `pipeline/cugeo_dwithin_prefilter.py` | `evidence/cugeo/cugeo_dwithin_*.json`, `dwithin_scaling.json` |
| Which orbit groups supply satellites above 40° near 56°N | `pipeline/shell_story.py` | `evidence/shell_story.json` |
| Page data matches the calculation (positions, compression, browser counts) | `pipeline/web_export.py`, `pipeline/web_pack.py`, `web/test_skycalc.mjs` | `evidence/page_checks_dec4.json`, `evidence/browser_vs_kernel_dec4.json`; live checks in each period's `methods.json` |
| Live positions against SpaceX's own predictions across the period | `pipeline/live_validate.py` | each period's `methods.json` (`live.position_check`) |

## Reports to NVIDIA cuGeo

Three problems found while building this were reported to the cuGeo maintainers, each with a
reproduction in `repro/cugeo_issues/`:

- [NVIDIA/cugeo#3](https://github.com/NVIDIA/cugeo/issues/3): the build fails when `cmake` is not on PATH.
- [NVIDIA/cugeo#4](https://github.com/NVIDIA/cugeo/issues/4): the native library fails to load after Python has loaded the system OpenSSL.
- [NVIDIA/cugeo#5](https://github.com/NVIDIA/cugeo/issues/5): geography `ST_DWithin` joins compare every pair.

## Environment for the study

Windows 11 with WSL2 Ubuntu 24.04, NVIDIA RTX 5070 Ti (compute capability 12.0), driver
617.42 (CUDA 13.4). NVIDIA cuGeo built from source at commit `d0a34a0`. Setup scripts are in
`setup/`; two build workarounds are documented in `setup/02_build_native.sh` and
`pipeline/cugeo_*.py`.

## Run the live page yourself

```bash
pip install -r requirements.txt
bash refresh.sh          # builds site/ for the next 24 hours on the processor
```

## Data and credits

- Orbits: [CelesTrak](https://celestrak.org) supplemental orbits for Starlink, fitted to
  SpaceX's public predictions. Downloaded once per refresh, per CelesTrak's usage policy.
- SpaceX public Starlink predictions: captured for the 4 December study; byte ranges only for
  the live checks.
- Population: Schiavina M., Freire S., Carioli A., MacManus K. (2023), *GHS-POP R2023A, GHS
  population grid multitemporal (1975-2030)*, European Commission, Joint Research Centre.
  CC BY 4.0.
- Borders and cities: [Natural Earth](https://www.naturalearthdata.com), public domain.
- Earth orientation: IERS, through astropy.
