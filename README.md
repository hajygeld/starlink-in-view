# Starlink in view

How many Starlink satellites are high above the horizon at each place on Earth, minute by
minute? For the center of every square of a 0.25-degree grid (1,036,800 points, about 28 km
apart at the equator) and once a minute over a 24-hour period, this project counts the
satellites that are at least 25 or 40 degrees above the horizon, weights the result by the
estimated population of each square and shows it on a page with a sky view for any place.

The headline result, from the study of December 4th, 2026: an estimated 41.1 million people lived
in grid squares where at least one of the day's minute-by-minute checks found no Starlink
satellite 40 degrees or more above the horizon. 98% of them lived north of 56°N. A gap here
means a check at one instant at the center of a square; for example, Stockholm's sky was
without such a satellite for about 13 seconds around 03:49 UTC.

Live page: <https://hajygeld.github.io/starlink-in-view/>. It is recalculated about every 4 hours
by `.github/workflows/refresh.yml`, which runs every hour and rebuilds when the published data
is more than 3.5 hours old.

> These figures describe geometry rather than service. They count the satellites above a chosen
> angle, 25 or 40 degrees, and cannot show whether a connection works, which also depends on the
> terminal, beams, ground stations, capacity and licensing.

## Two parts

**The December 4th study** used SpaceX's own published position predictions, captured from
SpaceX's public feed. It holds the validated results and the benchmarks, including the NVIDIA
cuGeo work. The days on either side (December 3rd and 5th) were run the same way as a check.

**The live page** uses CelesTrak's orbits for Starlink, which CelesTrak fits to the same
SpaceX predictions, and runs the same calculation about every 4 hours on GitHub's servers. Each
refresh also attempts to measure how far its positions are from SpaceX's own current predictions, at
5 points across the 24-hour period, by downloading small byte ranges of SpaceX's files.

## Where each claim comes from

| Claim on the page | Code | Evidence |
|---|---|---|
| Satellite positions, December 4th (SpaceX predictions, 60 s) | `pipeline/extract_day.py` (needs the private ephemcap archive), `pipeline/to_itrf.py` | `evidence/day/*.summary.json` |
| Elevation test on every grid point, every minute | `pipeline/inview.py`, `pipeline/run_day.py` | `evidence/day/*.summary.json` |
| CUDA program agrees with double precision at five times from 00:00 on December 4th to 00:00 on December 5th at 25° (16 to 27 grid points differ, each by 1, at the height limit) | `pipeline/validate_inview.py` | `evidence/validation.json` |
| CUDA program 119 to 166 times faster than the same method on 16 processor threads, in the recorded runs (graphics card times average ten runs with the data on the card; processor times are single runs including data preparation; the ratio varies between runs) | `pipeline/bench_cpu_gpu.py` | `evidence/bench_cpu_gpu.json` |
| A full day at one height limit: 13.8 s of graphics card time for the CUDA program (16.7 trillion satellite and place checks) | `pipeline/run_day.py` | `evidence/day/*.summary.json` (`kernel_s_total`) |
| The processor version used for the live page gives the same count at every grid point as double precision, at three times of December 4th at both height limits | `pipeline/validate_cpu_grid.py` | `evidence/validate_cpu_grid.json` |
| cuGeo tested 42,569,168 populated 30 arcsecond squares against the country outlines in 2.17 s (first run) and matched 42,144,457; GEOS with 16 worker processes took 328 s and found the same matches and population totals, to rounding | `pipeline/make_pixel_points.py`, `pipeline/cugeo_pixel_join.py`, `pipeline/baseline_pixel_join.py` | `evidence/cugeo/pixel_join_*.json` |
| Grid square centers tested against the country outlines; same square and country pairs as GEOS | `pipeline/make_join_inputs.py`, `pipeline/cugeo_country_join.py`, `pipeline/baseline_country_join.py` | `evidence/cugeo/join_*.json` |
| The other 424,711 squares, outside every outline, given the nearest country outline in Web Mercator (cuGeo's answer is one of GEOS's nearest answers for every square) | `pipeline/project_for_nearest.py`, `pipeline/cugeo_nearest_fill.py`, `pipeline/merge_assignment.py` | `evidence/cugeo/cugeo_nearest.json`, `nearest_compare.json` |
| Footprint-circle shortcut with cuGeo `ST_DWithin`; time grows with places times satellites; prefilter gives the same answer faster | `pipeline/make_dwithin_inputs.py`, `pipeline/cugeo_dwithin.py`, `pipeline/probe_dwithin_scaling.py`, `pipeline/make_dwithin_prefilter.py`, `pipeline/cugeo_dwithin_prefilter.py` | `evidence/cugeo/cugeo_dwithin_*.json`, `dwithin_scaling.json` |
| Which orbit groups supply satellites at 40° or higher near 56°N, on December 4th | `pipeline/web_export.py` (orbit group of each satellite), `pipeline/shell_story.py` | `evidence/shell_story.json` |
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

Node.js 18 or later must be on PATH: the build runs `web/test_skycalc.mjs` to compare the
counts the page calculates in the browser with the main calculation. If that check cannot
run, the page says so instead of quoting a result. To avoid downloading the orbits again,
set `SUPGP_FILE` to a file downloaded earlier.

The study scripts also need SciPy and Numba for the validation steps and a build of NVIDIA
cuGeo at commit `d0a34a0` for the cuGeo steps (see `setup/`).

## Data and credits

- Orbits: [CelesTrak](https://celestrak.org) supplemental orbits (SupGP) for Starlink,
  fitted to SpaceX's public predictions. Downloaded at most once per rebuild, normally once per
  CelesTrak update, following CelesTrak's [usage policy](https://celestrak.org/usage-policy.php).
- SpaceX public Starlink predictions: captured for the December 4th study; byte ranges only for
  the live checks.
- Population: Schiavina M., Freire S., Carioli A., MacManus K. (2023), *GHS-POP R2023A, GHS
  population grid multitemporal (1975-2030)*, European Commission, Joint Research Centre,
  [doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE).
  The GHSL release is described in Pesaresi M., Schiavina M., Politis P., Freire S.,
  Krasnodębska K., Uhl J. H. et al. (2024), *Advances on the Global Human Settlement Layer by
  joint assessment of Earth Observation and population survey data*, International Journal of
  Digital Earth 17(1), [doi:10.1080/17538947.2024.2390454](https://doi.org/10.1080/17538947.2024.2390454).
  © European Union, 1995-2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  This project uses the 2025 estimate at 30 arcseconds, places each populated square in a
  country (nearest country outline for squares outside every outline) and adds the squares up
  into 0.25-degree grid squares.
- Borders and cities: [Natural Earth](https://www.naturalearthdata.com), public domain.
- Country names: formal names of states from the United Nations terminology database
  ([UNTERM](https://unterm.un.org/unterm2/en/country), `static/un_formal_names.csv`), names of
  other areas from the United Nations Statistics Division's
  [M49 list of countries and areas](https://unstats.un.org/unsd/methodology/m49/overview/)
  (`static/un_m49_names.csv`), matched by ISO code in `pipeline/country_names.py`. Areas neither
  list includes keep Natural Earth's long name.
- Earth orientation: IERS Rapid Service/Prediction Centre (finals2000A), through astropy.
