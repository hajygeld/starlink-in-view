# Starlink in view

How many Starlink satellites are above 25° or 40° from any point on Earth, minute by
minute, for the next 24 hours. The page also shows your own sky.

The data refreshes every 4 hours (`.github/workflows/refresh.yml`).

> This is geometry, not service availability. A satellite above 25° is necessary for a
> Starlink link but not sufficient: beams, gateways, capacity, licensing and the user
> terminal all matter.

## How it works

1. **Orbits.** Each refresh downloads CelesTrak's supplemental orbits for Starlink once;
   CelesTrak fits these to SpaceX's public ephemerides. SGP4 propagates every satellite at
   60 s. TEME is converted to ITRS with GMST 1982 and IERS polar motion, and to GCRS with
   IAU 2006/2000A (`pipeline/live_propagate.py`).
2. **Check against SpaceX.** For 300 random satellites, the job downloads only the byte range
   of SpaceX's own current ephemeris files that covers the first hour of the window, and
   compares positions (`pipeline/live_validate.py`). The page reports the result.
3. **In view.** A ground point sees a satellite when the satellite's elevation above the
   local WGS 84 horizon is at least the threshold. This is tested for every 0.25° cell
   (1,036,800 points) and every minute. On GitHub's runners this uses a binned CPU engine:
   it tests only the cells that can be inside each satellite's view cap, then applies the
   exact float64 test (`pipeline/inview.py`, `CpuGridCounter`). It matches a float64
   brute-force reference exactly. A CUDA kernel version does the same work on a GPU.
4. **People and countries.** Counts are weighted by GHS-POP 2025 population. Countries come
   from a 30″ (about 1 km) assignment of every populated pixel to Natural Earth
   countries, made once with NVIDIA cuGeo (`static/cell_country_pop.parquet`).
5. **Page.** The browser decodes the satellite positions and computes the sky dome with the
   same elevation test (`web/skycalc.js`). The page's methods panel shows every check.

## Data and credits

- Orbits: [CelesTrak](https://celestrak.org) supplemental GP for Starlink, derived from
  SpaceX's public ephemerides. Downloaded once per refresh, per CelesTrak's usage policy.
- Checks: SpaceX public Starlink ephemerides (byte ranges only).
- Population: Schiavina M., Freire S., Carioli A., MacManus K. (2023), *GHS-POP R2023A, GHS
  population grid multitemporal (1975-2030)*, European Commission, Joint Research Centre.
  CC BY 4.0.
- Boundaries and cities: [Natural Earth](https://www.naturalearthdata.com), public domain.
- Earth orientation: IERS, via astropy.

## Run it yourself

```bash
pip install -r requirements.txt
bash refresh.sh          # builds site/ for the next 24 h (CPU engine)
```
