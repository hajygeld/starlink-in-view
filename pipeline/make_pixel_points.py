"""Every populated GHS-POP 30" pixel as a GeoParquet point (pixel centre, EPSG:4326).

Columns: cell (0.25° grid id, same layout as inview.ground_grid), pop, geometry (WKB).
Written in row groups so neither this script nor the readers need it all in RAM.

    python pipeline/make_pixel_points.py ext/ghs/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.tif --out data/join_pixels/points.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import shapely
from rasterio.windows import Window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tif")
    ap.add_argument("--grid", type=float, default=0.25)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--limit-rows", type=int, default=0, help="stop after N raster rows (testing)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    nlon = int(round(360 / a.grid)); nlat = int(round(180 / a.grid))
    geo_meta = ('{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":'
                '{"encoding":"WKB","geometry_types":["Point"],"crs":"EPSG:4326"}}}')
    schema = pa.schema([("cell", pa.int64()), ("pop", pa.float64()), ("geometry", pa.binary())],
                       metadata={b"geo": geo_meta.encode()})
    # GeoParquet "crs" must be PROJJSON; write the proper object via pyproj
    from pyproj import CRS
    import json
    meta = json.loads(geo_meta); meta["columns"]["geometry"]["crs"] = CRS.from_epsg(4326).to_json_dict()
    schema = schema.with_metadata({b"geo": json.dumps(meta).encode()})

    n = 0; tot = 0.0
    with rasterio.open(a.tif) as src, pq.ParquetWriter(out, schema, compression="zstd") as w:
        T = src.transform
        lon_all = (T.c + (np.arange(src.width) + 0.5) * T.a + 180.0) % 360.0 - 180.0
        ci_all = np.clip(np.floor((lon_all + 180.0) / a.grid).astype(np.int64), 0, nlon - 1)
        last = src.height if not a.limit_rows else min(a.limit_rows, src.height)
        for r0 in range(0, last, a.rows):
            h = min(a.rows, last - r0)
            blk = src.read(1, window=Window(0, r0, src.width, h))
            rr, cc = np.nonzero(blk > 0)
            if rr.size == 0:
                continue
            lat = T.f + (r0 + rr + 0.5) * T.e
            lon = lon_all[cc]
            ri = np.clip(np.floor((lat + 90.0) / a.grid).astype(np.int64), 0, nlat - 1)
            pop = blk[rr, cc].astype(np.float64)
            wkb = shapely.to_wkb(shapely.points(lon, lat), byte_order=1)
            w.write_table(pa.table({"cell": ri * nlon + ci_all[cc], "pop": pop,
                                    "geometry": pa.array(list(wkb), pa.binary())}, schema=schema))
            n += rr.size; tot += pop.sum()
    print(f"wrote {out}: {n:,} populated pixels, population {tot:,.0f}")


if __name__ == "__main__":
    main()
