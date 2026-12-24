"""Turn a raster mask (cells equal to 1 are inside) into a study-outline GeoJSON.

    python mask_to_outline.py <mask.tif> <outline.geojson>
"""
import sys

import geopandas as gpd
import rasterio
from rasterio import features
from shapely.geometry import shape

src, dst = sys.argv[1], sys.argv[2]
with rasterio.open(src) as ds:
    a = ds.read(1)
    polys = [shape(g) for g, v in features.shapes((a == 1).astype("uint8"), mask=a == 1, transform=ds.transform)]
    crs = ds.crs
g = gpd.GeoDataFrame(geometry=[gpd.GeoSeries(polys, crs=crs).union_all()], crs=crs).to_crs(4326)
g.to_file(dst, driver="GeoJSON")
print(f"{dst}: {len(polys)} part(s), bounds {[round(float(v), 4) for v in g.total_bounds]}")
