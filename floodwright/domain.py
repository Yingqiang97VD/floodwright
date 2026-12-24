"""Study outline -> model grid (metric, UTM) and gauge search area."""
import json
import math

import geopandas as gpd


def build(cfg, log=print):
    out = cfg["workdir"] / "domain"
    out.mkdir(exist_ok=True)
    outline = gpd.read_file(cfg["study_area"])
    if outline.crs is None:
        raise SystemExit(f"{cfg['study_area']} has no coordinate system")
    outline = gpd.GeoDataFrame(geometry=[outline.to_crs(4326).union_all()], crs=4326)
    utm = outline.estimate_utm_crs()
    o = outline.to_crs(utm)
    res, buf = float(cfg["resolution_m"]), float(cfg["grid_buffer_m"])
    minx, miny, maxx, maxy = o.total_bounds
    x0 = math.floor((minx - buf) / res) * res
    y0 = math.floor((miny - buf) / res) * res
    x1 = math.ceil((maxx + buf) / res) * res
    y1 = math.ceil((maxy + buf) / res) * res
    grid = {"crs": utm.to_string(), "resolution_m": res, "x_min": x0, "y_max": y1,
            "nx": int(round((x1 - x0) / res)), "ny": int(round((y1 - y0) / res)),
            "outline_area_km2": round(float(o.area.sum()) / 1e6, 1)}
    search = gpd.GeoDataFrame(geometry=o.buffer(float(cfg["gauge_search_buffer_m"])), crs=utm).to_crs(4326)
    outline.to_file(out / "outline.geojson", driver="GeoJSON")
    search.to_file(out / "gauge_search_area.geojson", driver="GeoJSON")
    (out / "grid.json").write_text(json.dumps(grid, indent=1))
    log(f"domain: outline {grid['outline_area_km2']} km2, grid {grid['nx']} x {grid['ny']} cells of {res:g} m in {grid['crs']}")
    return {"outline": outline, "search": search, "grid": grid}
