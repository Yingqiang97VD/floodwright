"""Raster stage: DEM, land cover and rivers from Earth Engine, put onto the model grid.

Writes
  <workdir>/raw/     downloads in their fine form (10 m DEM, 30 m land cover, MERIT Hydro on its own grid)
  <workdir>/grid/    everything on the model grid (the cells of domain/grid.json)
  <workdir>/rivers/  river reaches (lines), river cells, gauges placed on the rivers, rivers entering and leaving
Files that already exist in raw/ are reused unless --refresh is given, so a re-run needs no Earth Engine.
"""
import json
import math
import re
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio import features
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from shapely.geometry import LineString

from . import earthengine as eeio

DEM_ID = "USGS/3DEP/10m_collection"
LC_ID = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"
IMP_ID = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/FRACTIONAL_IMPERVIOUS_SURFACE"
NLCD_OFFICIAL_ID = "USGS/NLCD_RELEASES/2019_REL/NLCD"
MERIT_ID = "MERIT/Hydro/v1_0_1"
MERIT_STEP = 1 / 1200                                   # 3 arc-seconds
MERIT_X0, MERIT_Y0 = -180 - MERIT_STEP / 2, 85 - MERIT_STEP / 2

NLCD_NAMES = {11: "Open water", 12: "Ice/snow", 21: "Developed, open space", 22: "Developed, low intensity",
              23: "Developed, medium intensity", 24: "Developed, high intensity", 31: "Barren",
              41: "Deciduous forest", 42: "Evergreen forest", 43: "Mixed forest", 51: "Dwarf scrub",
              52: "Shrub/scrub", 71: "Grassland", 72: "Sedge", 81: "Pasture/hay", 82: "Cultivated crops",
              90: "Woody wetlands", 95: "Emergent herbaceous wetlands"}
# Manning's n for floodplain flow (depths above about 0.3 m): the typical values of the NLCD table in the
# HEC-RAS 2D User's Manual (v6.6), as implemented in GRASS r.manning (source=hecras, method=medium).
MANNING_NLCD = {11: 0.035, 21: 0.040, 22: 0.085, 23: 0.100, 24: 0.160, 31: 0.030, 41: 0.140, 42: 0.120,
                43: 0.130, 51: 0.035, 52: 0.100, 71: 0.035, 72: 0.035, 81: 0.035, 82: 0.030, 90: 0.100, 95: 0.060}
# Bankfull width and depth (m) from drainage area (km2): W = aw * A^bw, D = ad * A^bd.
# Bieger et al. (2015), JAWRA 51(3), 842-858, doi:10.1111/jawr.12282: physiographic divisions and provinces.
BANKFULL = {
    "USA": (2.70, 0.352, 0.30, 0.213),
    "Laurentian Upland": (4.15, 0.308, 0.31, 0.202),
    "Atlantic Plain": (2.22, 0.363, 0.24, 0.323),
    "Appalachian Highlands": (3.12, 0.415, 0.26, 0.287),
    "Appalachian Plateaus": (3.18, 0.430, 0.26, 0.290),
    "Blue Ridge": (3.77, 0.390, 0.25, 0.310),
    "New England": (5.90, 0.280, 0.34, 0.220),
    "Piedmont": (2.84, 0.410, 0.26, 0.310),
    "Valley and Ridge": (2.79, 0.420, 0.23, 0.290),
    "Interior Plains": (2.56, 0.351, 0.38, 0.191),
    "Central Lowland": (2.98, 0.340, 0.48, 0.170),
    "Great Plains": (0.92, 0.450, 0.32, 0.150),
    "Interior Low Plateaus": (2.68, 0.420, 0.18, 0.420),
    "Interior Highlands": (23.23, 0.121, 0.27, 0.267),
    "Ozark Plateaus": (14.56, 0.180, 0.05, 0.510),
    "Rocky Mountain System": (1.24, 0.435, 0.23, 0.225),
    "Middle Rocky Mountains": (0.82, 0.520, 0.33, 0.200),
    "Northern Rocky Mountains": (1.20, 0.440, 0.23, 0.240),
    "Southern Rocky Mountains": (1.85, 0.340, 0.19, 0.200),
    "Wyoming Basin": (0.73, 0.500, 0.11, 0.300),
    "Intermontane Plateaus": (1.11, 0.415, 0.07, 0.329),
    "Basin and Range": (3.75, 0.280, 0.20, 0.190),
    "Colorado Plateaus": (0.98, 0.330, 0.03, 0.390),
    "Columbia Plateau": (0.55, 0.530, 0.23, 0.210),
    "Pacific Mountain System": (2.76, 0.399, 0.23, 0.294),
    "Cascade-Sierra Mountains": (4.08, 0.340, 0.19, 0.300),
    "Pacific Border": (2.20, 0.440, 0.21, 0.330),
}
# MERIT Hydro flow directions (D8, row/col steps on a north-up grid)
D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


# ---------------------------------------------------------------- small helpers
def _grid(dom):
    g = dom["grid"]
    return g["crs"], float(g["x_min"]), float(g["y_max"]), float(g["resolution_m"]), int(g["nx"]), int(g["ny"])


def write_tif(path, bands, crs, transform, nodata=None):
    if isinstance(bands, np.ndarray):
        bands = {"value": bands}
    a0 = next(iter(bands.values()))
    prof = dict(driver="GTiff", height=a0.shape[0], width=a0.shape[1], count=len(bands), dtype=a0.dtype, crs=crs,
                transform=transform, nodata=nodata, compress="deflate", tiled=True, blockxsize=256, blockysize=256,
                predictor=3 if a0.dtype.kind == "f" else 2, BIGTIFF="IF_SAFER")
    with rasterio.open(path, "w", **prof) as ds:
        for i, (name, a) in enumerate(bands.items(), 1):
            ds.write(a, i)
            ds.set_band_description(i, name)


def read_tif(path):
    with rasterio.open(path) as ds:
        return {(ds.descriptions[i] or f"b{i + 1}"): ds.read(i + 1) for i in range(ds.count)}, ds.transform


def _blocks(a, k):
    """(ny*k, nx*k) -> (ny, nx, k*k): the fine cells of each model cell."""
    ny, nx = a.shape[0] // k, a.shape[1] // k
    return a[:ny * k, :nx * k].reshape(ny, k, nx, k).swapaxes(1, 2).reshape(ny, nx, k * k)


def _box4326(dom, margin=0.0):
    crs, x0, y0, res, nx, ny = _grid(dom)
    w, s, e, n = transform_bounds(crs, "EPSG:4326", x0, y0 - ny * res, x0 + nx * res, y0, densify_pts=21)
    return w - margin, s - margin, e + margin, n + margin


def _sources(raw):
    f = raw / "sources.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _save_sources(raw, src):
    (raw / "sources.json").write_text(json.dumps(src, indent=1))


def _year_ids(collection_id):
    import ee
    ids = ee.ImageCollection(collection_id).aggregate_array("system:index").getInfo()
    out = {}
    for i in ids:
        m = re.search(r"(?:^|_)(\d{4})(?:_|$)", i)
        if m:
            out[int(m.group(1))] = i
    return out


def _nearest(years, want):
    return min(years, key=lambda y: (abs(y - want), -y))


# ---------------------------------------------------------------- DEM
def get_dem(cfg, dom, raw, log, refresh):
    crs, x0, y0, res, nx, ny = _grid(dom)
    fine = float(cfg["dem_fine_m"])
    k = int(round(res / fine))
    if k < 1 or abs(k * fine - res) > 1e-6:
        raise SystemExit("resolution_m must be a whole multiple of dem_fine_m")
    f = raw / f"dem_{fine:g}m.tif"
    src = _sources(raw)
    if f.exists() and not refresh:
        a = read_tif(f)[0]["elevation_m"]
        log(f"dem: using {f.name} ({a.shape[1]} x {a.shape[0]} cells)")
    else:
        import ee
        eeio.init(cfg["ee_project"], log)
        w, s, e, n = _box4326(dom, 0.01)
        col = ee.ImageCollection(DEM_ID).filterBounds(ee.Geometry.Rectangle([w, s, e, n]))
        tiles = col.aggregate_array("system:index").getInfo()
        if not tiles:
            raise SystemExit("no 3DEP DEM covers the study area (3DEP covers the United States only)")
        img = col.map(lambda i: i.resample("bilinear")).mosaic().unmask(-9999)
        log(f"dem: downloading 3DEP 1/3 arc-second DEM ({len(tiles)} source tiles) at {fine:g} m, "
            f"{nx * k} x {ny * k} cells")
        a = eeio.download(img, ["elevation"], crs, x0, y0, fine, nx * k, ny * k, fill=-9999, log=log, label="dem")["elevation"]
        a[a <= -9000] = np.nan
        write_tif(f, {"elevation_m": a}, crs, from_origin(x0, y0, fine, fine), nodata=np.nan)
        src["dem"] = {"dataset": DEM_ID, "source_tiles": tiles, "cell_m": fine, "resampling": "bilinear",
                      "vertical_datum": "NAVD88", "downloaded": pd.Timestamp.now().isoformat(timespec="seconds")}
        _save_sources(raw, src)
    b = _blocks(a, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, low = np.nanmean(b, -1).astype("float32"), np.nanmin(b, -1).astype("float32")
    missing = np.isnan(b).sum(-1)
    return {"fine": a, "k": k, "mean": mean, "min": low, "fine_missing": missing}


# ---------------------------------------------------------------- land cover
def get_landcover(cfg, dom, raw, log, refresh):
    crs, x0, y0, res, nx, ny = _grid(dom)
    k = max(1, int(round(res / 30)))
    lres = res / k
    want = cfg["landcover_year"] or pd.Timestamp(cfg["scenario"]["start"]).year
    src = _sources(raw)
    files = {"lc": raw / f"landcover_{lres:g}m.tif", "imp": raw / f"impervious_{lres:g}m.tif",
             "off": raw / f"landcover_official_{lres:g}m.tif"}
    if refresh or "landcover" not in src or not all(p.exists() for p in files.values()) or src["landcover"]["wanted_year"] != want:
        import ee
        eeio.init(cfg["ee_project"], log)
        ly, iy = _year_ids(LC_ID), _year_ids(IMP_ID)
        oy = {int(i): i for i in ee.ImageCollection(NLCD_OFFICIAL_ID).aggregate_array("system:index").getInfo()}
        y_lc, y_imp, y_off = _nearest(ly, want), _nearest(iy, want), _nearest(oy, want)
        log(f"land cover: downloading Annual NLCD {y_lc} land cover and {y_imp} impervious surface, and NLCD "
            f"release {y_off} for comparison, at {lres:g} m")
        get = lambda img, band, label: eeio.download(img.rename(band).unmask(0), [band], crs, x0, y0, lres, nx * k, ny * k,
                                                     dtype="uint8", fill=0, log=log, label=label)[band]
        lc = get(ee.Image(f"{LC_ID}/{ly[y_lc]}").select(0), "landcover", "land cover")
        imp = get(ee.Image(f"{IMP_ID}/{iy[y_imp]}").select(0), "impervious", "impervious")
        off = get(ee.Image(f"{NLCD_OFFICIAL_ID}/{oy[y_off]}").select("landcover"), "landcover", "NLCD release")
        t = from_origin(x0, y0, lres, lres)
        write_tif(files["lc"], {f"nlcd_class_{y_lc}": lc}, crs, t, nodata=0)
        write_tif(files["imp"], {f"impervious_pct_{y_imp}": imp}, crs, t, nodata=0)
        write_tif(files["off"], {f"nlcd_class_{y_off}": off}, crs, t, nodata=0)
        src["landcover"] = {"wanted_year": want, "landcover": f"{LC_ID}/{ly[y_lc]}", "landcover_year": y_lc,
                            "impervious": f"{IMP_ID}/{iy[y_imp]}", "impervious_year": y_imp,
                            "official": f"{NLCD_OFFICIAL_ID}/{oy[y_off]}", "official_year": y_off,
                            "cell_m": lres, "resampling": "nearest",
                            "downloaded": pd.Timestamp.now().isoformat(timespec="seconds")}
        _save_sources(raw, src)
    else:
        lc, imp, off = (next(iter(read_tif(files[n])[0].values())) for n in ("lc", "imp", "off"))
        log(f"land cover: using {files['lc'].name}, {files['imp'].name}, {files['off'].name}")
    info = src["landcover"]

    table = {**MANNING_NLCD, **{int(c): float(v) for c, v in (cfg.get("manning_n") or {}).items()}}
    lut = np.full(256, np.nan, dtype="float32")
    for c, v in table.items():
        lut[c] = v
    ok = (lc > 0) & (lc < 250)
    present = sorted(int(c) for c in np.unique(lc[ok]))
    unmapped = [c for c in present if c not in table]
    blc = _blocks(np.where(ok, lc, 0).astype("uint8"), k)
    nvalid = (blc > 0).sum(-1)
    counts = np.stack([(blc == c).sum(-1) for c in present], -1)
    major = np.asarray(present, dtype="uint8")[counts.argmax(-1)]
    major[nvalid == 0] = 0
    nfine = np.where(ok, lut[lc], np.nan)
    impf = np.where(imp <= 100, imp.astype("float32"), np.nan)
    impf[~ok] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        manning = np.nanmean(_blocks(nfine, k), -1).astype("float32")
        imperv = np.nanmean(_blocks(impf, k), -1).astype("float32")
        water = np.where(nvalid > 0, (blc == 11).sum(-1) / np.maximum(nvalid, 1), np.nan).astype("float32")
    return {"fine": lc, "official": off, "imp_fine": imp, "k": k, "major": major, "manning": manning,
            "impervious": imperv, "water_frac": water, "table": table, "present": present,
            "unmapped": unmapped, "info": info}


# ---------------------------------------------------------------- MERIT Hydro
def get_merit(cfg, dom, raw, log, refresh, margin=0.1):
    f = raw / "merit_hydro.tif"
    src = _sources(raw)
    if f.exists() and not refresh:
        d, t = read_tif(f)
        log(f"rivers: using {f.name}")
        return d, t.c, t.f
    import ee
    eeio.init(cfg["ee_project"], log)
    w, s, e, n = _box4326(dom, margin)
    c0, c1 = math.floor((w - MERIT_X0) / MERIT_STEP), math.ceil((e - MERIT_X0) / MERIT_STEP)
    r0, r1 = math.floor((MERIT_Y0 - n) / MERIT_STEP), math.ceil((MERIT_Y0 - s) / MERIT_STEP)
    mx0, my0, W, H = MERIT_X0 + c0 * MERIT_STEP, MERIT_Y0 - r0 * MERIT_STEP, c1 - c0, r1 - r0
    bands = ["upa", "wth", "dir", "elv"]
    log(f"rivers: downloading MERIT Hydro ({', '.join(bands)}) on its own 3 arc-second grid, {W} x {H} cells")
    img = ee.Image(MERIT_ID).select(bands).toFloat().unmask(-9999)
    d = eeio.download(img, bands, "EPSG:4326", mx0, my0, MERIT_STEP, W, H, fill=-9999, tile=1024, log=log, label="MERIT")
    for b in bands:
        d[b][d[b] <= -9000] = np.nan
    write_tif(f, d, "EPSG:4326", from_origin(mx0, my0, MERIT_STEP, MERIT_STEP), nodata=np.nan)
    src["rivers"] = {"dataset": MERIT_ID, "bands": bands, "cell_deg": MERIT_STEP, "resampling": "none (own grid)",
                     "downloaded": pd.Timestamp.now().isoformat(timespec="seconds")}
    _save_sources(raw, src)
    return d, mx0, my0


def _downstream(dirs):
    """Flat index of the downstream pixel of every pixel (-1 where none or outside the window)."""
    h, w = dirs.shape
    down = np.full(h * w, -1, dtype=np.int64)
    rr, cc = np.indices((h, w))
    for code, (dr, dc) in D8.items():
        sel = dirs == code
        r2, c2 = rr[sel] + dr, cc[sel] + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        idx = np.flatnonzero(sel)[ok]
        down[idx] = r2[ok] * w + c2[ok]
    return down


def trace_rivers(M, thr):
    """River reaches (lists of MERIT pixels, upstream to downstream) where upstream area >= thr km2."""
    upa = M["upa"]
    h, w = upa.shape
    down_all = _downstream(np.nan_to_num(M["dir"], nan=0).astype(int))
    river = (np.nan_to_num(upa, nan=0) >= thr).ravel()
    down = np.where(river, down_all, -1)
    ok = down >= 0
    ok[ok] = river[down[ok]]
    down[~ok] = -1
    ndon = np.bincount(down[river & (down >= 0)], minlength=h * w)
    reaches = []
    for s in np.flatnonzero(river & (ndon != 1)):
        path, p = [s], down[s]
        while p >= 0 and ndon[p] == 1:
            path.append(p)
            p = down[p]
        if p >= 0:
            path.append(p)
        if len(path) > 1:
            reaches.append(path)
    return reaches, river, down, down_all, ndon


def _cells_along(P, x0, y0, res, nx, ny, low):
    """Model cells crossed by polyline P (upstream to downstream), 4-connected. Returns rows, cols, vertex index."""
    seg = np.diff(P, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    m = np.maximum(1, np.ceil(L / (res / 10)).astype(int))
    pts, vid = [], []
    for i in range(len(seg)):
        t = np.arange(m[i]) / m[i]
        pts.append(P[i] + t[:, None] * seg[i])
        vid.append(np.where(t < 0.5, i, i + 1))
    pts.append(P[-1:])
    vid.append(np.array([len(P) - 1]))
    pts, vid = np.vstack(pts), np.concatenate(vid)
    col = np.floor((pts[:, 0] - x0) / res).astype(int)
    row = np.floor((y0 - pts[:, 1]) / res).astype(int)
    inside = (row >= 0) & (row < ny) & (col >= 0) & (col < nx)
    out, prev = [], None
    for r, c, v, ins in zip(row, col, vid, inside):
        if not ins:
            prev = None
            continue
        if prev is not None and (r, c) == prev[:2]:
            out[-1] = (r, c, v)            # keep the most downstream vertex of the cell
            continue
        if prev is not None and abs(r - prev[0]) == 1 and abs(c - prev[1]) == 1:
            a, b = (prev[0], c), (r, prev[1])  # corner step: add the lower of the two side cells
            pick = a if np.nan_to_num(low[a], nan=1e9) <= np.nan_to_num(low[b], nan=1e9) else b
            out.append((pick[0], pick[1], prev[2]))
        out.append((r, c, v))
        prev = (r, c, v)
    if not out:
        return np.empty(0, int), np.empty(0, int), np.empty(0, int)
    o = np.array(out)
    return o[:, 0], o[:, 1], o[:, 2]


def _pixel_cells(M, mx0, my0, dom):
    """Position of every MERIT pixel: lon, lat, UTM x, y, and the model cell (row, col) it falls in."""
    crs, x0, y0, res, nx, ny = _grid(dom)
    H, W = M["upa"].shape
    rr, cc = np.divmod(np.arange(H * W), W)
    lon, lat = mx0 + (cc + 0.5) * MERIT_STEP, my0 - (rr + 0.5) * MERIT_STEP
    X, Y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    pc = np.floor((X - x0) / res).astype(int)
    pr = np.floor((y0 - Y) / res).astype(int)
    in_grid = (pr >= 0) & (pr < ny) & (pc >= 0) & (pc < nx)
    return lon, lat, X, Y, pr, pc, in_grid


def _step_km(p, q, W, lat):
    dr, dc = q // W - p // W, q % W - p % W
    return MERIT_STEP * 111.2 * math.hypot(dr, dc * math.cos(math.radians(lat[p])))


def close_river_loops(cfg, dom, M, mx0, my0, mask, log):
    """A river that leaves the active area and comes back (a meander along its edge) would be cut into
    pieces, each with its own outflow and inflow. Add every such outside stretch shorter than
    close_loops_km, with a corridor of grid_buffer_m on both sides, to the active area."""
    from scipy import ndimage
    crs, x0, y0, res, nx, ny = _grid(dom)
    max_km = float(cfg.get("close_loops_km") or 0)
    if max_km <= 0:
        return mask, []
    _, river, down, _, _ = trace_rivers(M, float(cfg["river_min_area_km2"]))
    W = M["upa"].shape[1]
    upa = M["upa"].ravel()
    lon, lat, X, Y, pr, pc, in_grid = _pixel_cells(M, mx0, my0, dom)
    rad = max(1, int(round(float(cfg["grid_buffer_m"]) / res)))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    disk = xx ** 2 + yy ** 2 <= rad ** 2
    mask = mask.astype(bool)
    added = []
    for _ in range(5):                                  # a new corridor can make another loop
        act = np.zeros(river.size, bool)
        act[in_grid] = mask[pr[in_grid], pc[in_grid]]
        fl = np.flatnonzero(river & act & (down >= 0))
        seed = np.zeros_like(mask)
        for p in fl[~act[down[fl]]]:
            path, q, km = [], int(down[p]), 0.0
            while q >= 0 and not act[q] and in_grid[q] and km <= max_km:
                km += _step_km(path[-1] if path else int(p), q, W, lat)
                path.append(q)
                q = int(down[q])
            if q >= 0 and act[q] and path:
                seed[pr[path], pc[path]] = True
                added.append({"leaves_lon": round(float(lon[p]), 5), "leaves_lat": round(float(lat[p]), 5),
                              "upa_km2": round(float(upa[p]), 1), "outside_km": round(km, 1)})
        if not seed.any():
            break
        mask |= ndimage.binary_dilation(seed, structure=disk)
    return mask.astype("uint8"), added


def mask_outline(mask, transform, crs):
    """The active area as polygons (for maps and as active_area.geojson)."""
    from shapely.geometry import shape
    geoms = [shape(g) for g, v in features.shapes(mask.astype("uint8"), mask=mask == 1, transform=transform) if v == 1]
    return gpd.GeoSeries(geoms, crs=crs)


def build_rivers(cfg, dom, M, mx0, my0, mask, dem_min, log):
    crs, x0, y0, res, nx, ny = _grid(dom)
    thr = float(cfg["river_min_area_km2"])
    H, W = M["upa"].shape
    reaches, river, down, down_all, ndon = trace_rivers(M, thr)
    lon, lat, X, Y, pr, pc, in_grid = _pixel_cells(M, mx0, my0, dom)
    active = np.zeros(H * W, bool)
    active[in_grid] = mask[pr[in_grid], pc[in_grid]] == 1

    upa, wth = M["upa"].ravel(), M["wth"].ravel()
    # Bankfull width and depth from the regional curve. MERIT's own width is kept only for comparison: for
    # small streams it is missing, set to a constant, or measures a lake the stream flows into.
    region = cfg.get("bankfull_region") or "USA"
    if region not in BANKFULL:
        raise SystemExit(f"bankfull_region must be one of: {', '.join(BANKFULL)}")
    aw, bw, ad, bd = BANKFULL[region]
    A = np.maximum(np.nan_to_num(upa, nan=0), 1e-3)
    width, depth = aw * A ** bw, ad * A ** bd
    fit = {"region": region, "aw": aw, "bw": bw, "ad": ad, "bd": bd}

    rows, geoms = [], []
    cell_rows = []
    for k, path in enumerate(reaches):
        path = np.asarray(path)
        if not in_grid[path].any():
            continue
        P = np.column_stack([X[path], Y[path]])
        r, c, v = _cells_along(P, x0, y0, res, nx, ny, dem_min)
        pix = path[v]
        if ndon[path[-1]] >= 2 and len(path) > 1:
            # cells on the closing confluence carry the river's own size, not that of the river it joins
            pix = np.where(v == len(path) - 1, path[-2], pix)
        for j in range(len(r)):
            p = pix[j]
            cell_rows.append((k, j, r[j], c[j], round(float(upa[p]), 3), round(float(width[p]), 2), round(float(depth[p]), 3),
                              round(float(wth[p]), 1) if np.isfinite(wth[p]) else np.nan, p))
        geoms.append(LineString(P))
        rows.append({"reach": k, "upa_start_km2": round(float(upa[path[0]]), 2), "upa_end_km2": round(float(upa[path[-1]]), 2),
                     "length_km": round(float(np.hypot(*np.diff(P, axis=0).T).sum()) / 1000, 3),
                     "width_end_m": round(float(width[path[-1]]), 1), "depth_end_m": round(float(depth[path[-1]]), 2),
                     "cells": len(r), "starts_at": "head" if ndon[path[0]] == 0 else "confluence"})
    reach_gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)
    cells = pd.DataFrame(cell_rows, columns=["reach", "order", "row", "col", "upa_km2", "width_m", "depth_m",
                                             "merit_width_m", "merit_pixel"])
    cells["active"] = mask[cells.row, cells.col] == 1
    # one value per model cell: the reach with the largest upstream area wins
    best = cells.sort_values("upa_km2").drop_duplicates(["row", "col"], keep="last")
    g_upa = np.full((ny, nx), np.nan, "float32")
    g_wth = np.full((ny, nx), np.nan, "float32")
    g_dep = np.full((ny, nx), np.nan, "float32")
    g_upa[best.row, best.col] = best.upa_km2
    g_wth[best.row, best.col] = best.width_m
    g_dep[best.row, best.col] = best.depth_m

    # rivers entering and leaving the active area
    fl = np.flatnonzero(river & (down >= 0))
    ent = fl[~active[fl] & active[down[fl]]]
    entries = np.unique(down[ent])
    leave = np.flatnonzero(river & active & ((down < 0) | ~active[np.maximum(down, 0)]))
    heads = np.flatnonzero(river & active & (ndon == 0))
    ends = []
    for kind, pixels in (("entry", entries), ("exit", leave)):
        for p in pixels:
            ends.append({"kind": kind, "upa_km2": round(float(upa[p]), 1), "lon": round(float(lon[p]), 5),
                         "lat": round(float(lat[p]), 5), "row": int(pr[p]), "col": int(pc[p]),
                         "bankfull_width_m": round(float(width[p]), 1), "bankfull_depth_m": round(float(depth[p]), 2),
                         "merit_pixel": int(p)})
    ends = pd.DataFrame(ends).sort_values(["kind", "upa_km2"], ascending=[True, False]).reset_index(drop=True)
    log(f"rivers: {len(reach_gdf)} reaches, {len(best)} river cells on the grid (streams of {thr:g} km2 and more); "
        f"{len(entries)} rivers enter the active area, {len(leave)} leave it")
    return {"reaches": reach_gdf, "cells": cells, "best": best, "upa": g_upa, "width": g_wth, "depth": g_dep, "ends": ends,
            "fit": fit, "heads_inside": int(len(heads)), "heads": heads, "down_all": down_all, "down": down, "ndon": ndon,
            "river": river, "active_px": active, "paths": {k: np.asarray(p) for k, p in enumerate(reaches)},
            "lon": lon, "lat": lat, "X": X, "Y": Y, "pr": pr, "pc": pc, "shape": (H, W), "thr": thr, "upa_px": upa}


def place_gauges(g, M, R, mx0, my0, radius_m=1000.0):
    """Put each gauge on the MERIT stream whose upstream area best matches the USGS drainage area."""
    H, W = R["shape"]
    upa = M["upa"]
    out = []
    for r in g.itertuples():
        row, col = int((my0 - r.lat) / MERIT_STEP), int((r.lon - mx0) / MERIT_STEP)
        rec = {"site": r.site, "name": r.name, "drainage_km2": r.drainage_km2}
        if not (0 <= row < H and 0 <= col < W):
            out.append({**rec, "placed": False, "note": "outside the MERIT window"})
            continue
        dy_m, dx_m = MERIT_STEP * 110574.0, MERIT_STEP * 111320.0 * math.cos(math.radians(r.lat))
        n = int(math.ceil(radius_m / dx_m)) + 1
        r0, r1, c0, c1 = max(0, row - n), min(H, row + n + 1), max(0, col - n), min(W, col + n + 1)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        u = upa[r0:r1, c0:c1]
        py, px = my0 - (rr + 0.5) * MERIT_STEP, mx0 + (cc + 0.5) * MERIT_STEP
        dist = np.hypot((px - r.lon) / MERIT_STEP * dx_m, (py - r.lat) / MERIT_STEP * dy_m)
        ok = np.isfinite(u) & (dist <= radius_m)
        D = r.drainage_km2
        if pd.notna(D) and D > 0:
            ratio = u / D
            ok &= (ratio >= 0.5) & (ratio <= 2.0)
            score = np.abs(np.log(np.where(ok, ratio, 1))) + 0.5 * dist / 1000
        else:
            ok &= np.nan_to_num(u, nan=0) >= R["thr"]
            score = dist / 1000
        if not ok.any():
            out.append({**rec, "placed": False, "note": "no stream with a matching upstream area within 1 km"})
            continue
        i = np.argmin(np.where(ok, score, np.inf))
        p = int(rr.ravel()[i] * W + cc.ravel()[i])
        out.append({**rec, "placed": True, "merit_upa_km2": round(float(u.ravel()[i]), 1),
                    "area_ratio": round(float(u.ravel()[i] / D), 3) if pd.notna(D) and D > 0 else np.nan,
                    "moved_m": round(float(dist.ravel()[i])), "on_river": bool(R["river"][p]),
                    "row": int(R["pr"][p]), "col": int(R["pc"][p]), "in_active_area": bool(R["active_px"][p]),
                    "merit_pixel": p, "note": ""})
    return pd.DataFrame(out)


def _flow_path(R, p, max_steps=20000):
    """{pixel: km along the flow path} from pixel p downstream to the edge of the MERIT window."""
    W, lat, down = R["shape"][1], R["lat"], R["down_all"]
    out, d = {}, 0.0
    for _ in range(max_steps):
        out[p] = d
        q = down[p]
        if q < 0 or q in out:
            break
        d += _step_km(p, int(q), W, lat)
        p = int(q)
    return out


def link_gauges_to_ends(R, gp):
    """For each river entry and exit: the nearest gauge upstream and downstream on the same stream."""
    placed = gp[gp.placed]
    gpath = {r.site: _flow_path(R, int(r.merit_pixel)) for r in placed.itertuples()}
    gpix = {r.site: int(r.merit_pixel) for r in placed.itertuples()}
    ends = R["ends"].copy()
    cols = {"gauge_upstream": [], "km_from_upstream_gauge": [], "gauge_downstream": [], "km_to_downstream_gauge": []}
    for e in ends.itertuples():
        up = [(s, path[e.merit_pixel]) for s, path in gpath.items() if e.merit_pixel in path]
        epath = _flow_path(R, int(e.merit_pixel))
        dn = [(s, epath[p]) for s, p in gpix.items() if p in epath and epath[p] > 0]
        for key, cand in (("upstream", up), ("downstream", dn)):
            s, km = min(cand, key=lambda t: t[1]) if cand else (None, np.nan)
            cols[f"gauge_{key}"].append(s)
            cols["km_from_upstream_gauge" if key == "upstream" else "km_to_downstream_gauge"].append(round(km, 1))
    for k, v in cols.items():
        ends[k] = v
    return ends


# ---------------------------------------------------------------- stage
def run(cfg, dom, log=print, refresh=False):
    crs, x0, y0, res, nx, ny = _grid(dom)
    wd = cfg["workdir"]
    raw, grid, riv = wd / "raw", wd / "grid", wd / "rivers"
    for p in (raw, grid, riv):
        p.mkdir(parents=True, exist_ok=True)
    T = from_origin(x0, y0, res, res)

    # active area: cells whose centre lies within the outline plus grid_buffer_m (river loops added below)
    o = dom["outline"].to_crs(crs)
    act = o.buffer(float(cfg["grid_buffer_m"])).union_all()
    mask = features.rasterize([(act, 1)], out_shape=(ny, nx), transform=T, fill=0, dtype="uint8")

    dem = get_dem(cfg, dom, raw, log, refresh)
    write_tif(grid / "dem.tif", {"elevation_mean_m": dem["mean"]}, crs, T, nodata=np.nan)
    write_tif(grid / "dem_min.tif", {"elevation_min_m": dem["min"]}, crs, T, nodata=np.nan)
    log(f"dem: averaged {dem['k']} x {dem['k']} fine cells into each {res:g} m cell -> grid/dem.tif, grid/dem_min.tif")

    lc = get_landcover(cfg, dom, raw, log, refresh)
    write_tif(grid / "landcover.tif", {f"nlcd_majority_{lc['info']['landcover_year']}": lc["major"]}, crs, T, nodata=0)
    write_tif(grid / "manning_n.tif", {"manning_n": lc["manning"]}, crs, T, nodata=np.nan)
    write_tif(grid / "impervious_pct.tif", {"impervious_pct": lc["impervious"]}, crs, T, nodata=np.nan)
    write_tif(grid / "water_frac.tif", {"open_water_fraction": lc["water_frac"]}, crs, T, nodata=np.nan)
    pd.DataFrame([{"nlcd_class": c, "name": NLCD_NAMES.get(c, "?"), "manning_n": v} for c, v in sorted(lc["table"].items())]
                 ).to_csv(grid / "manning_table.csv", index=False)
    log("land cover: majority class, Manning's n (mean of the 30 m cells), impervious % and open-water fraction -> grid/")

    M, mx0, my0 = get_merit(cfg, dom, raw, log, refresh)
    n0 = int(mask.sum())
    mask, loops = close_river_loops(cfg, dom, M, mx0, my0, mask, log)
    if loops:
        log(f"active area: {len(loops)} river stretches leave it and come back within {cfg['close_loops_km']:g} km; "
            f"added with a {cfg['grid_buffer_m']:g} m corridor ({(int(mask.sum()) - n0) * res * res / 1e6:.1f} km2 more)")
    write_tif(grid / "mask.tif", {"active": mask}, crs, T, nodata=None)
    mask_outline(mask, T, crs).to_frame("geometry").to_file(grid / "active_area.geojson", driver="GeoJSON")
    pd.DataFrame(loops, columns=["leaves_lon", "leaves_lat", "upa_km2", "outside_km"]).to_csv(riv / "loops_closed.csv", index=False)
    R = build_rivers(cfg, dom, M, mx0, my0, mask, dem["min"], log)
    write_tif(grid / "river_upa_km2.tif", {"upstream_area_km2": R["upa"]}, crs, T, nodata=np.nan)
    write_tif(grid / "river_width_m.tif", {"bankfull_width_m": R["width"]}, crs, T, nodata=np.nan)
    write_tif(grid / "river_depth_m.tif", {"bankfull_depth_m": R["depth"]}, crs, T, nodata=np.nan)
    log(f"rivers: bankfull width and depth from the {R['fit']['region']} curve of Bieger et al. (2015) "
        f"-> grid/river_upa_km2.tif, river_width_m.tif, river_depth_m.tif")
    R["reaches"].to_file(riv / "reaches.gpkg", driver="GPKG")
    R["cells"].drop(columns="merit_pixel").to_csv(riv / "river_cells.csv", index=False)

    gfile = wd / "gauges" / "gauges.csv"
    if gfile.exists():
        g = pd.read_csv(gfile, dtype={"site": str, "huc12": str})
        gp = place_gauges(g, M, R, mx0, my0)
        R["ends"] = link_gauges_to_ends(R, gp)
        gp.drop(columns="merit_pixel").to_csv(riv / "gauges_on_rivers.csv", index=False)
        log(f"rivers: {int(gp.placed.sum())} of {len(gp)} gauges placed on a MERIT stream -> rivers/gauges_on_rivers.csv")
    else:
        g = gp = None
        log("rivers: no gauges/gauges.csv yet (run the gauges stage first); gauges not placed on the rivers")
    R["ends"].drop(columns="merit_pixel").to_csv(riv / "entries_exits.csv", index=False)
    return {"mask": mask, "dem": dem, "lc": lc, "M": M, "mx0": mx0, "my0": my0, "R": R, "gauges": g, "gp": gp,
            "transform": T, "sources": _sources(raw), "loops": loops}
