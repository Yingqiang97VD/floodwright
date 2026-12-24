"""maps stage: every finished scenario exported under one naming scheme, in <workdir>/maps/.

Scenario names: event_fluvial, event_pluvial, event_combined, T<years>_fluvial, T<years>_pluvial, T<years>_combined.
  <scenario>_depth_max.tif   highest water depth above the ground (above the bank on river cells), m (GeoTIFF)
  <scenario>_map.png         static map: whole model and the most flooded square (the same square for every scenario)
  <scenario>_depth.nc        depth through time (NetCDF, CF conventions: time, y, x; int16 in mm), with depth_max
  <scenario>_animation.gif   the run's animation (copied from its results folder)
  index.csv                  one row per scenario: what it is, flooded areas and the files
A T-year combined map is the larger depth of the T-year fluvial and pluvial maps at each cell (its GeoTIFF has a
second band: 1 where the river flood is the deeper, 2 where the rain is). It is not a joint T-year probability, and
has no time series. The event combined scenario is its own run (rain plus the inflows from outside the model).
"""
import json
import re
import shutil

import numpy as np
import pandas as pd

from . import config
from .results import DEPTH_BOUNDS, DEPTH_COLORS, INK, INK2, SURF, _hillshade, _outline, _style, _zoom_box, read_asc


def scenarios(cfg):
    """Finished runs in the workdir: [(scenario name, return period or None, kind, model folder)]."""
    out = []
    for d in sorted(cfg["workdir"].glob("model*")):
        m = re.fullmatch(r"model(?:_T([\d.]+))?(?:_(pluvial|combined))?", d.name)
        if not m or not (d / "model.json").exists() or not (d / "results" / f"{cfg['name']}.mxe").exists():
            continue
        T = float(m.group(1)) if m.group(1) else None
        kind = m.group(2) or "fluvial"
        out.append((config.scenario_name(T, kind), T, kind, d))
    return sorted(out, key=lambda x: (x[1] or 0, config.KINDS.index(x[2])))


def depth_max(d, name):
    dem = read_asc(d / "dem.asc")
    mxe = read_asc(d / "results" / f"{name}.mxe")
    act = np.isfinite(dem)
    fd = np.where(act, np.clip(np.nan_to_num(mxe - dem, nan=0.0), 0, None), np.nan)
    return fd, dem, act


def write_geotiff(path, bands, meta, nodata=np.nan):
    from .rasters import write_tif
    from rasterio.transform import from_origin
    g = meta["grid"]
    write_tif(path, bands, g["crs"], from_origin(g["x_min"], g["y_max"], g["resolution_m"], g["resolution_m"]), nodata=nodata)


def write_netcdf(path, t_s, frames, fd, meta, title):
    """Depth through time as CF NetCDF (int16 mm, zlib), plus the highest depth."""
    import netCDF4
    from pyproj import CRS
    g = meta["grid"]
    res, nx, ny = g["resolution_m"], g["nx"], g["ny"]
    x = g["x_min"] + (np.arange(nx) + 0.5) * res
    y = g["y_max"] - (np.arange(ny) + 0.5) * res
    t0 = pd.Timestamp(meta["t0_utc"])
    crs = CRS.from_user_input(g["crs"])
    with netCDF4.Dataset(path, "w") as nc:
        nc.Conventions, nc.title, nc.source = "CF-1.8", title, "LISFLOOD-FP (subgrid channels) run by floodwright"
        nc.history = f"written {pd.Timestamp.now():%Y-%m-%d %H:%M}"
        nc.createDimension("time", len(t_s)); nc.createDimension("y", ny); nc.createDimension("x", nx)
        vt = nc.createVariable("time", "f8", ("time",))
        vt.units = f"seconds since {t0:%Y-%m-%d %H:%M:%S}"
        vt.standard_name, vt.calendar = "time", "standard"
        vt[:] = t_s
        vx = nc.createVariable("x", "f8", ("x",)); vx[:] = x
        vx.standard_name, vx.units, vx.long_name = "projection_x_coordinate", "m", "easting of the cell centre"
        vy = nc.createVariable("y", "f8", ("y",)); vy[:] = y
        vy.standard_name, vy.units, vy.long_name = "projection_y_coordinate", "m", "northing of the cell centre"
        cr = nc.createVariable("spatial_ref", "i4")
        for k, v in crs.to_cf().items():
            setattr(cr, k, v)
        cr.spatial_ref = crs.to_wkt()
        cr.GeoTransform = f"{g['x_min']} {res} 0 {g['y_max']} 0 {-res}"
        vd = nc.createVariable("depth", "i2", ("time", "y", "x"), zlib=True, complevel=4, fill_value=-1,
                               chunksizes=(1, min(ny, 512), min(nx, 512)))
        vd.scale_factor, vd.add_offset = 0.001, 0.0
        vd.units, vd.long_name = "m", "water depth above the ground (above the bank on river cells)"
        vd.grid_mapping = "spatial_ref"
        act = np.isfinite(fd)
        for i, f in enumerate(frames):
            a = np.clip(np.nan_to_num(np.asarray(f, dtype="float32")), 0, 32.0)
            vd[i] = np.ma.masked_array(a, ~act)
        vm = nc.createVariable("depth_max", "i2", ("y", "x"), zlib=True, complevel=4, fill_value=-1)
        vm.scale_factor, vm.add_offset = 0.001, 0.0
        vm.units, vm.long_name, vm.grid_mapping = "m", "highest water depth of the run", "spatial_ref"
        vm[:] = np.ma.masked_array(np.clip(np.nan_to_num(fd), 0, 32.0), ~act)


def _frames(d):
    """Depth snapshots of a run: from animation_frames.npz, else from the .wdfp files."""
    f = d / "results" / "animation_frames.npz"
    if f.exists():
        z = np.load(f)
        return z["t"], z["fp"]
    meta = json.loads((d / "model.json").read_text())
    step = float(meta.get("snapshot_interval_s") or 43200)
    snaps = sorted((d / "results").glob(f"{meta['name']}-[0-9][0-9][0-9][0-9].wdfp"))
    if not snaps:
        return None, None
    t = np.array([int(p.stem.split("-")[-1]) for p in snaps]) * step
    return t, [np.nan_to_num(read_asc(p)) for p in snaps]


def map_png(cfg, path, fd, dem, act, chan, title, zoom, side, dx, x0, y0, outline, source=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    _style(plt)
    ny, nx = dem.shape
    ext = [x0 / 1000, (x0 + nx * dx) / 1000, (y0 - ny * dx) / 1000, y0 / 1000]
    rgb = _hillshade(dem, act, dx)
    cmap, norm = ListedColormap(DEPTH_COLORS), BoundaryNorm(DEPTH_BOUNDS, len(DEPTH_COLORS))
    fig, axs = plt.subplots(1, 2, figsize=(17, 8.6), facecolor=SURF, gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.08))
    wet = np.nan_to_num(fd) > 0.1
    for ax, box in zip(axs, (None, zoom)):
        ax.set_facecolor(SURF)
        ax.imshow(rgb, extent=ext, interpolation="nearest")
        ax.imshow(np.where(chan & ~wet, 1.0, np.nan), extent=ext, interpolation="nearest", cmap=ListedColormap([INK2]), alpha=0.55)
        im = ax.imshow(np.where(wet, fd, np.nan), extent=ext, interpolation="nearest", cmap=cmap, norm=norm)
        if source is not None and box is not None:        # combined: hatch where the rain gives the deeper water
            ax.contourf(np.where(wet & (source == 2), 1.0, np.nan), levels=[0.5, 1.5], extent=ext, origin="upper",
                        colors="none", hatches=["////"])
        if outline is not None:
            for geom in outline.boundary.explode(index_parts=False):
                xs, ys = geom.xy
                ax.plot(np.asarray(xs) / 1000, np.asarray(ys) / 1000, color=INK, lw=0.8, ls="--")
        if box is None:
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.add_patch(plt.Rectangle((zoom[0], zoom[2]), side, side, fill=False, ec=INK, lw=1.0))
            ax.set_title("Highest water depth, whole model", loc="left", fontweight="bold")
            ax.set_ylabel("Northing (km)")
        else:
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
            ax.set_title(f"Zoom: {side:g} km square (the same in every map)", loc="left", fontweight="bold")
        ax.set_aspect("equal"); ax.tick_params(labelsize=7); ax.set_xlabel("Easting (km)")
    cb = fig.colorbar(im, cax=fig.add_axes([0.06, 0.055, 0.36, 0.018]), orientation="horizontal", ticks=DEPTH_BOUNDS[:-1])
    cb.set_label("Depth above the ground (above the bank on river cells), m"); cb.outline.set_visible(False)
    hs = [Line2D([], [], color=INK2, lw=2, alpha=0.55, label="River channel, in bank"),
          Line2D([], [], color=INK, lw=0.8, ls="--", label="Study outline")]
    if source is not None:
        hs.append(Patch(facecolor="white", edgecolor=INK2, hatch="////", label="Rain gives the deeper water (zoom)"))
    fig.legend(handles=hs, loc="lower right", bbox_to_anchor=(0.98, 0.035), ncol=3, frameon=False, fontsize=8)
    cell_km2 = dx * dx / 1e6
    fig.suptitle(f"{title}: {wet.sum() * cell_km2:,.0f} km² deeper than 0.1 m", x=0.04, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.17)
    fig.savefig(path, dpi=110, facecolor=SURF)
    plt.close(fig)


def _title(cfg, T, kind, meta):
    sc = cfg["scenario"]
    what = {"fluvial": "river flood", "pluvial": "rain only (pluvial)", "combined": "rain and rivers (combined)"}[kind]
    if T is None:
        return f"{cfg['name']}, event {sc['start']} to {sc['end']}, {what}"
    if kind == "pluvial":
        D = (meta.get("rain") or {}).get("storm_duration_h", cfg["pluvial"]["storm_duration_h"])
        return f"{cfg['name']}, {T:g}-year {what}, {D}-h storm"
    if kind == "combined":
        return f"{cfg['name']}, {T:g}-year, larger of the river flood and the rain-only depth"
    return f"{cfg['name']}, {T:g}-year {what}"


def run(cfg, log=print, only=None):
    """Export every finished scenario (or the names in `only`) into <workdir>/maps/."""
    out = cfg["workdir"] / "maps"
    out.mkdir(exist_ok=True)
    S = scenarios(cfg)
    if not S:
        raise SystemExit("maps: no finished run found (model*/results/<name>.mxe)")
    name = cfg["name"]
    base = next((s for s in S if s[0] == "event_fluvial"), S[0])
    fd0, dem0, act0 = depth_max(base[3], name)
    meta0 = json.loads((base[3] / "model.json").read_text())
    g = meta0["grid"]
    dx, x0, y0 = g["resolution_m"], g["x_min"], g["y_max"]
    chan = np.nan_to_num(read_asc(base[3] / "width.asc")) > 0
    outline = _outline(cfg, g["crs"])
    inside = act0
    if outline is not None:
        from rasterio.features import geometry_mask
        from rasterio.transform import from_origin
        inside = ~geometry_mask(outline.geometry, out_shape=dem0.shape, transform=from_origin(x0, y0, dx, dx))
    ny, nx = dem0.shape
    side = cfg.get("results_zoom_km") or max(15.0, round(min(nx, ny) * dx / 1000 / 3))
    zoom = _zoom_box(np.nan_to_num(fd0), inside, dx, x0, y0, side)
    try:
        import rasterio
        with rasterio.open(cfg["workdir"] / "grid" / "water_frac.tif") as src:
            wf = np.nan_to_num(src.read(1).astype(float))
    except Exception:  # noqa: BLE001
        wf = np.zeros(dem0.shape)
    land = ~chan & (wf < 0.5)
    cell_km2 = dx * dx / 1e6
    rows, depth = [], {}

    def record(scen, T, kind, fd, files, note=""):
        w = np.nan_to_num(fd) > 0.1
        rows.append({"scenario": scen, "return_period": T, "kind": kind, "flooded_km2": round(w.sum() * cell_km2, 1),
                     "flooded_land_km2": round((w & land).sum() * cell_km2, 1),
                     "inside_outline_km2": round((w & inside).sum() * cell_km2, 1),
                     "deepest_m": round(float(np.nanmax(fd)), 2), "files": " ".join(files), "note": note})

    for scen, T, kind, d in S:
        if only and scen not in only:
            continue
        meta = json.loads((d / "model.json").read_text())
        fd, dem, act = depth_max(d, name)
        depth[scen] = fd
        files = []
        f = out / f"{scen}_depth_max.tif"
        write_geotiff(f, {"depth_max_m": fd.astype("float32")}, meta)
        files.append(f.name)
        f = out / f"{scen}_map.png"
        map_png(cfg, f, fd, dem, act, chan, _title(cfg, T, kind, meta), zoom, side, dx, x0, y0, outline)
        files.append(f.name)
        t, frames = _frames(d)
        if t is not None and len(t):
            f = out / f"{scen}_depth.nc"
            write_netcdf(f, t, frames, fd, meta, _title(cfg, T, kind, meta))
            files.append(f.name)
        gif = d / "results" / "flood_animation.gif"
        if gif.exists():
            f = out / f"{scen}_animation.gif"
            shutil.copyfile(gif, f)
            files.append(f.name)
        record(scen, T, kind, fd, files)
        log(f"maps: {scen} -> {', '.join(files)}")

    # T-year combined: the larger of the T-year river flood and rain-only depth
    for T in sorted({s[1] for s in S if s[1] is not None}):
        a, b = config.scenario_name(T, "fluvial"), config.scenario_name(T, "pluvial")
        if a not in depth or b not in depth or (only and config.scenario_name(T, "combined") not in only):
            continue
        fa, fb = np.nan_to_num(depth[a]), np.nan_to_num(depth[b])
        fd = np.where(act0, np.maximum(fa, fb), np.nan)
        src = np.where(act0 & (np.maximum(fa, fb) > 0), np.where(fb > fa, 2, 1), 0).astype("uint8")
        scen = config.scenario_name(T, "combined")
        meta = json.loads((next(s for s in S if s[0] == a)[3] / "model.json").read_text())
        f1 = out / f"{scen}_depth_max.tif"
        write_geotiff(f1, {"depth_max_m": fd.astype("float32"), "deeper_source_1river_2rain": src.astype("float32")}, meta)
        f2 = out / f"{scen}_map.png"
        map_png(cfg, f2, fd, dem0, act0, chan, _title(cfg, T, "combined", meta), zoom, side, dx, x0, y0, outline, source=src)
        w = fd > 0.1
        note = (f"larger of {a} and {b}; rain deeper on {((src == 2) & w).sum() * cell_km2:,.0f} km2, river on "
                f"{((src == 1) & w).sum() * cell_km2:,.0f} km2 (not a joint probability)")
        record(scen, T, "combined", fd, [f1.name, f2.name], note)
        log(f"maps: {scen} -> {f1.name}, {f2.name} ({note})")
    idx = pd.DataFrame(rows)
    old = out / "index.csv"
    if only and old.exists():
        prev = pd.read_csv(old)
        idx = pd.concat([prev[~prev.scenario.isin(idx.scenario)], idx]).sort_values(["return_period", "kind"], na_position="first")
    idx.to_csv(old, index=False)
    log(f"maps: {len(rows)} scenarios -> {out} (index.csv)")
    return idx
