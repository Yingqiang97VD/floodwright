"""Checks on the raster stage: DEM, land cover, rivers, and how the gauges sit on them."""
import math
import warnings

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

from .gauge_checks import C_DAILY, C_IV, INK, INK2, RULE, SURF
from .rasters import MERIT_STEP, NLCD_NAMES, _grid, mask_outline

NLCD_COLORS = {11: "#466b9f", 12: "#d1def8", 21: "#dec5c5", 22: "#d99282", 23: "#eb0000", 24: "#ab0000", 31: "#b3ac9f",
               41: "#68ab5f", 42: "#1c5f2c", 43: "#b5c58f", 51: "#af963c", 52: "#ccb879", 71: "#dfdfc2", 72: "#d1d182",
               81: "#dcd939", 82: "#ab6c28", 90: "#b8d9eb", 95: "#6c9fb8"}   # the official NLCD legend colours


def _stats(d):
    d = d[np.isfinite(d)]
    return {"n": int(d.size), "bias": float(d.mean()), "rmse": float(np.sqrt((d ** 2).mean())),
            "mae": float(np.abs(d).mean()), "p05": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95))}


def _shift_test(a, b, keep, s=2):
    """Spread (std) of a - b when a is moved by up to s cells; the smallest should be at no shift."""
    out = {}
    ny, nx = a.shape
    B, K = b[s:ny - s, s:nx - s], keep[s:ny - s, s:nx - s]
    for dr in range(-s, s + 1):
        for dc in range(-s, s + 1):
            A = a[s + dr:ny - s + dr, s + dc:nx - s + dc]
            d = (A - B)[K]
            d = d[np.isfinite(d)]
            out[(dr, dc)] = float(d.std())
    return out


def analyse(cfg, dom, o):
    crs, x0, y0, res, nx, ny = _grid(dom)
    mask = o["mask"] == 1
    dem, lc, R, M = o["dem"], o["lc"], o["R"], o["M"]
    notes, facts, tables = [], {}, {}
    n_act = int(mask.sum())
    facts["grid"] = f"{nx} x {ny} cells of {res:g} m ({crs}); active area {n_act:,} cells = {n_act * res * res / 1e6:,.0f} km2"

    # ---------------- DEM
    miss = int((np.isnan(dem["mean"]) & mask).sum())
    part = int(((dem["fine_missing"] > 0) & mask).sum())
    if miss:
        notes.append(("FAIL" if miss > 0.001 * n_act else "WARN", "DEM has no value in active cells", "dem", f"{miss} cells"))
    if part:
        notes.append(("INFO", "active cells averaged from an incomplete set of 10 m cells", "dem", f"{part} cells"))
    v = dem["mean"][mask]
    facts["dem_range"] = f"{np.nanmin(v):.1f} to {np.nanmax(v):.1f} m NAVD88 (mean {np.nanmean(v):.1f} m)"
    if np.nanmin(v) < -10 or np.nanmax(v) > 4500:
        notes.append(("WARN", "DEM values outside the plausible range", "dem", facts["dem_range"]))

    merit = np.full((ny, nx), np.nan, "float32")
    reproject(o["M"]["elv"], merit, src_transform=from_origin(o["mx0"], o["my0"], MERIT_STEP, MERIT_STEP),
              src_crs="EPSG:4326", dst_transform=o["transform"], dst_crs=crs, resampling=Resampling.bilinear,
              src_nodata=np.nan, dst_nodata=np.nan)
    diff = dem["mean"] - merit
    s = _stats(diff[mask])
    facts["dem_vs_merit"] = s
    sh = _shift_test(dem["mean"], merit, mask)
    best = min(sh, key=sh.get)
    facts["dem_vs_merit_shift"] = {"best": best, "std_at_best": sh[best], "std_at_zero": sh[(0, 0)]}
    if best != (0, 0) and sh[best] < 0.95 * sh[(0, 0)]:
        notes.append(("WARN", "DEM matches MERIT better after a shift (georeferencing?)", "dem",
                      f"best shift {best} cells: std {sh[best]:.2f} m vs {sh[(0, 0)]:.2f} m unshifted"))
    if abs(s["bias"]) > 3 or s["rmse"] > 10:
        notes.append(("WARN", "DEM differs much from MERIT Hydro elevation", "dem", f"bias {s['bias']:.2f} m, RMSE {s['rmse']:.2f} m"))

    ref = cfg.get("reference_dem")
    if ref and ref.exists():
        with rasterio.open(ref) as ds:
            r = ds.read(1).astype("float32")
            if ds.nodata is not None:
                r[r == ds.nodata] = np.nan
            r[(r <= -1000) | (r >= 9000)] = np.nan       # common no-data values (-9999 etc.) that are not flagged
            mine = np.full(r.shape, np.nan, "float32")
            reproject(dem["mean"], mine, src_transform=o["transform"], src_crs=crs, dst_transform=ds.transform,
                      dst_crs=ds.crs or "EPSG:4326", resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
        d = mine - r
        keep = np.isfinite(d)
        facts["dem_vs_reference"] = {**_stats(d), "file": ref.name, "cells": r.shape}
        shr = _shift_test(mine, r, keep, s=1)
        facts["dem_vs_reference_shift"] = {"best": min(shr, key=shr.get), "std_at_zero": shr[(0, 0)],
                                           "std_at_best": shr[min(shr, key=shr.get)]}
        if facts["dem_vs_reference"]["rmse"] > 15:
            notes.append(("WARN", "DEM differs much from the reference DEM", "dem", f"RMSE {facts['dem_vs_reference']['rmse']:.1f} m"))

    # gauge levels against the 10 m DEM
    g, gp = o["gauges"], o["gp"]
    lev = []
    if g is not None:
        fine, k = dem["fine"], dem["k"]
        fres = res / k
        to = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        for r in g.itertuples():
            X, Y = to.transform(r.lon, r.lat)
            c, rr = (X - x0) / fres, (y0 - Y) / fres
            if not (0 <= rr < fine.shape[0] and 0 <= c < fine.shape[1]) or pd.isna(r.datum_m):
                continue
            n = int(math.ceil(150 / fres))
            r0, c0 = int(rr), int(c)
            win = fine[max(0, r0 - n):r0 + n + 1, max(0, c0 - n):c0 + n + 1]
            yy, xx = np.mgrid[max(0, r0 - n):r0 + n + 1, max(0, c0 - n):c0 + n + 1][:, :win.shape[0], :win.shape[1]]
            win = np.where(np.hypot(yy - rr, xx - c) * fres <= 150, win, np.nan)
            low = float(np.nanmin(win)) if np.isfinite(win).any() else np.nan
            rec = {"site": r.site, "name": r.name, "datum_m": r.datum_m, "vertical_datum": r.vertical_datum,
                   "dem_lowest_within_150m": round(low, 2)}
            f = cfg["workdir"] / "gauges" / "timeseries" / f"{r.site}_15min.csv"
            if f.exists():
                st = pd.read_csv(f, usecols=lambda col: col in ("time_utc", "stage_m"))
                if "stage_m" in st and st["stage_m"].notna().any():
                    lowstage = float(st["stage_m"].quantile(0.05))
                    rec["low_water_level_m"] = round(r.datum_m + lowstage, 2)
                    rec["dem_minus_low_water_m"] = round(low - rec["low_water_level_m"], 2)
            rec["dem_minus_datum_m"] = round(low - r.datum_m, 2)
            lev.append(rec)
    lev = pd.DataFrame(lev)
    tables["levels"] = lev
    if len(lev):
        if "dem_minus_low_water_m" in lev:
            for r in lev[lev.dem_minus_low_water_m.abs() > 3].itertuples():
                notes.append(("WARN", "lowest DEM near the gauge is more than 3 m from the low-flow water level", r.site,
                              f"DEM {r.dem_lowest_within_150m} m, water {r.low_water_level_m} m (datum + 5th-percentile stage)"))
        for r in lev[lev.dem_minus_datum_m < -2].itertuples():
            notes.append(("WARN", "DEM near the gauge is more than 2 m below the gauge datum", r.site,
                          f"DEM {r.dem_lowest_within_150m} m, datum {r.datum_m} m"))
        nonnavd = lev[lev.vertical_datum.astype(str) != "NAVD88"]
        if len(nonnavd):
            notes.append(("INFO", "gauge datum not in NAVD88 (DEM is NAVD88; level comparison approximate)", ",".join(nonnavd.site),
                          ", ".join(sorted(set(nonnavd.vertical_datum.astype(str))))))

    # ---------------- land cover
    lcf = lc["fine"]
    k = lc["k"]
    fm = np.repeat(np.repeat(mask, k, 0), k, 1)
    ok = (lcf > 0) & (lcf < 250) & fm
    vals, cnt = np.unique(lcf[ok], return_counts=True)
    share = pd.DataFrame({"nlcd_class": vals, "name": [NLCD_NAMES.get(int(c), "?") for c in vals],
                          "share_pct": np.round(100 * cnt / cnt.sum(), 2),
                          "manning_n": [lc["table"].get(int(c), np.nan) for c in vals]})
    tables["landcover"] = share
    if lc["unmapped"]:
        notes.append(("FAIL", "land-cover classes without a Manning's n", "landcover", str(lc["unmapped"])))
    if (~((lcf > 0) & (lcf < 250)) & fm).any():
        notes.append(("WARN", "land cover missing in active cells", "landcover", f"{int((~((lcf > 0) & (lcf < 250)) & fm).sum())} cells of 30 m"))
    off = lc["official"]
    both = ok & (off > 0) & (off < 250)
    same = float((lcf[both] == off[both]).mean())
    same1 = float((lcf[both] // 10 == off[both] // 10).mean())
    facts["landcover_agreement"] = {"years": (lc["info"]["landcover_year"], lc["info"]["official_year"]),
                                    "same_class_pct": round(100 * same, 1), "same_group_pct": round(100 * same1, 1)}
    if same1 < 0.85:
        notes.append(("WARN", "Annual NLCD and the NLCD release disagree in more than 15% of cells (class groups)", "landcover",
                      f"{100 * same1:.1f}% agree"))
    mn = lc["manning"][mask]
    facts["manning"] = f"{np.nanmin(mn):.3f} to {np.nanmax(mn):.3f} (median {np.nanmedian(mn):.3f})"
    facts["impervious"] = f"{np.nanmean(lc['impervious'][mask]):.1f}% of the active area on average"

    # ---------------- rivers
    cells = R["cells"]
    diag = brk = 0
    for _, c in cells.groupby("reach", sort=False):
        dr, dc = np.abs(np.diff(c.row.values)), np.abs(np.diff(c.col.values))
        diag += int(((dr == 1) & (dc == 1)).sum())
        brk += int(((dr + dc) > 2).sum() + (((dr + dc) == 2) & ~((dr == 1) & (dc == 1))).sum())
    facts["river_connectivity"] = {"corner_only_steps": diag, "breaks_where_reach_leaves_grid": brk}
    if diag:
        notes.append(("FAIL", "river cells joined only at a corner (channel flow would stop there)", "rivers", f"{diag} steps"))
    best = R["best"]
    act = best[mask[best.row, best.col]]
    low = dem["min"]
    pad = np.pad(low, 1, constant_values=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nb = np.nanmin(np.stack([pad[1 + dr:1 + dr + ny, 1 + dc:1 + dc + nx] for dr in (-1, 0, 1) for dc in (-1, 0, 1)]), 0)
    ex = low[act.row, act.col] - nb[act.row, act.col]
    big = act.upa_km2.values >= 100
    facts["river_valley"] = {"all_pct": round(100 * float((ex <= 1).mean()), 1), "big_pct": round(100 * float((ex[big] <= 1).mean()), 1),
                             "n_all": int(len(ex)), "n_big": int(big.sum())}
    if (ex <= 1).mean() < 0.7:
        notes.append(("WARN", "many river cells are not at the valley bottom (river lines may be offset)", "rivers",
                      f"{facts['river_valley']['all_pct']}% within 1 m of the lowest neighbour"))
    wide = act[act.width_m >= 60]
    wf = lc["water_frac"][wide.row, wide.col]
    facts["wide_river_water"] = {"cells": int(len(wide)), "median_water_frac": round(float(np.nanmedian(wf)), 2) if len(wide) else np.nan}
    if len(wide) and np.nanmedian(wf) < 0.3:
        notes.append(("WARN", "cells of wide rivers are mostly not open water in NLCD (river lines offset?)", "rivers",
                      f"median open-water fraction {np.nanmedian(wf):.2f}"))
    big_r = act[(act.upa_km2 >= 10000) & act.merit_width_m.notna()]
    facts["width"] = {"fit": R["fit"], "wider_than_cell": int((act.width_m > res).sum()),
                      "median_m": round(float(act.width_m.median()), 1), "max_m": round(float(act.width_m.max()), 1),
                      "depth_median_m": round(float(act.depth_m.median()), 2), "depth_max_m": round(float(act.depth_m.max()), 2),
                      "big_cells": int(len(big_r)),
                      "big_curve_m": round(float(big_r.width_m.median()), 0) if len(big_r) else np.nan,
                      "big_merit_m": round(float(big_r.merit_width_m.median()), 0) if len(big_r) else np.nan}
    if len(big_r) and not 0.5 <= facts["width"]["big_merit_m"] / facts["width"]["big_curve_m"] <= 2:
        notes.append(("WARN", "bankfull-curve width of the largest river differs from MERIT's measured width by more than 2x", "rivers",
                      f"curve {facts['width']['big_curve_m']:.0f} m, MERIT {facts['width']['big_merit_m']:.0f} m"))

    # deep closed pits (quarries, sinkholes): 10 m cells below the water level where the main river leaves
    from scipy import ndimage
    main = R["ends"][R["ends"].kind == "exit"].sort_values("upa_km2").iloc[-1]
    level = float(dem["min"][int(main.row), int(main.col)])
    fine, kf = dem["fine"], dem["k"]
    fmask = np.repeat(np.repeat(mask, kf, 0), kf, 1)
    below = (fine < level - 2) & fmask
    lab, npatch = ndimage.label(below)
    pits = []
    if npatch:
        idx = np.arange(1, npatch + 1)
        size = ndimage.sum(below, lab, idx)
        mins = ndimage.minimum(fine, lab, idx)
        cen = ndimage.center_of_mass(below, lab, idx)
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        fres = res / kf
        for i in np.argsort(size)[::-1]:
            lon, lat = to_ll.transform(x0 + (cen[i][1] + 0.5) * fres, y0 - (cen[i][0] + 0.5) * fres)
            pits.append({"area_km2": round(float(size[i]) * fres * fres / 1e6, 3), "lowest_m": round(float(mins[i]), 1),
                         "depth_below_exit_m": round(level - float(mins[i]), 1), "lon": round(lon, 4), "lat": round(lat, 4)})
    pits = pd.DataFrame(pits)
    tables["pits"] = pits
    facts["pits"] = {"exit_level_m": round(level, 2), "n": int(npatch),
                     "area_km2": round(float(pits.area_km2.sum()), 3) if len(pits) else 0.0}
    if len(pits):
        big = pits[pits.area_km2 >= 0.01]
        notes.append(("INFO", f"closed pits deeper than the main river exit ({level:.1f} m), e.g. quarries", "dem",
                      f"{len(big)} of 1 ha or more; largest {big.area_km2.max() if len(big) else 0:.2f} km2, "
                      f"lowest {pits.lowest_m.min():.1f} m"))
    facts["river_cells"] = {"active": int(len(act)), "reaches": int(len(R["reaches"])), "heads_inside": R["heads_inside"],
                            "length_km_in_grid": round(float(len(best) * res / 1000), 0)}

    ends = R["ends"]
    ent, exi = ends[ends.kind == "entry"], ends[ends.kind == "exit"]
    local = float(exi.upa_km2.sum() - ent.upa_km2.sum())
    area = n_act * res * res / 1e6
    facts["water_balance_area"] = {"exits_km2": float(exi.upa_km2.sum()), "entries_km2": float(ent.upa_km2.sum()),
                                   "local_km2": round(local, 0), "active_km2": round(area, 0)}
    if not 0.6 <= local / area <= 1.3:
        notes.append(("WARN", "area drained inside the active area (exits minus entries) differs from its size", "rivers",
                      f"{local:,.0f} km2 vs {area:,.0f} km2"))
    for e in ent[ent.upa_km2 >= 100].itertuples():
        if not (isinstance(e.gauge_upstream, str) or isinstance(e.gauge_downstream, str)):
            notes.append(("WARN", "river enters without a gauge up- or downstream", "rivers", f"{e.upa_km2:,.0f} km2 at {e.lat}, {e.lon}"))

    if gp is not None:
        ins = gp.copy()
        ins["drainage_km2"] = pd.to_numeric(ins.drainage_km2, errors="coerce")
        tables["placed"] = ins
        small = []
        for r in ins.itertuples():
            if not r.placed:
                if pd.notna(r.drainage_km2) and r.drainage_km2 >= R["thr"]:
                    notes.append(("WARN", "gauge not placed on a stream", r.site, r.note))
                continue
            if not r.in_active_area:
                continue
            if pd.notna(r.drainage_km2) and r.drainage_km2 < R["thr"]:
                small.append(r.site)
            elif pd.notna(r.area_ratio) and not 0.8 <= r.area_ratio <= 1.25:
                notes.append(("WARN", "MERIT upstream area differs from the USGS drainage area by more than 20%", r.site,
                              f"{r.merit_upa_km2} vs {r.drainage_km2} km2"))
        if small:
            notes.append(("INFO", f"gauges in the active area on streams below {R['thr']:g} km2 (no model channel there)",
                          f"{len(small)} gauges", ", ".join(small)))
    return facts, notes, tables, {"merit": merit, "diff": diff}


def report(cfg, dom, o, facts, notes, tables, log=print):
    out = cfg["workdir"] / "checks"
    out.mkdir(exist_ok=True)
    n = {k: sum(1 for x in notes if x[0] == k) for k in ("FAIL", "WARN", "INFO")}
    src = o["sources"]
    f = facts
    dm, wb, rv = f["dem_vs_merit"], f["water_balance_area"], f["river_valley"]
    lines = [f"Raster data check: {cfg['name']}", "",
             f"Grid: {f['grid']}",
             f"DEM: {src['dem']['dataset']} at {src['dem']['cell_m']:g} m, averaged to the grid; {f['dem_range']}",
             f"Land cover: Annual NLCD {src['landcover']['landcover_year']} (impervious {src['landcover']['impervious_year']}), "
             f"compared with NLCD release {src['landcover']['official_year']}",
             f"Rivers: {src['rivers']['dataset']}, streams of {cfg['river_min_area_km2']:g} km2 and more", "",
             f"Result: {n['FAIL']} FAIL, {n['WARN']} WARN, {n['INFO']} INFO", ""]
    short, full = [], []
    for level in ("FAIL", "WARN", "INFO"):
        for kind in dict.fromkeys(x[1] for x in notes if x[0] == level):
            items = [(s, d) for k, kd, s, d in notes if k == level and kd == kind]
            short.append(f"{level:4s} {kind}: {len(items)}")
            full += [short[-1]] + [f"       {s}  {d}".rstrip() for s, d in items]
    body = ["", "Measurements",
            f"  DEM minus MERIT Hydro elevation (active cells): bias {dm['bias']:+.2f} m, RMSE {dm['rmse']:.2f} m, "
            f"5-95% {dm['p05']:+.1f} to {dm['p95']:+.1f} m",
            f"  shift test against MERIT: spread smallest at shift {f['dem_vs_merit_shift']['best']} cells "
            f"({f['dem_vs_merit_shift']['std_at_best']:.2f} m; unshifted {f['dem_vs_merit_shift']['std_at_zero']:.2f} m)"]
    if "dem_vs_reference" in f:
        r = f["dem_vs_reference"]
        body.append(f"  DEM averaged onto {r['file']} ({r['cells'][1]} x {r['cells'][0]}) minus it: bias {r['bias']:+.2f} m, "
                    f"RMSE {r['rmse']:.2f} m; shift test best {f['dem_vs_reference_shift']['best']}")
    a = f["landcover_agreement"]
    body += [f"  land cover {a['years'][0]} vs NLCD release {a['years'][1]}: same class in {a['same_class_pct']}% of 30 m cells, "
             f"same group (first digit) in {a['same_group_pct']}%",
             f"  Manning's n on the grid: {f['manning']}; impervious {f['impervious']}",
             f"  river cells: {f['river_cells']['active']} in the active area, {f['river_cells']['reaches']} reaches, "
             f"{f['river_cells']['heads_inside']} stream heads inside; corner-only joins {f['river_connectivity']['corner_only_steps']}",
             f"  river cells at the valley bottom (lowest 10 m point within 1 m of the lowest neighbour): {rv['all_pct']}% of all, "
             f"{rv['big_pct']}% of those draining 100 km2 or more",
             f"  wide rivers (width 60 m or more, {f['wide_river_water']['cells']} cells): median open-water fraction "
             f"{f['wide_river_water']['median_water_frac']}",
             f"  bankfull channel ({f['width']['fit']['region']}, Bieger et al. 2015: width = {f['width']['fit']['aw']} A^{f['width']['fit']['bw']}, "
             f"depth = {f['width']['fit']['ad']} A^{f['width']['fit']['bd']}): width median {f['width']['median_m']} m, max {f['width']['max_m']} m "
             f"({f['width']['wider_than_cell']} cells wider than one cell); depth median {f['width']['depth_median_m']} m, max {f['width']['depth_max_m']} m",
             f"  largest river (10,000 km2 or more, {f['width']['big_cells']} cells with a MERIT width): curve {f['width']['big_curve_m']} m, "
             f"MERIT measured {f['width']['big_merit_m']} m (median)",
             f"  closed pits below the main river exit level ({f['pits']['exit_level_m']} m): {f['pits']['n']} patches, {f['pits']['area_km2']} km2",
             f"  drainage: rivers leave with {wb['exits_km2']:,.0f} km2 and enter with {wb['entries_km2']:,.0f} km2, so "
             f"{wb['local_km2']:,.0f} km2 drains inside; the active area is {wb['active_km2']:,.0f} km2"]
    ends = o["R"]["ends"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        body += ["", "Rivers entering and leaving the active area (largest first):",
                 ends.drop(columns="merit_pixel").to_string(index=False, na_rep="-")]
        if "placed" in tables:
            p = tables["placed"]
            p = p[p.placed & p.in_active_area.fillna(False).astype(bool)].sort_values("drainage_km2", ascending=False)
            body += ["", "Gauges in the active area placed on the MERIT streams:",
                     p[["site", "name", "drainage_km2", "merit_upa_km2", "area_ratio", "moved_m", "on_river", "row", "col"]]
                     .to_string(index=False, na_rep="-")]
        if len(tables.get("levels", [])):
            body += ["", "Gauge levels against the 10 m DEM (lowest DEM point within 150 m of the gauge):",
                     tables["levels"].to_string(index=False, na_rep="-")]
        body += ["", "Land cover in the active area:", tables["landcover"].to_string(index=False)]
        if len(tables.get("pits", [])):
            body += ["", "Largest closed pits below the main river exit level:", tables["pits"].head(10).to_string(index=False)]
    (out / "raster_report.txt").write_text("\n".join(lines + full + body), encoding="utf-8")
    log("\n".join(lines + short))
    log(f"checks: full report in {out / 'raster_report.txt'}")
    return n


def figure(cfg, dom, o, facts, tables, extra, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LightSource, LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9})
    crs, x0, y0, res, nx, ny = _grid(dom)
    ext = [x0 / 1000, (x0 + nx * res) / 1000, (y0 - ny * res) / 1000, y0 / 1000]
    mask = o["mask"] == 1
    dem = o["dem"]["mean"]
    R = o["R"]
    outline = dom["outline"].to_crs(crs)
    act_line = mask_outline(o["mask"], o["transform"], crs)

    fig = plt.figure(figsize=(17.5, 13.2), facecolor=SURF)
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42, left=0.045, right=0.965, top=0.94, bottom=0.05)

    def mapax(i, title):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ax.set_facecolor(SURF)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        return ax

    def lines(ax, lw=0.9):
        for gdf, c, w, ls in ((outline, INK2, 0.9, "-"), (act_line, "#9a9992", 0.7, "--")):
            for geom in gdf.boundary.explode(index_parts=False):
                xs, ys = geom.xy
                ax.plot(np.asarray(xs) / 1000, np.asarray(ys) / 1000, color=c, lw=w, ls=ls)

    # (a) DEM + rivers + gauges
    ax = mapax(0, "Elevation (3DEP, m NAVD88) with MERIT rivers")
    ls = LightSource(azdeg=315, altdeg=45)
    dfill = np.where(np.isfinite(dem), dem, np.nanmin(dem))
    elev_cmap = LinearSegmentedColormap.from_list("elev", ["#f3efe6", "#d9c9a3", "#a88a55", "#6b5232"])
    vmin, vmax = np.nanpercentile(dem[mask], [1, 99])
    rgb = ls.shade(dfill, cmap=elev_cmap, vert_exag=6, blend_mode="soft", vmin=vmin, vmax=vmax, dx=res, dy=res)
    ax.imshow(rgb, extent=ext, interpolation="nearest")
    sm = plt.cm.ScalarMappable(cmap=elev_cmap, norm=plt.Normalize(vmin, vmax))
    fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.01).ax.tick_params(labelsize=7)
    rch = R["reaches"]
    lw = 0.4 + 1.3 * np.clip(np.log10(rch.upa_end_km2.values / R["thr"]) / 3, 0, 1)
    for geom, w in zip(rch.geometry, lw):
        xs, ys = geom.xy
        ax.plot(np.asarray(xs) / 1000, np.asarray(ys) / 1000, color=C_IV, lw=w, solid_capstyle="round")
    lines(ax)
    gp = tables.get("placed")
    if gp is not None:
        to = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        g = o["gauges"].set_index("site")
        pl = gp[gp.placed]
        X, Y = to.transform(g.loc[pl.site, "lon"].values, g.loc[pl.site, "lat"].values)
        ax.scatter(X / 1000, Y / 1000, s=14, color=INK, edgecolor="white", lw=0.6, zorder=6)
    ends = R["ends"]
    for kind, mk, col in (("entry", "v", C_DAILY), ("exit", "^", INK2)):
        e = ends[(ends.kind == kind) & (ends.upa_km2 >= 100)]
        ax.scatter((x0 + (e.col + 0.5) * res) / 1000, (y0 - (e.row + 0.5) * res) / 1000, marker=mk, s=60, color=col,
                   edgecolor="white", lw=0.8, zorder=7)
    ax.legend(handles=[Line2D([], [], color=C_IV, lw=1.4, label=f"River (≥ {R['thr']:g} km², wider = larger)"),
                       Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=5, label="USGS gauge (placed)"),
                       Line2D([], [], marker="v", ls="", mfc=C_DAILY, mec="white", ms=8, label="River enters (≥ 100 km²)"),
                       Line2D([], [], marker="^", ls="", mfc=INK2, mec="white", ms=8, label="River leaves (≥ 100 km²)"),
                       Line2D([], [], color=INK2, lw=0.9, label="Study outline"),
                       Line2D([], [], color="#9a9992", lw=0.7, ls="--", label="Active area (outline + buffer + river loops)")],
              loc="upper left", bbox_to_anchor=(0, -0.07), ncol=2, fontsize=7.2, frameon=False)
    ax.set_ylabel("UTM northing (km)")

    # (b) land cover
    ax = mapax(1, f"Land cover (Annual NLCD {o['sources']['landcover']['landcover_year']}), majority per cell")
    present = [int(c) for c in tables["landcover"].nlcd_class]
    cmap = ListedColormap([NLCD_COLORS.get(c, "#cccccc") for c in present])
    idx = np.full(o["lc"]["major"].shape, np.nan)
    for i, c in enumerate(present):
        idx[o["lc"]["major"] == c] = i
    ax.imshow(np.where(mask, idx, np.nan), extent=ext, cmap=cmap, norm=BoundaryNorm(np.arange(len(present) + 1) - 0.5, len(present)),
              interpolation="nearest")
    lines(ax)
    sh = tables["landcover"].set_index("nlcd_class").share_pct
    ax.legend(handles=[Patch(color=NLCD_COLORS.get(c, "#ccc"), label=f"{c} {NLCD_NAMES.get(c, '?')} ({sh[c]:.0f}%)") for c in present],
              loc="upper left", bbox_to_anchor=(0, -0.07), fontsize=6.6, frameon=False, ncol=3, columnspacing=0.8,
              handlelength=1.2)

    # (c) Manning's n
    ax = mapax(2, "Manning's n (mean of 30 m cells, HEC-RAS NLCD table)")
    seq = LinearSegmentedColormap.from_list("seq", ["#eef4fb", "#9cc3ea", "#2a78d6", "#0d3c78"])
    im = ax.imshow(np.where(mask, o["lc"]["manning"], np.nan), extent=ext, cmap=seq, vmin=0.03, vmax=0.16, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01, format="%.2f")
    cb.ax.tick_params(labelsize=7)
    lines(ax)

    # (d) DEM minus MERIT
    ax = mapax(3, "3DEP DEM minus MERIT Hydro elevation (m)")
    div = LinearSegmentedColormap.from_list("div", ["#1f5fae", "#8fb4e3", "#e4e3de", "#f2a27d", "#b8441a"])
    im = ax.imshow(np.where(mask, extra["diff"], np.nan), extent=ext, cmap=div, vmin=-10, vmax=10, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01, extend="both").ax.tick_params(labelsize=7)
    lines(ax)
    dm = facts["dem_vs_merit"]
    ax.text(0.02, 0.02, f"bias {dm['bias']:+.2f} m, RMSE {dm['rmse']:.2f} m\nbest shift {facts['dem_vs_merit_shift']['best']} cells",
            transform=ax.transAxes, fontsize=7.5, va="bottom", bbox=dict(facecolor=SURF, edgecolor=RULE, boxstyle="round,pad=0.3"))
    ax.set_xlabel("UTM easting (km)"); ax.set_ylabel("UTM northing (km)")

    # (e) drainage areas
    ax = fig.add_subplot(gs[1, 1])
    ax.set_facecolor(SURF)
    if gp is not None:
        p = gp[gp.placed & gp.drainage_km2.notna()]
        inside = p.in_active_area.fillna(False).astype(bool)
        lim = [max(1, p[["drainage_km2", "merit_upa_km2"]].min().min() * 0.6), p[["drainage_km2", "merit_upa_km2"]].max().max() * 1.6]
        ax.fill_between(lim, [lim[0] * 0.8, lim[1] * 0.8], [lim[0] * 1.25, lim[1] * 1.25], color="#eeede8", lw=0, label="±20 to 25%")
        ax.plot(lim, lim, color="#9a9992", lw=0.9, label="1 : 1")
        ax.scatter(p.drainage_km2[~inside], p.merit_upa_km2[~inside], s=18, color="#b9b8b1", edgecolor="white", lw=0.5, label="outside active area")
        ax.scatter(p.drainage_km2[inside], p.merit_upa_km2[inside], s=26, color=C_IV, edgecolor="white", lw=0.6, label="in active area")
        bad = p[inside & ((p.area_ratio < 0.8) | (p.area_ratio > 1.25))]
        for r in bad.itertuples():
            ax.annotate(r.site, (r.drainage_km2, r.merit_upa_km2), xytext=(4, -3), textcoords="offset points", fontsize=6.5)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_xlabel("USGS drainage area (km²)"); ax.set_ylabel("MERIT upstream area at the placed gauge (km²)")
    ax.set_title("Gauges placed on the rivers: drainage areas", loc="left", fontweight="bold")
    ax.grid(color=RULE, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)

    # (f) levels
    ax = fig.add_subplot(gs[1, 2])
    ax.set_facecolor(SURF)
    lev = tables.get("levels")
    if lev is not None and len(lev) and "dem_minus_low_water_m" in lev:
        L = lev[lev.dem_minus_low_water_m.notna()].sort_values("dem_minus_low_water_m")
        y = np.arange(len(L))
        ax.axvspan(-3, 3, color="#eeede8", lw=0)
        ax.axvline(0, color="#9a9992", lw=0.9)
        ax.scatter(L.dem_minus_low_water_m, y, s=26, color=C_IV, edgecolor="white", lw=0.6, zorder=3)
        ax.set_yticks(y, [str(n).title().replace(", Tn", "").replace(" River", " R")[:26] for n in L.name], fontsize=6.6)
        ax.set_xlim(-4, 4)
        ax.set_xlabel("Lowest DEM within 150 m minus low-flow water level (m)")
    ax.set_title("Gauge low-flow water level vs DEM", loc="left", fontweight="bold")
    ax.grid(axis="x", color=RULE, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Raster inputs for {cfg['name']} on the {res:g} m grid", x=0.04, ha="left", fontsize=12, fontweight="bold")
    p = cfg["workdir"] / "checks" / "raster_overview.png"
    fig.savefig(p, dpi=125, facecolor=SURF)
    plt.close(fig)
    log(f"checks: figure saved to {p}")
    return p


def run(cfg, dom, o, log=print):
    facts, notes, tables, extra = analyse(cfg, dom, o)
    n = report(cfg, dom, o, facts, notes, tables, log)
    figure(cfg, dom, o, facts, tables, extra, log)
    return n
