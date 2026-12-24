"""Rain on the grid (pluvial and combined runs): hourly rain, rain frequency, design storms, soil infiltration.

Rain       NLDAS-2 hourly precipitation (NASA/NLDAS/FORA0125_H002, 1/8 degree, 1979 to now) from Earth Engine,
           every NLDAS cell over the active area, kept in raw/nldas_precip_hourly.npz. The model gets one rain
           series for the whole grid (the LISFLOOD-FP build has no rain maps that vary in space): the mean over
           the active area, each NLDAS cell weighted by the part of the active area it covers.
Frequency  for every NLDAS cell and every duration of 1-72 h: annual maxima of the running sums, a GEV fitted by
           L-moments (Hosking 1990) with the shape shared by all cells (regional L-skewness); clock-hour sums
           raised to true maxima with the factors of Weiss (1964) as in NOAA Atlas 14; optionally the 1/8-degree
           cell means raised to point values by inverting the areal reduction of TP-29 (Leclerc and Schaake
           1972 fit). The design depth is the weighted mean of the cells' T-year depths.
Storm      a nested ("alternating block") storm of storm_duration_h hours in 1-hour blocks: every duration
           inside it has its T-year depth, the largest hour in the middle.
Losses     a constant infiltration rate per cell (LISFLOOD-FP infilfile, mm/h), taken away wherever water stands:
           the saturated hydraulic conductivity of Rawls et al. (1983) for the least permeable USDA texture class of
           the top 30 cm (OpenLandMap, 250 m), times the unpaved fraction (Annual NLCD impervious surface), times
           infiltration_factor; plus drain_rate_mm_h on the paved fraction (storm drains; 0 = none). No loss on
           river and open-water cells. There is no initial loss: the soil is taken as wet when the storm starts.
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import earthengine as eeio
from .rasters import _grid, read_tif, write_tif

NLDAS_ID = "NASA/NLDAS/FORA0125_H002"
NLDAS_BAND = "total_precipitation"
NLDAS_STEP, NLDAS_X0, NLDAS_Y0 = 0.125, -125.0, 53.0          # cell edges of the NLDAS grid
SOIL_ID = "OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02"
SOIL_BANDS = ["b0", "b10", "b30"]                               # 0, 10 and 30 cm
# USDA texture classes as coded by OpenLandMap, and saturated hydraulic conductivity (mm/h) from
# Rawls, Brakensiek and Miller (1983), J. Hydraul. Eng. 109(1), 62-70 (silt: the silt loam value)
TEXTURE = {1: ("clay", 0.3), 2: ("silty clay", 0.5), 3: ("sandy clay", 0.6), 4: ("clay loam", 1.0),
           5: ("silty clay loam", 1.0), 6: ("sandy clay loam", 1.5), 7: ("loam", 3.4), 8: ("silt loam", 6.5),
           9: ("sandy loam", 10.9), 10: ("silt", 6.5), 11: ("loamy sand", 29.9), 12: ("sand", 117.8)}
DURATIONS_H = list(range(1, 73))
H0 = pd.Timestamp("1979-01-01", tz="UTC")                       # hour 0 of the stored series


# ---------------------------------------------------------------- NLDAS hourly rain
def _cells(cfg, dom, mask):
    """NLDAS cells over the active area and the share of the active area in each."""
    from pyproj import Transformer
    crs, x0, y0, res, nx, ny = _grid(dom)
    r, c = np.nonzero(mask == 1)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x0 + (c + 0.5) * res, y0 - (r + 0.5) * res)
    ci = np.floor((lon - NLDAS_X0) / NLDAS_STEP).astype(int)
    ri = np.floor((NLDAS_Y0 - lat) / NLDAS_STEP).astype(int)
    c0, c1, r0, r1 = ci.min(), ci.max(), ri.min(), ri.max()
    w = np.zeros((r1 - r0 + 1, c1 - c0 + 1))
    np.add.at(w, (ri - r0, ci - c0), 1.0)
    return {"col0": int(c0), "row0": int(r0), "weights": w / w.sum(),
            "x0": NLDAS_X0 + c0 * NLDAS_STEP, "y0": NLDAS_Y0 - r0 * NLDAS_STEP}


def get_hourly(cfg, dom, mask, log=print, refresh=False, workers=6):
    """Hourly rain (mm) of every NLDAS cell over the active area, 1979 to the last full month available."""
    raw = cfg["workdir"] / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    f = raw / "nldas_precip_hourly.npz"
    C = _cells(cfg, dom, mask)
    h, w = C["weights"].shape
    if f.exists() and not refresh:
        z = np.load(f)
        if z["v"].shape[1:] == (h, w) and abs(float(z["x0"]) - C["x0"]) < 1e-9 and abs(float(z["y0"]) - C["y0"]) < 1e-9:
            return {"v": z["v"].astype("float32") / 100.0, "x0": C["x0"], "y0": C["y0"], "weights": C["weights"],
                    "missing": z["missing"], "end": pd.Timestamp(str(z["end"]))}
    import ee
    eeio.init(cfg["ee_project"], log)
    col = ee.ImageCollection(NLDAS_ID).select(NLDAS_BAND)
    last = ee.Date(col.filterDate(pd.Timestamp.now().normalize() - pd.Timedelta(days=60), "2100-01-01")
                   .aggregate_max("system:time_start")).format("YYYY-MM-dd'T'HH").getInfo()
    end = pd.Timestamp(last[:10], tz="UTC").replace(day=1)          # whole months only
    months = pd.date_range(H0, end, freq="MS", inclusive="left")
    n = int((end - H0).total_seconds() // 3600)
    v = np.zeros((n, h, w), dtype="uint16")
    got = np.zeros(n, bool)
    log(f"rain: downloading NLDAS-2 hourly precipitation, {h} x {w} cells of 1/8 degree, "
        f"{months[0]:%Y-%m} to {months[-1]:%Y-%m} ({len(months)} months)")
    t_start = time.time()

    def one(m0):
        from rasterio.io import MemoryFile
        m1 = m0 + pd.offsets.MonthBegin(1)
        s = col.filterDate(m0.strftime("%Y-%m-%d"), m1.strftime("%Y-%m-%d")).sort("system:time_start")
        # a month is ~744 bands: as NPY the field header is too long for numpy, so the month comes as a GeoTIFF
        req = {"expression": s.toBands(), "fileFormat": "GEO_TIFF",
               "grid": {"dimensions": {"width": w, "height": h},
                        "affineTransform": {"scaleX": NLDAS_STEP, "shearX": 0, "translateX": C["x0"], "shearY": 0,
                                            "scaleY": -NLDAS_STEP, "translateY": C["y0"]}, "crsCode": "EPSG:4326"}}
        for k in range(6):
            try:
                names = s.aggregate_array("system:index").getInfo()
                with MemoryFile(ee.data.computePixels(req)) as mf, mf.open() as ds:
                    a = ds.read()
                if a.shape[0] != len(names):
                    raise RuntimeError(f"{a.shape[0]} bands for {len(names)} hours")
                break
            except Exception as e:  # noqa: BLE001
                if k == 5:
                    raise RuntimeError(f"NLDAS download {m0:%Y-%m} failed: {' '.join(str(e).split())[:200]}") from e
                time.sleep(5 * (k + 1))
        out = []
        for nm, x in zip(names, a):                       # A19790101_1300
            if nm[0] != "A":
                continue
            stamp = pd.Timestamp(f"{nm[1:5]}-{nm[5:7]}-{nm[7:9]} {nm[10:12]}:00", tz="UTC")
            i = int((stamp - H0).total_seconds() // 3600)
            if 0 <= i < n:
                out.append((i, np.clip(np.nan_to_num(x) * 100.0, 0, 65535).round().astype("uint16")))
        return out

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, res in enumerate(ex.map(one, months), 1):
            for i, a in res:
                v[i], got[i] = a, True
            if k % 60 == 0 or k == len(months):
                log(f"  rain: {k}/{len(months)} months ({time.time() - t_start:.0f} s)")
    missing = np.flatnonzero(~got)
    np.savez_compressed(f, v=v, x0=C["x0"], y0=C["y0"], missing=missing, end=str(end))
    log(f"rain: {n:,} hours -> {f.name} ({f.stat().st_size / 1e6:.0f} MB); {len(missing)} hours missing (taken as 0)")
    return {"v": v.astype("float32") / 100.0, "x0": C["x0"], "y0": C["y0"], "weights": C["weights"],
            "missing": missing, "end": end}


def event_series(cfg, Hr, t0, sim_s):
    """Area-mean rain (mm/h) of each hour from t0 over sim_s seconds."""
    i0 = int((t0 - H0).total_seconds() // 3600)
    n = int(math.ceil(sim_s / 3600))
    if i0 < 0 or i0 + n > len(Hr["v"]):
        raise SystemExit(f"rain: NLDAS-2 covers {H0:%Y-%m-%d} to {Hr['end']:%Y-%m-%d}; the run needs "
                         f"{t0:%Y-%m-%d} to {t0 + pd.Timedelta(seconds=sim_s):%Y-%m-%d}")
    return (Hr["v"][i0:i0 + n] * Hr["weights"]).sum(axis=(1, 2))


# ---------------------------------------------------------------- rain frequency
def _weiss(d):
    """Weiss (1964): true maximum over the ratio of the maximum of d fixed clock hours."""
    return 1.13 if d == 1 else 1.04 if d == 2 else 1.03 if d <= 4 else 1.02 if d <= 8 else 1.01 if d <= 24 else 1.0


def tp29_arf(area_km2, d_h):
    """Areal reduction factor of TP-29 (Leclerc and Schaake 1972 fit), area in km2, duration in hours."""
    a = area_km2 / 2.58999
    e = math.exp(-1.1 * d_h ** 0.25)
    return 1 - e + e * math.exp(-0.01 * a)


def _lmom(x):
    x = np.sort(x)
    n = len(x)
    j = np.arange(n)
    b0 = x.mean()
    b1 = (j * x).sum() / (n * (n - 1))
    b2 = (j * (j - 1) * x).sum() / (n * (n - 1) * (n - 2))
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2


def _gev_k(t3):
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    return 7.8590 * c + 2.9554 * c * c


def gev_quantile(l1, l2, k, T):
    """GEV by L-moments (Hosking 1990): T-year value of an annual-maximum series with mean l1, L-scale l2."""
    g = math.gamma(1 + k)
    a = l2 * k / ((1 - 2 ** -k) * g)
    xi = l1 + a * (g - 1) / k
    F = 1 - 1 / T
    return xi + a / k * (1 - (-math.log(F)) ** k)


def frequency(cfg, Hr, log=print):
    """Annual maxima and GEV parameters for every duration; cached in raw/rain_frequency.json."""
    import json
    f = cfg["workdir"] / "raw" / "rain_frequency.json"
    p = cfg["pluvial"]
    key = {"end": str(Hr["end"]), "first_year": p.get("first_year") or 1979, "point": bool(p.get("point_rainfall", True))}
    if f.exists():
        z = json.loads(f.read_text())
        if z.get("key") == key:
            return z
    v = Hr["v"]
    n, h, w = v.shape
    years = (H0 + pd.to_timedelta(np.arange(n), unit="h")).year.values
    yrs = [y for y in np.unique(years) if y >= key["first_year"] and (years == y).sum() >= 0.9 * 8760]
    cs = np.concatenate([np.zeros((1, h, w), "float64"), np.cumsum(v, axis=0, dtype="float64")])
    W = Hr["weights"]
    cell_km2 = (NLDAS_STEP * 111.32) ** 2 * math.cos(math.radians(Hr["y0"] - NLDAS_STEP * h / 2))
    out = {"key": key, "years": [int(y) for y in yrs], "cell_km2": round(cell_km2, 1), "durations": {}}
    bounds = {y: (int(np.argmax(years == y)), int(len(years) - np.argmax(years[::-1] == y))) for y in yrs}
    for d in DURATIONS_H:
        run = cs[d:] - cs[:-d]                                      # sum of the d hours starting at each hour
        am = np.stack([run[b0:max(b0 + 1, b1 - d + 1)].max(axis=0) for b0, b1 in (bounds[y] for y in yrs)])
        am = am * _weiss(d) / (tp29_arf(cell_km2, d) if key["point"] else 1.0)
        L = [_lmom(am[:, i, j]) if W[i, j] > 0 else (np.nan, np.nan, np.nan) for i in range(h) for j in range(w)]
        L = np.array(L).reshape(h, w, 3)
        t3 = float(np.nansum(L[..., 2] * W))                         # regional L-skewness: weighted mean of the cells
        out["durations"][str(d)] = {"l1": L[..., 0].tolist(), "l2": L[..., 1].tolist(), "t3_regional": t3,
                                    "k": _gev_k(t3), "weiss": _weiss(d),
                                    "arf": tp29_arf(cell_km2, d) if key["point"] else 1.0,
                                    "mean_annual_max_mm": float(np.nansum(np.nan_to_num(L[..., 0]) * W))}
    out["weights"] = W.tolist()
    f.write_text(json.dumps(out))
    log(f"rain: annual maxima of {len(yrs)} years ({yrs[0]}-{yrs[-1]}) for durations of 1-{DURATIONS_H[-1]} h, "
        f"GEV fitted -> {f.name}")
    return out


def design_depth(Fq, T, d):
    """T-year depth (mm) of d hours: the weighted mean of the cells' GEV quantiles."""
    z = Fq["durations"][str(int(d))]
    W = np.array(Fq["weights"])
    l1, l2 = np.array(z["l1"]), np.array(z["l2"])
    q = np.zeros_like(W)
    for i, j in zip(*np.nonzero(W > 0)):
        q[i, j] = gev_quantile(l1[i, j], l2[i, j], z["k"], T)
    return float((q * W).sum())


def ddf_table(Fq, periods=(2, 5, 10, 25, 50, 100, 200, 500, 1000), durations=(1, 2, 3, 6, 12, 24, 48, 72)):
    return pd.DataFrame({f"{T:g}-yr": [design_depth(Fq, T, d) for d in durations] for T in periods},
                        index=pd.Index(durations, name="duration_h")).round(1)


def nested_storm(Fq, T, D):
    """Hourly depths (mm) of a D-hour storm whose every sub-duration has its T-year depth (alternating block)."""
    D = int(D)
    cum = np.array([0.0] + [design_depth(Fq, T, d) for d in range(1, D + 1)])
    inc = np.sort(np.maximum(np.diff(np.maximum.accumulate(cum)), 0.0))[::-1]
    mid = (D - 1) // 2
    pos = [mid] + [p for k in range(1, D) for p in (mid + k, mid - k)]
    pos = [p for p in pos if 0 <= p < D][:D]
    out = np.zeros(D)
    out[pos] = inc                                                   # largest hour in the middle, then right, left, ...
    return out


def write_rain(path, hourly_mm, t_offset_s=0.0, comment=""):
    """LISFLOOD-FP rain file: mm/h, linear between the points, so each hour is written as a step."""
    pts = []
    for i, r in enumerate(hourly_mm):
        a, b = t_offset_s + i * 3600.0, t_offset_s + (i + 1) * 3600.0
        pts += [(r, a + (0.0 if i == 0 else 1.0)), (r, b)]
    pts.append((0.0, pts[-1][1] + 1.0))
    if t_offset_s > 0:
        pts = [(0.0, 0.0), (0.0, t_offset_s)] + [(r, t + (1.0 if k == 0 else 0.0)) for k, (r, t) in enumerate(pts)]
    clean, last = [], -1.0
    for r, t in pts:
        if t > last:
            clean.append((r, t))
            last = t
    with open(path, "w") as f:
        f.write(f"# rain (mm/h), uniform over the grid; {comment}\n{len(clean)} seconds\n")
        f.writelines(f"{r:.4f} {t:.0f}\n" for r, t in clean)


def report(cfg, dom, log=print, refresh=False):
    """rain stage: download, frequency, depth-duration table and figure (checks/rain_frequency.*)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mask = read_tif(cfg["workdir"] / "grid" / "mask.tif")[0]["active"]
    Hr = get_hourly(cfg, dom, mask, log, refresh=refresh)
    Fq = frequency(cfg, Hr, log)
    out = cfg["workdir"] / "checks"
    out.mkdir(exist_ok=True)
    periods = (2, 5, 10, 25, 50, 100, 200, 500, 1000)
    tab = ddf_table(Fq, periods)
    sc = cfg["scenario"]
    t0 = pd.Timestamp(sc["start"], tz="UTC")
    sim = (pd.Timestamp(sc["end"], tz="UTC") - t0).total_seconds()
    lines = [f"Rain frequency of {cfg['name']}: NLDAS-2 hourly precipitation ({NLDAS_ID}), {Hr['weights'].shape[0]} x "
             f"{Hr['weights'].shape[1]} cells of 1/8 degree (about {Fq['cell_km2']:.0f} km2 each) weighted by their share of the active area",
             f"Years {Fq['years'][0]}-{Fq['years'][-1]} ({len(Fq['years'])}); annual maxima of running sums; GEV by L-moments, "
             f"regional shape; Weiss (1964) clock-hour factors; "
             + ("cell means raised to point values with the TP-29 areal reduction (Leclerc and Schaake 1972)"
                if Fq["key"]["point"] else "cell means (no point correction)"),
             "", "DEPTH (mm) BY DURATION AND RETURN PERIOD", tab.to_string(), ""]
    try:
        ev = event_series(cfg, Hr, t0, sim)
        lines.append(f"EVENT {sc['start']} to {sc['end']} (area mean): {ev.sum():.0f} mm in all, largest hour {ev.max():.1f} mm")
        for d in (1, 3, 6, 12, 24, 48, 72):
            m = float(np.convolve(ev, np.ones(d), "valid").max()) if len(ev) >= d else np.nan
            T = next((p for p in (1000, 500, 200, 100, 50, 25, 10, 5, 2) if m >= design_depth(Fq, p, d)), None)
            lines.append(f"  largest {d:2d} h: {m:6.1f} mm" + (f"  (beyond the {T:g}-year depth)" if T else "  (below the 2-year depth)"))
    except SystemExit as e:
        ev = None
        lines.append(f"EVENT not in the rain record: {e}")
    (out / "rain_frequency_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tab.to_csv(out / "rain_frequency.csv")
    for s in lines:
        log(s)

    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#c9c8c2"})
    fig, axs = plt.subplots(1, 2 if ev is not None else 1, figsize=(13 if ev is not None else 7, 4.6), facecolor="#fcfcfb",
                            squeeze=False)
    ax = axs[0, 0]
    show = (2, 10, 50, 100, 500)
    blues = ["#bcd6f4", "#86b4ea", "#4f8fdc", "#2a78d6", "#154c93"]
    d_all = np.array(DURATIONS_H)
    for T, col in zip(show, blues):
        ax.plot(d_all, [design_depth(Fq, T, d) for d in d_all], color=col, lw=1.8)
        ax.annotate(f"{T:g}-yr", (d_all[-1], design_depth(Fq, T, d_all[-1])), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#52514e")
    ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 6, 12, 24, 48, 72]); ax.set_xticklabels(["1", "2", "3", "6", "12", "24", "48", "72"])
    ax.set_xlim(1, 100); ax.set_xlabel("Duration (h)"); ax.set_ylabel("Rain depth (mm)")
    ax.set_title("Design rain depth by duration (area mean of the cell values)", loc="left", fontweight="bold")
    ax.grid(color="#e6e5df", lw=0.5); ax.spines[["top", "right"]].set_visible(False)
    if ev is not None:
        ax2 = axs[0, 1]
        tt = (t0 + pd.to_timedelta(np.arange(len(ev)), unit="h")).tz_localize(None)
        ax2.bar(tt, ev, width=1 / 24, align="edge", color="#2a78d6", lw=0)
        ax2.set_ylabel("Rain (mm per hour)")
        ax2.set_title(f"Event rain, area mean: {ev.sum():.0f} mm (UTC)", loc="left", fontweight="bold")
        ax2.grid(color="#e6e5df", lw=0.5, axis="y"); ax2.spines[["top", "right"]].set_visible(False)
        import matplotlib.dates as mdates
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.tight_layout()
    fig.savefig(out / "rain_frequency.png", dpi=120, facecolor="#fcfcfb")
    plt.close(fig)
    log(f"rain: report and figure -> {out / 'rain_frequency_report.txt'}, rain_frequency.png")
    return tab


# ---------------------------------------------------------------- infiltration
def infiltration_grid(cfg, dom, o, river_cells, log=print, refresh=False):
    """Constant infiltration rate (mm/h) per cell for LISFLOOD-FP's infilfile; also written to grid/."""
    crs, x0, y0, res, nx, ny = _grid(dom)
    raw, grid = cfg["workdir"] / "raw", cfg["workdir"] / "grid"
    f = raw / f"soil_texture_{res:g}m.tif"
    if f.exists() and not refresh:
        tex = {k: v.astype(int) for k, v in read_tif(f)[0].items()}
    else:
        import ee
        from rasterio.transform import from_origin
        eeio.init(cfg["ee_project"], log)
        log(f"soil: downloading OpenLandMap USDA texture class (0, 10 and 30 cm) onto the {res:g} m grid")
        d = eeio.download(ee.Image(SOIL_ID).select(SOIL_BANDS).unmask(0), SOIL_BANDS, crs, x0, y0, res, nx, ny,
                          dtype="uint8", fill=0, log=log, label="soil")
        write_tif(f, d, crs, from_origin(x0, y0, res, res), nodata=0)
        tex = {k: v.astype(int) for k, v in d.items()}
    ks = np.full(13, np.nan)
    for c, (_, k) in TEXTURE.items():
        ks[c] = k
    layers = np.stack([ks[np.clip(tex[b], 0, 12)] for b in SOIL_BANDS])
    with np.errstate(all="ignore"):
        k_min = np.nanmin(layers, axis=0)
    mask = o["mask"] == 1
    no_soil = mask & ~np.isfinite(k_min)
    if no_soil.any():                                              # urban cores and water can lack a class: nearest
        from scipy import ndimage
        idx = ndimage.distance_transform_edt(~np.isfinite(k_min), return_distances=False, return_indices=True)
        k_min = k_min[tuple(idx)]
    p = cfg["pluvial"]
    imp = np.clip(np.nan_to_num(o["lc"]["impervious"], nan=0.0) / 100.0, 0, 1)
    rate = k_min * (1 - imp) * float(p.get("infiltration_factor", 1.0)) + float(p.get("drain_rate_mm_h", 0.0)) * imp
    water = np.nan_to_num(o["lc"]["water_frac"], nan=0.0) >= 0.5
    rate[water] = 0.0
    rr, cc = np.divmod(np.array(sorted(river_cells), dtype=int), nx)
    rate[rr, cc] = 0.0
    rate[~mask] = np.nan
    from rasterio.transform import from_origin
    write_tif(grid / "infiltration_mm_h.tif", {"infiltration_mm_h": rate.astype("float32")}, crs, from_origin(x0, y0, res, res),
              nodata=np.nan)
    cls = pd.Series(np.where(mask, np.nanargmin(np.where(np.isfinite(layers), layers, np.inf), axis=0), -1)[mask]).value_counts()
    stats = {"median_mm_h": float(np.nanmedian(rate[mask])), "mean_mm_h": float(np.nanmean(rate[mask])),
             "paved_mean_pct": float(imp[mask].mean() * 100), "cells_without_soil_class": int(no_soil.sum()),
             "limiting_layer_cells": {SOIL_BANDS[int(k)]: int(v) for k, v in cls.items() if k >= 0},
             "texture_top_cells": {TEXTURE[int(c)][0]: int(n) for c, n in pd.Series(tex["b0"][mask]).value_counts().items()
                                   if int(c) in TEXTURE}}
    log(f"soil: infiltration rate median {stats['median_mm_h']:.2f} mm/h, mean {stats['mean_mm_h']:.2f} mm/h "
        f"(paved {stats['paved_mean_pct']:.0f}% of the area on average; storm drains {p.get('drain_rate_mm_h', 0):g} mm/h) "
        f"-> grid/infiltration_mm_h.tif")
    return rate, stats
