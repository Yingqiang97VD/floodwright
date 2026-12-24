"""Results of a LISFLOOD-FP run: checks against the USGS gauges, flood map, figures and an animation.

Writes <workdir>/checks/results_report.txt, results_map.png, results_flows.png, results_levels.png,
results_profile.png and <workdir>/model/<results>/flood_animation.gif (map of the flood depth and the water
level along the largest river, through time).
"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

INK, INK2, SURF, RULE = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5df"
C_MODEL, C_OBS, C_DAILY, C_PEAK = "#2a78d6", "#0b0b0b", "#9a9992", "#eb6834"
DEPTH_BOUNDS = [0.1, 0.5, 1, 2, 4, 100]
DEPTH_COLORS = ["#d6e6f8", "#a5c8ef", "#6ea5e3", "#2a78d6", "#154c93"]


# ---------------------------------------------------------------- reading
def read_asc(p):
    with open(p) as f:
        hdr = {}
        for _ in range(6):
            k, v = f.readline().split()
            hdr[k.lower()] = float(v)
        a = pd.read_csv(f, sep=r"\s+", header=None, dtype=np.float64).values
    a[a == hdr.get("nodata_value", -9999)] = np.nan
    return a


def _table(p):
    """Numeric rows after the 'Time;' line of a .stage or .discharge file, and the header block before it."""
    txt = p.read_text().splitlines()
    i = next(k for k, s in enumerate(txt) if s.startswith("Time;"))
    rows = [[float(x) for x in s.split()] for s in txt[i + 1:] if s.strip()]
    return txt[:i], np.array(rows)


def _bdy(p):
    s = p.read_text().splitlines()[1:]
    out, i = [], 0
    while i < len(s):
        n = int(s[i + 1].split()[0])
        out.append(np.array([[float(x) for x in r.split()] for r in s[i + 2:i + 2 + n]]))
        i += 2 + n
    return out


class Run:
    """Everything a finished run wrote, plus the model files it ran on."""

    def __init__(self, cfg, res_dir=None, model_dir=None):
        self.cfg = cfg
        self.md = Path(model_dir) if model_dir else cfg["workdir"] / cfg["model_folder"]
        self.res = Path(res_dir) if res_dir else self.md / "results"
        meta = json.loads((cfg["workdir"] / cfg["model_folder"] / "model.json").read_text())
        self.meta, self.name = meta, meta["name"]
        sc = meta.get("scenario") or cfg["scenario"]
        self.design = sc.get("type") == "design"
        self.kind = meta.get("kind", "fluvial")
        self.rain_meta = meta.get("rain") or {}
        if self.kind == "fluvial":
            self.label = (f"{sc['return_period']:g}-year river flood (shape of the {sc['start'][:7]} event)" if self.design
                          else f"event {sc['start']} to {sc['end']}, river flood")
        elif self.kind == "pluvial":
            self.label = (f"{sc['return_period']:g}-year rain, {self.rain_meta.get('storm_duration_h', '?')}-h storm (pluvial)"
                          if self.design else f"event {sc['start']} to {sc['end']}, rain only (pluvial)")
        else:
            self.label = f"event {sc['start']} to {sc['end']}, rain and rivers (combined)"
        rh = self.md / "rain_hourly.csv"
        self.rain = pd.read_csv(rh).rain_mm.values if rh.exists() else None
        t0 = pd.Timestamp(meta["t0_utc"])
        self.t0 = t0.tz_convert(None) if t0.tzinfo else t0
        g = meta["grid"]
        self.dx, self.x0, self.y0 = g["resolution_m"], g["x_min"], g["y_max"]
        rec = cfg["workdir"] / cfg["model_folder"] / "gauge_records.csv"
        tz = pd.read_csv(rec).tz_h.mode() if rec.exists() else pd.Series(dtype=float)
        self.tz = int(tz.iloc[0]) if len(tz) else 0          # local standard time of the gauges
        cols = ["t", "dt", "dtmin", "steps", "area", "vol", "qin", "hds", "qout", "qerr", "verr", "rain"]
        self.mass = pd.read_csv(self.res / f"{self.name}.mass", sep=r"\s+", skiprows=1, header=None, names=cols)
        self.done = float(self.mass.t.iloc[-1])

    def local(self, t):
        return self.t0 + pd.to_timedelta(np.asarray(t), unit="s") + pd.Timedelta(hours=self.tz)

    def wall_s(self):
        for log in (self.md / f"{self.name}.log", self.res.parent / "run.log"):
            if log.exists():
                hit = re.search(r"Total computation time:\s*([\d.]+)\s*mins", log.read_text(errors="replace"))
                if hit:
                    return float(hit.group(1)) * 60
        return float("nan")


# ---------------------------------------------------------------- gauges
def _obs(cfg, site, tz):
    ts = cfg["workdir"] / "gauges" / "timeseries"
    iv = dv = None
    if (ts / f"{site}_15min.csv").exists():
        iv = pd.read_csv(ts / f"{site}_15min.csv", parse_dates=["time_utc"])
        iv["t"] = iv.time_utc.dt.tz_convert(None) + pd.Timedelta(hours=tz)
    if (ts / f"{site}_daily.csv").exists():
        dv = pd.read_csv(ts / f"{site}_daily.csv", parse_dates=["date"])
    return iv, dv


def _peak(cfg, site, t_lo, t_hi):
    p = cfg["workdir"] / "gauges" / "peaks" / f"{site}_peaks.csv"
    if not p.exists():
        return None
    k = pd.read_csv(p, parse_dates=["date"])
    k = k[(k.date >= t_lo.normalize()) & (k.date <= t_hi)]
    return None if k.empty else k.iloc[0]


def _daily_mean(tl, q, days):
    if len(days) == 0:
        return pd.Series(dtype=float)
    grid = pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq="15min", inclusive="left")
    v = np.interp(pd.DatetimeIndex(grid).as_unit("ns").asi8, pd.DatetimeIndex(tl).as_unit("ns").asi8, q)
    return pd.Series(v, index=grid).groupby(grid.normalize()).mean().reindex(days)


def flows(R):
    """Discharge at the gauge sections against the USGS records."""
    cfg, md = R.cfg, R.cfg["workdir"] / R.cfg["model_folder"]
    if not R.meta.get("section_order"):
        return [], None
    _, D = _table(R.res / f"{R.name}.discharge")
    tl = R.local(D[:, 0])
    days = pd.date_range((R.t0 + pd.Timedelta(hours=R.tz + 24)).ceil("D"),
                         (R.t0 + pd.Timedelta(seconds=R.done, hours=R.tz)).floor("D") - pd.Timedelta(days=1))
    SE = pd.read_csv(md / "sections.csv", dtype={"site": str}).set_index("site")
    REC = pd.read_csv(md / "gauge_records.csv", dtype={"site": str}).set_index("site")
    design = {}
    if R.design and (md / "design_records.csv").exists():
        d = pd.read_csv(md / "design_records.csv", dtype={"site": str})
        col = [c for c in d.columns if c.startswith("Q") and c.endswith("_m3s")][0]
        design = d.set_index("site")[col].to_dict()
    out = []
    for j, site in enumerate(R.meta["section_order"]):
        q = D[:, 1 + j]
        iv, dv = _obs(cfg, site, R.tz) if not R.design else (None, None)
        mp, mt = float(q.max()), tl[q.argmax()]
        pk = _peak(cfg, site, tl[0], tl[-1]) if not R.design else None
        opk, ot = (float(pk.peak_m3s), pk.date) if pk is not None and pd.notna(pk.peak_m3s) else (np.nan, None)
        if R.design:                                   # the gauge's T-year peak from the frequency analysis
            opk = float(design.get(site, np.nan))
        ivp = None
        if iv is not None:
            w = iv[(iv.t >= tl[0]) & (iv.t <= tl[-1])]
            if w.discharge_m3s.notna().any():
                k = w.discharge_m3s.idxmax()
                ivp = (float(w.discharge_m3s[k]), w.t[k])
        if np.isnan(opk) and ivp:
            opk, ot = ivp
        md_ = _daily_mean(tl, q, days)
        ratio = np.nan
        if dv is not None and len(days):
            od = dv.set_index("date").discharge_m3s.reindex(days)
            ok = od.notna()
            ratio = float(md_[ok].sum() / od[ok].sum()) if ok.sum() >= 5 else np.nan
        timing = (mt - ivp[1]).total_seconds() / 3600 if ivp and np.isfinite(opk) and ivp[0] >= 0.9 * opk else None
        out.append(dict(site=site, name=SE.name.get(site, ""), kind=REC.kind.get(site, "?"), q=q, iv=iv, dv=dv,
                        model_peak=mp, model_peak_t=mt, gauge_peak=opk, gauge_peak_t=ot, iv_peak=ivp, vol_ratio=ratio,
                        timing_h=timing, x=float(SE.x.get(site, np.nan)), y=float(SE.y.get(site, np.nan)),
                        area=float(REC.drainage_km2.get(site, np.nan))))
    return out, tl


def levels(R):
    """Water level at the gauges against datum + stage and the USGS annual peak level."""
    cfg, md = R.cfg, R.cfg["workdir"] / R.cfg["model_folder"]
    head, S = _table(R.res / f"{R.name}.stage")
    i0 = next(k for k, s in enumerate(head) if s.startswith("Stage information"))
    ref = np.array([float(s.split()[3]) for s in head[i0 + 1:] if s.strip() and s.split()[0].isdigit()])
    tls = R.local(S[:, 0])
    SP = pd.read_csv(md / "stage_points.csv", dtype={"site": str})
    GA = pd.read_csv(cfg["workdir"] / "gauges" / "gauges.csv", dtype={"site": str}).set_index("site")
    out = []
    for j, site in enumerate(R.meta["stage_order"]):
        sp = SP.iloc[j]
        dep = S[:, 1 + j]
        ws = np.where(dep > 0.0, ref[j] + dep, np.nan)
        datum = sp.datum_m
        iv, _ = _obs(cfg, site, R.tz)
        ow = None
        if iv is not None and "stage_m" in iv and pd.notna(datum):
            w = iv[(iv.t >= tls[0]) & (iv.t <= tls[-1])]
            if w.stage_m.notna().any():
                ow = (w.t, w.stage_m + datum)
        pk = _peak(cfg, site, tls[0], tls[-1])
        pw = (float(pk.gauge_height_m) + datum, pk.date) if pk is not None and pd.notna(pk.gauge_height_m) and pd.notna(datum) else None
        if ow is None and pw is None:
            continue
        cands = [v for v in (ow[1].max() if ow is not None else np.nan, pw[0] if pw else np.nan) if pd.notna(v)]
        obs_max = max(cands)
        mx = float(np.nanmax(ws)) if np.isfinite(ws).any() else np.nan
        low_obs = float(ow[1].iloc[: max(1, len(ow[1]) // 10)].median()) if ow is not None else np.nan
        low_mod = float(np.nanmedian(ws[: max(1, len(ws) // 10)])) if np.isfinite(ws[: max(1, len(ws) // 10)]).any() else np.nan
        out.append(dict(site=site, name=sp["name"], river=bool(sp.river_cell), bank=sp.bank_m, bed=sp.bed_m, datum=datum,
                        vd=GA.vertical_datum.get(site, ""), ws=ws, obs=ow, peak=pw, model_max=mx, obs_max=obs_max,
                        diff=mx - obs_max, basis="annual peak" if pw and abs(obs_max - pw[0]) < 1e-6 else "15-min stage",
                        low_diff=low_mod - low_obs, area=sp.drainage_km2, x=sp.x, y=sp.y, row=sp.row, col=sp.col))
    out.sort(key=lambda x: -x["area"])
    return out, tls


def calibration_gauges(L, Fl, tol=0.15):
    """Level gauges on model rivers whose peak flow the model gets right (within tol), from a discharge
    section at the gauge or within 2 km on the same river: their level errors come from the channel, not
    from the inflows."""
    use = []
    for x in L:
        if not x["river"] or not np.isfinite(x["diff"]):
            continue
        for f in Fl:
            near = math.hypot(f["x"] - x["x"], f["y"] - x["y"]) <= 2000 and abs(f["area"] / x["area"] - 1) <= 0.15
            if (f["site"] == x["site"] or near) and np.isfinite(f["gauge_peak"]) and f["gauge_peak"] > 0:
                if abs(f["model_peak"] / f["gauge_peak"] - 1) <= tol:
                    use.append(x["site"])
                break
    return use


# ---------------------------------------------------------------- flood depth, main river
def flood_depth(R):
    dem = read_asc(R.md / "dem.asc")
    mxe = read_asc(R.res / f"{R.name}.mxe")
    act = np.isfinite(dem)
    fd = np.clip(np.nan_to_num(np.where(act & np.isfinite(mxe), mxe - dem, 0.0)), 0, None)
    return fd, dem, act


def main_river(cfg):
    """Cells of the largest river in the active area, upstream to downstream."""
    RC = pd.read_csv(cfg["workdir"] / "rivers" / "river_cells.csv")
    RC = RC[RC.active.astype(bool)] if "active" in RC else RC
    big = RC[RC.upa_km2 >= 0.75 * RC.upa_km2.max()]
    order = big.groupby("reach").upa_km2.min().sort_values().index
    path = pd.concat([big[big.reach == k].sort_values("order") for k in order])
    path = path.loc[~path[["row", "col"]].duplicated()]
    pr, pc = path.row.values, path.col.values
    return pr, pc, big.upa_km2.min(), big.upa_km2.max()


def _zoom_box(fd, inside, dx, x0, y0, side_km):
    """The square window holding the most flooded land."""
    from scipy import ndimage
    n = max(3, int(round(side_km * 1000 / dx)))
    s = ndimage.uniform_filter(((fd > 0.1) & inside).astype(float), size=n, mode="constant")
    r, c = np.unravel_index(np.argmax(s), s.shape)
    xc, yc = (x0 + (c + 0.5) * dx) / 1000, (y0 - (r + 0.5) * dx) / 1000
    return (xc - side_km / 2, xc + side_km / 2, yc - side_km / 2, yc + side_km / 2)


# ---------------------------------------------------------------- figures
def _style(plt):
    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9})


def _hillshade(dem, act, dx):
    import matplotlib
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    ls = LightSource(azdeg=315, altdeg=45)
    vmin, vmax = np.nanpercentile(dem, [1, 99])
    rgb = ls.shade(np.nan_to_num(dem, nan=vmin), cmap=LinearSegmentedColormap.from_list("g", ["#f4f3ef", "#cfcdc4"]),
                   vert_exag=5, blend_mode="soft", vmin=vmin, vmax=vmax, dx=dx, dy=dx)
    rgb[~act] = matplotlib.colors.to_rgba(SURF)
    return rgb


def _outline(cfg, crs):
    try:
        import geopandas as gpd
        return gpd.read_file(cfg["workdir"] / "domain" / "outline.geojson").to_crs(crs)
    except Exception:  # noqa: BLE001
        return None


def run(cfg, log=print, res_name="results", animation=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D

    R = Run(cfg, cfg["workdir"] / cfg["model_folder"] / res_name)
    out = cfg["workdir"] / "checks"
    out.mkdir(exist_ok=True)
    tag = cfg["tag"] + ("" if res_name == "results" else f"_{res_name}")
    lines = []
    say = lambda s="": (lines.append(s), log(s))
    m, name, dx = R.mass, R.name, R.dx
    say(f"LISFLOOD-FP run {name}, {R.label}: results in {R.res}")
    say(f"t = 0 is {R.t0:%Y-%m-%d %H:%M} UTC; times below are local standard time (UTC{R.tz:+d})")
    say("")
    say("RUN")
    say(f"  simulated {R.done / 86400:.2f} of {R.meta['sim_time_s'] / 86400:.2f} days in about {R.wall_s() / 60:.0f} min "
        f"({int(m.steps.iloc[-1]):,} time steps, {m.dt.min():.2f}-{m.dt.max():.2f} s)")
    vin, vout = np.trapezoid(m.qin, m.t) / 1e6, np.trapezoid(m.qout, m.t) / 1e6
    dv = (m.vol.iloc[-1] - m.vol.iloc[0]) / 1e6
    if R.rain is not None:
        act_km2 = float(np.isfinite(read_asc(R.md / "dem.asc")).sum()) * dx * dx / 1e6
        vr = float(R.rain[: int(math.ceil(R.done / 3600))].sum()) / 1000 * act_km2   # hm3 of rain on the grid
        vnet = float(m.rain.iloc[-1]) / 1e6 if "rain" in m and m.rain.notna().any() else np.nan
        say(f"  rain on the grid {vr:,.1f} hm3 ({R.rain[: int(math.ceil(R.done / 3600))].sum():.0f} mm over {act_km2:,.0f} km2); "
            f"the solver's rain less infiltration (cumulative) {vnet:,.1f} hm3, so infiltration about {vr - vnet:,.1f} hm3")
        say(f"  river inflow {vin:,.1f} hm3, outflow {vout:,.1f} hm3, stored change {dv:+,.1f} hm3; "
            f"balance {vin + vnet - vout - dv:+.2f} hm3 ({(vin + vnet - vout - dv) / max(vin + vnet, 1e-9) * 100:+.3f}% of the water in)")
    else:
        say(f"  water in {vin:,.1f} hm3, out {vout:,.1f} hm3, stored change {dv:+,.1f} hm3; balance {vin - vout - dv:+.2f} hm3 "
            f"({(vin - vout - dv) / max(vin, 1e-9) * 100:+.3f}% of inflow)")
    say(f"  wet area: most {m.area.max() / 1e6:,.0f} km2 at {R.local([m.t[m.area.idxmax()]])[0]:%d %b %H:%M}; "
        f"outflow most {m.qout.max():,.0f} m3/s at {R.local([m.t[m.qout.idxmax()]])[0]:%d %b %H:%M}")
    bdy = R.md / f"{name}.bdy"
    if bdy.exists():
        B = _bdy(bdy)
        want = np.array([sum(float(np.interp(t, a[:, 1], a[:, 0])) for a in B) for t in m.t]) * dx
        rel = np.abs(m.qin - want) / np.maximum(want, 1)
        say(f"  inflow in the solver against the .bdy file: worst {rel.max() * 100:.2f}% (peak {m.qin.max():,.0f} m3/s)")

    # a rain-only run keeps the rivers at their starting flow: the gauge records are not its target
    Fl, tl = flows(R) if R.kind != "pluvial" else ([], None)
    say("")
    if R.kind == "pluvial":
        say("GAUGES: not compared (rain only; the rivers carry their starting flow plus the rain on the model grid)")
    say("DISCHARGE AT THE GAUGE SECTIONS (model section across the valley against "
        + ("the gauge's T-year peak)" if R.design else "the USGS record)"))
    say(f"  {'site':10s} {'name':38s} {'record':24s} {'model peak':>17s} {'gauge peak':>8s} {'peak x':>6s} {'vol x':>6s}")
    for f in Fl:
        say(f"  {f['site']:10s} {f['name'][:38].title():38s} {f['kind'][:24]:24s} {f['model_peak']:8,.0f} "
            f"{f['model_peak_t']:%d %b %H:%M} {f['gauge_peak']:8,.0f} {f['model_peak'] / f['gauge_peak'] if f['gauge_peak'] else np.nan:6.2f} "
            f"{f['vol_ratio']:6.2f}" + (f"  timing {f['timing_h']:+.1f} h" if f["timing_h"] is not None else ""))
    say("  gauge peak = " + ("the gauge's T-year peak (frequency analysis)" if R.design else
                            "USGS annual peak where it falls in the event, else the 15-minute maximum; vol x = daily means from day 2"))

    L, tls = levels(R) if R.kind != "pluvial" else ([], None)
    use = calibration_gauges(L, Fl) if not R.design else []
    say("")
    say("WATER LEVEL AT THE GAUGES (model water surface against gauge datum + stage; m)" if not R.design else
        "WATER LEVEL AT THE GAUGES (model peak level against the gauge's highest level of the shape event, for comparison; m)")
    say(f"  {'site':10s} {'name':40s} {'km2':>7s} {'river':>5s} {'model':>7s} {'gauge':>7s} {'diff':>6s} {'low':>6s}  basis")
    for x in L:
        say(f"  {x['site']:10s} {x['name'][:40].title():40s} {x['area']:7,.0f} {('yes' if x['river'] else 'no'):>5s} "
            f"{x['model_max']:7.2f} {x['obs_max']:7.2f} {x['diff']:+6.2f} {x['low_diff']:+6.2f}  {x['basis']}"
            + ("" if x["vd"] == "NAVD88" else f", datum {x['vd']}") + ("  [calibration]" if x["site"] in use else ""))
    dd = np.array([x["diff"] for x in L if x["river"] and np.isfinite(x["diff"])])
    if len(dd):
        say(f"  on model rivers ({len(dd)} gauges): peak level error median {np.median(dd):+.2f} m, mean |error| {np.mean(np.abs(dd)):.2f} m")
    cu = np.array([x["diff"] for x in L if x["site"] in use])
    if len(cu):
        say(f"  calibration gauges ({len(cu)}, peak flow within 15%): RMSE {np.sqrt(np.mean(cu ** 2)):.2f} m, mean {cu.mean():+.2f} m")
    say("  low = model minus gauge level over the first tenth of the run (low flow); datums other than NAVD88 not converted")

    fd, dem, act = flood_depth(R)
    width = read_asc(R.md / "width.asc")
    chan = np.nan_to_num(width) > 0
    cell_km2 = dx * dx / 1e6
    say("")
    say("FLOOD EXTENT (highest water level minus the ground; on river cells minus the bank)")
    land = ~chan & (np.nan_to_num(R_wf(cfg, dem.shape)) < 0.5)
    for th in (0.1, 0.3, 1.0):
        say(f"  deeper than {th:g} m: {(fd > th).sum() * cell_km2:,.1f} km2, of which land (not river, less than half open water) "
            f"{((fd > th) & land).sum() * cell_km2:,.1f} km2")
    crs = R.meta["grid"]["crs"]
    outline = _outline(cfg, crs)
    inside = act
    if outline is not None:
        from rasterio.features import geometry_mask
        from rasterio.transform import from_origin
        inside = ~geometry_mask(outline.geometry, out_shape=dem.shape, transform=from_origin(R.x0, R.y0, dx, dx))
        say(f"  inside the study outline: {((fd > 0.1) & inside).sum() * cell_km2:,.1f} km2 deeper than 0.1 m")
    say(f"  deepest {fd.max():.1f} m")

    # largest river
    pr, pc, a0, a1 = main_river(cfg)
    km = np.concatenate([[0], np.cumsum(np.hypot(np.diff(pr), np.diff(pc)) * dx / 1000)])
    bed = read_asc(R.md / "bed.asc") if (R.md / "bed.asc").exists() else None
    say("")
    say(f"LARGEST RIVER (draining {a0:,.0f}-{a1:,.0f} km2, {km[-1]:.0f} km in the model)")
    on_path = []
    for x in L:
        d2 = (pr - x["row"]) ** 2 + (pc - x["col"]) ** 2
        i = int(np.argmin(d2))
        if d2[i] <= 4 and np.isfinite(x["obs_max"]):
            on_path.append((i, x))
            say(f"  {x['site']} at km {km[i]:.1f}: gauge peak {x['obs_max']:.2f} m, model {x['model_max']:.2f} m")
    (out / f"results_report{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- figures
    _style(plt)
    x0, y0 = R.x0, R.y0
    ny, nx = dem.shape
    ext = [x0 / 1000, (x0 + nx * dx) / 1000, (y0 - ny * dx) / 1000, y0 / 1000]
    rgb = _hillshade(dem, act, dx)
    cmap, norm = ListedColormap(DEPTH_COLORS), BoundaryNorm(DEPTH_BOUNDS, len(DEPTH_COLORS))
    side = cfg.get("results_zoom_km") or max(15.0, round(min(ext[1] - ext[0], ext[3] - ext[2]) / 3))
    zoom = _zoom_box(fd, inside, dx, x0, y0, side)
    fig, axs = plt.subplots(1, 2, figsize=(17, 8.6), facecolor=SURF, gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.08))
    for ax, box in zip(axs, (None, zoom)):
        ax.set_facecolor(SURF)
        ax.imshow(rgb, extent=ext, interpolation="nearest")
        ax.imshow(np.where(chan & ~(fd > 0.1), 1.0, np.nan), extent=ext, interpolation="nearest", cmap=ListedColormap([INK2]), alpha=0.55)
        im = ax.imshow(np.where(fd > 0.1, fd, np.nan), extent=ext, interpolation="nearest", cmap=cmap, norm=norm)
        if outline is not None:
            for geom in outline.boundary.explode(index_parts=False):
                xs, ys = geom.xy
                ax.plot(np.asarray(xs) / 1000, np.asarray(ys) / 1000, color=INK, lw=0.8, ls="--")
        for x in L:
            if not np.isfinite(x["diff"]):
                continue
            ax.scatter(x["x"] / 1000, x["y"] / 1000, s=22, facecolor=SURF, edgecolor=INK, lw=0.9, zorder=6)
            if box is not None and box[0] < x["x"] / 1000 < box[1] and box[2] < x["y"] / 1000 < box[3]:
                ax.annotate(f"{x['diff']:+.1f} m", (x["x"] / 1000, x["y"] / 1000), xytext=(4, 3), textcoords="offset points",
                            fontsize=7.5, zorder=7, bbox=dict(facecolor=SURF, edgecolor="none", alpha=0.8, pad=0.8))
        if box is None:
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.add_patch(plt.Rectangle((zoom[0], zoom[2]), side, side, fill=False, ec=INK, lw=1.0))
            ax.set_title("Highest flood depth, whole model", loc="left", fontweight="bold")
            ax.set_ylabel("Northing (km)")
        else:
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
            ax.set_title(f"Zoom on the most flooded {side:g} km square" + ("" if not L else "; labels: model peak level minus "
                         + ("the shape event's peak" if R.design else "gauge peak level")), loc="left", fontweight="bold")
        ax.set_aspect("equal"); ax.tick_params(labelsize=7); ax.set_xlabel("Easting (km)")
    cb = fig.colorbar(im, cax=fig.add_axes([0.06, 0.055, 0.36, 0.018]), orientation="horizontal", ticks=DEPTH_BOUNDS[:-1])
    cb.set_label("Depth above the ground (above the bank on river cells), m"); cb.outline.set_visible(False)
    hs = [Line2D([], [], color=INK2, lw=2, alpha=0.55, label="River channel, in bank"),
          Line2D([], [], color=INK, lw=0.8, ls="--", label="Study outline")]
    if L:
        hs.append(Line2D([], [], ls="", marker="o", mfc=SURF, mec=INK, ms=5, label="Gauge with a level record"))
    fig.legend(handles=hs, loc="lower right", bbox_to_anchor=(0.98, 0.035), ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{name}, {R.label}: highest flood depth ({dx:g} m); "
                 f"{(fd > 0.1).sum() * cell_km2:,.0f} km² deeper than 0.1 m", x=0.04, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.17)
    fig.savefig(out / f"results_map{tag}.png", dpi=120, facecolor=SURF)
    plt.close(fig)

    def tstyle(ax, a, b):
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.grid(color=RULE, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(a, b); ax.tick_params(labelsize=7)

    def legend_below(fig, axs, n):
        h, l = [], []
        for ax in axs.ravel()[:n]:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh); l.append(ll)
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)

    if Fl:
        n = len(Fl); cols = 3; rows = math.ceil(n / cols)
        fig, axs = plt.subplots(rows, cols, figsize=(16, 3.1 * rows + 0.9), facecolor=SURF, squeeze=False)
        for ax, f in zip(axs.ravel(), Fl):
            if f["dv"] is not None:
                d = f["dv"][(f["dv"].date >= tl[0].normalize()) & (f["dv"].date <= tl[-1])]
                ax.step(d.date, d.discharge_m3s, where="post", color=C_DAILY, lw=1.2, label="Gauge daily mean")
            if f["iv"] is not None:
                iv = f["iv"][(f["iv"].t >= tl[0]) & (f["iv"].t <= tl[-1])]
                ax.plot(iv.t, iv.discharge_m3s, color=C_OBS, lw=0.9, label="Gauge 15-minute record")
            ax.plot(tl, f["q"], color=C_MODEL, lw=1.0, label="Model, flow across the section")
            if f["gauge_peak_t"] is not None and np.isfinite(f["gauge_peak"]):
                tp = f["gauge_peak_t"] if getattr(f["gauge_peak_t"], "hour", 0) else f["gauge_peak_t"] + pd.Timedelta(hours=12)
                ax.scatter([tp], [f["gauge_peak"]], marker="D", s=26, color=C_PEAK, edgecolor="white", lw=0.6, zorder=5,
                           label="Gauge peak (USGS annual peak)")
            ax.set_title(f"{f['site']} {f['name'][:44].title()}", loc="left", fontsize=8.5, fontweight="bold")
            ax.text(0.99, 0.95, f"peak model {f['model_peak']:,.0f}, gauge {f['gauge_peak']:,.0f} m³/s\nvolume x{f['vol_ratio']:.2f}"
                    + (f"\npeak timing {f['timing_h']:+.1f} h" if f["timing_h"] is not None else ""),
                    transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2, zorder=6,
                    bbox=dict(facecolor=SURF, edgecolor="none", alpha=0.85, pad=1.5))
            ax.set_ylabel("m³/s"); tstyle(ax, tl[0], tl[-1])
        for ax in axs.ravel()[n:]:
            ax.set_visible(False)
        legend_below(fig, axs, n)
        fig.suptitle(f"Discharge at the gauges: model against the USGS records (UTC{R.tz:+d})", x=0.03, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        fig.savefig(out / f"results_flows{tag}.png", dpi=110, facecolor=SURF)
        plt.close(fig)

    LL = [x for x in L if np.isfinite(x["model_max"]) or x["obs"] is not None]
    if LL:
        n = len(LL); cols = 4; rows = math.ceil(n / cols)
        fig, axs = plt.subplots(rows, cols, figsize=(17, 2.75 * rows + 0.9), facecolor=SURF, squeeze=False)
        for ax, x in zip(axs.ravel(), LL):
            if x["obs"] is not None:
                ax.plot(x["obs"][0], x["obs"][1], color=C_OBS, lw=0.9, label="Gauge level (datum + 15-minute stage)")
            ax.plot(tls, x["ws"], color=C_MODEL, lw=1.0, label="Model water level")
            if x["peak"]:
                ax.scatter([x["peak"][1] + pd.Timedelta(hours=12)], [x["peak"][0]], marker="D", s=26, color=C_PEAK,
                           edgecolor="white", lw=0.6, zorder=5, label="Gauge peak level (USGS annual peak)")
            if x["river"] and pd.notna(x["bank"]):
                ax.axhline(x["bank"], color=INK2, lw=0.8, ls="--", label="Model bank level")
            ax.set_title(f"{x['site']} {x['name'][:34].title()}", loc="left", fontsize=8, fontweight="bold")
            ax.text(0.99, 0.05, f"{x['area']:,.0f} km²{'' if x['river'] else ', not on a model river'}"
                    + (", calibration" if x["site"] in use else "") + f"\npeak: model {x['diff']:+.2f} m"
                    + ("" if x["vd"] == "NAVD88" else f" (datum {x['vd']})"),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2, zorder=6,
                    bbox=dict(facecolor=SURF, edgecolor="none", alpha=0.85, pad=1.5))
            ax.set_ylabel("m"); tstyle(ax, tls[0], tls[-1])
        for ax in axs.ravel()[n:]:
            ax.set_visible(False)
        legend_below(fig, axs, n)
        fig.suptitle(f"Water levels at the gauges: model against the USGS records (UTC{R.tz:+d})", x=0.03, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0.035, 1, 0.96))
        fig.savefig(out / f"results_levels{tag}.png", dpi=105, facecolor=SURF)
        plt.close(fig)

    mxe = read_asc(R.res / f"{name}.mxe")
    bank_p, bed_p = dem[pr, pc], (bed[pr, pc] if bed is not None else np.full(len(pr), np.nan))
    fig, ax = plt.subplots(figsize=(14, 5.6), facecolor=SURF)
    ax.plot(km, bank_p, color=INK, lw=1.2, label="Model bank level")
    ax.plot(km, bed_p, color=INK2, lw=0.9, ls="--", label="Model channel bed")
    ax.plot(km, mxe[pr, pc], color=C_MODEL, lw=1.6, label="Highest model water level")
    for i, x in on_path:
        ax.scatter([km[i]], [x["obs_max"]], marker="D", s=40, color=C_PEAK, edgecolor="white", lw=0.7, zorder=6, label="Gauge peak level (USGS)")
        ax.annotate(f"{x['name'][:30].title()}\nmodel {x['diff']:+.1f} m", (km[i], x["obs_max"]), xytext=(6, 8), textcoords="offset points", fontsize=7.5)
    h, l = ax.get_legend_handles_labels()
    keep = dict(zip(l, h))
    ax.legend(keep.values(), keep.keys(), loc="upper right", frameon=False, fontsize=8, ncol=2)
    ax.set_xlabel("Distance downstream from where the river enters the model (km)"); ax.set_ylabel("Elevation (m)")
    ax.set_title("Largest river: highest water level of the run against the model channel", loc="left", fontweight="bold")
    ax.grid(color=RULE, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, km[-1])
    fig.tight_layout()
    fig.savefig(out / f"results_profile{tag}.png", dpi=115, facecolor=SURF)
    plt.close(fig)
    log(f"results: report and figures in {out} (results_report{tag}.txt, results_map, results_flows, results_levels, results_profile)")

    if animation:
        animate(cfg, R, log=log, dem=dem, act=act, pr=pr, pc=pc, km=km, bank_p=bank_p, bed_p=bed_p,
                mxe_p=mxe[pr, pc], on_path=on_path, chan=chan, outline=outline)
    return {"levels": L, "flows": Fl, "calibration_gauges": use}


def R_wf(cfg, shape):
    try:
        import rasterio
        with rasterio.open(cfg["workdir"] / "grid" / "water_frac.tif") as src:
            return src.read(1).astype(float)
    except Exception:  # noqa: BLE001
        return np.zeros(shape)


# ---------------------------------------------------------------- animation
def _snapshots(R):
    """Depth snapshots of the run: (number, .wd path, .wdfp path), in time order."""
    out = []
    for p in sorted(R.res.glob(f"{R.name}-[0-9][0-9][0-9][0-9].wd")):
        k = int(p.stem.split("-")[-1])
        fp = p.with_suffix(".wdfp")
        out.append((k, p, fp if fp.exists() else None))
    return out


def pack_frames(cfg, R, pr, pc, log=print):
    """Read the depth snapshots once into a compressed file (floodplain depth as float16, water depth along
    the largest river), then drop the ASCII snapshots that only served the animation."""
    f = R.res / "animation_frames.npz"
    snaps = _snapshots(R)
    if f.exists() and (not snaps or np.load(f)["k"].size >= len(snaps)):
        z = np.load(f)
        return z["t"], z["fp"], z["wd_path"]
    if not snaps:
        return None, None, None
    step = float(R.meta.get("snapshot_interval_s") or cfg["save_interval_h"] * 3600)
    ks, fps, wds = [], [], []
    for k, wd, wdfp in snaps:
        a = read_asc(wd)
        b = read_asc(wdfp) if wdfp is not None else a
        ks.append(k)
        fps.append(np.nan_to_num(b).astype(np.float16))
        wds.append(np.nan_to_num(a[pr, pc]).astype(np.float32))
    t = np.array(ks) * step
    np.savez_compressed(f, k=np.array(ks), t=t, fp=np.stack(fps), wd_path=np.stack(wds))
    save = float(cfg["save_interval_h"]) * 3600
    if not cfg.get("keep_animation_snapshots") and step < save:
        dropped = 0
        for k, wd, wdfp in snaps:
            if (k * step) % save > 1e-6:
                for p in (wd, wdfp):
                    if p is not None and p.exists():
                        p.unlink()
                        dropped += 1
        log(f"results: {len(snaps)} snapshots packed into {f.name}; {dropped} ASCII files that only served the animation removed "
            f"(the {cfg['save_interval_h']:g}-hourly maps stay)")
    return t, np.stack(fps), np.stack(wds)


def animate(cfg, R, log=print, dem=None, act=None, pr=None, pc=None, km=None, bank_p=None, bed_p=None, mxe_p=None,
            on_path=(), chan=None, outline=None, fps=8, dpi=80):
    """GIF of the flood: depth map (left), water level along the largest river (top right) and the inflow and
    outflow of the model (bottom right), one frame per snapshot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import BoundaryNorm, ListedColormap

    t, fp, wdp = pack_frames(cfg, R, pr, pc, log)
    if t is None or len(t) < 3:
        log("results: too few depth snapshots for an animation (set animation_interval_h and run again)")
        return None
    _style(plt)
    dx, ny, nx = R.dx, dem.shape[0], dem.shape[1]
    ext = [R.x0 / 1000, (R.x0 + nx * dx) / 1000, (R.y0 - ny * dx) / 1000, R.y0 / 1000]
    rgb = _hillshade(dem, act, dx)
    cmap, norm = ListedColormap(DEPTH_COLORS), BoundaryNorm(DEPTH_BOUNDS, len(DEPTH_COLORS))
    tl = R.local(t)
    m = R.mass
    mt = R.local(m.t)

    fig = plt.figure(figsize=(13, 6.4), facecolor=SURF)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1.6, 1], hspace=0.38, wspace=0.12,
                          left=0.04, right=0.98, top=0.9, bottom=0.1)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(rgb, extent=ext, interpolation="nearest")
    if chan is not None:
        ax.imshow(np.where(chan, 1.0, np.nan), extent=ext, interpolation="nearest", cmap=ListedColormap([INK2]), alpha=0.35)
    im = ax.imshow(np.where(fp[0] > 0.1, fp[0].astype(float), np.nan), extent=ext, interpolation="nearest", cmap=cmap, norm=norm)
    if outline is not None:
        for geom in outline.boundary.explode(index_parts=False):
            xs, ys = geom.xy
            ax.plot(np.asarray(xs) / 1000, np.asarray(ys) / 1000, color=INK, lw=0.6, ls="--")
    ax.plot((R.x0 + (pc + 0.5) * dx) / 1000, (R.y0 - (pr + 0.5) * dx) / 1000, color=C_PEAK, lw=0.6, alpha=0.6)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Flood depth above the ground (orange line: river in the profile)", loc="left", fontweight="bold", fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, ticks=DEPTH_BOUNDS[:-1])
    cb.set_label("m", fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)

    ap = fig.add_subplot(gs[0, 1])
    ap.plot(km, bank_p, color=INK, lw=1.0, label="Bank")
    ap.plot(km, bed_p, color=INK2, lw=0.8, ls="--", label="Channel bed")
    ap.plot(km, mxe_p, color=C_MODEL, lw=0.8, ls=":", label="Highest level of the run")
    wl0 = np.where(wdp[0] > 0, bed_p + wdp[0], np.nan)
    fill = [ap.fill_between(km, bed_p, wl0, color="#a5c8ef", lw=0)]
    (line,) = ap.plot(km, wl0, color=C_MODEL, lw=1.6, label="Water level now")
    for i, x in on_path:
        ap.scatter([km[i]], [x["obs_max"]], marker="D", s=26, color=C_PEAK, edgecolor="white", lw=0.6, zorder=6,
                   label="Gauge peak level (USGS)")
    lo, hi = np.nanmin(bed_p), np.nanmax([np.nanmax(mxe_p), np.nanmax(bank_p)])
    ap.set_ylim(lo - 1, hi + 2); ap.set_xlim(0, km[-1])
    h, l = ap.get_legend_handles_labels()
    keep = dict(zip(l, h))
    ap.legend(keep.values(), keep.keys(), loc="upper right", frameon=False, fontsize=7, ncol=3)
    ap.set_xlabel("Distance along the largest river (km)", fontsize=7.5); ap.set_ylabel("Elevation (m)", fontsize=7.5)
    ap.set_title("Water level along the largest river", loc="left", fontweight="bold", fontsize=8.5)
    ap.grid(color=RULE, lw=0.5); ap.spines[["top", "right"]].set_visible(False); ap.tick_params(labelsize=7)

    short = R.done <= 3 * 86400
    fmt = mdates.DateFormatter("%d %b %H:%M" if short else "%d %b")
    vls = []
    if R.rain is not None:                             # rain (top) and river flows (bottom), on one time axis
        sub = gs[1, 1].subgridspec(2, 1, height_ratios=[1, 1.3], hspace=0.12)
        ar = fig.add_subplot(sub[0])
        rt = R.local(np.arange(len(R.rain)) * 3600.0)
        ar.bar(rt, R.rain, width=1 / 24, align="edge", color=C_MODEL, lw=0)
        ar.set_ylabel("rain\nmm/h", fontsize=7.5); ar.tick_params(labelsize=7, labelbottom=False)
        ar.grid(color=RULE, lw=0.5, axis="y"); ar.spines[["top", "right"]].set_visible(False)
        ar.set_xlim(mt[0], mt[-1])
        ar.set_title("Rain on the grid (area mean) and river flow", loc="left", fontweight="bold", fontsize=8.5)
        vls.append(ar.axvline(tl[0], color=INK, lw=1.0))
        ah = fig.add_subplot(sub[1], sharex=ar)
    else:
        ah = fig.add_subplot(gs[1, 1])
    if R.kind != "pluvial":
        ah.plot(mt, m.qin, color=C_PEAK, lw=1.0, label="River inflow to the model")
    ah.plot(mt, m.qout, color=C_MODEL, lw=1.0, label="Outflow")
    vl = ah.axvline(tl[0], color=INK, lw=1.0)
    vls.append(vl)
    ah.set_ylabel("m³/s", fontsize=7.5); ah.legend(loc="upper right", frameon=False, fontsize=7)
    ah.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6 if short else 8)); ah.xaxis.set_major_formatter(fmt)
    ah.grid(color=RULE, lw=0.5); ah.spines[["top", "right"]].set_visible(False); ah.tick_params(labelsize=7)
    ah.set_xlim(mt[0], mt[-1])
    ttl = fig.suptitle("", x=0.04, ha="left", fontsize=12, fontweight="bold")
    cell_km2 = dx * dx / 1e6

    def frame(i):
        d = fp[i].astype(float)
        im.set_data(np.where(d > 0.1, d, np.nan))
        wl = np.where(wdp[i] > 0, bed_p + wdp[i], np.nan)
        line.set_ydata(wl)
        fill[0].remove()
        fill[0] = ap.fill_between(km, bed_p, wl, color="#a5c8ef", lw=0, zorder=0)
        for v in vls:
            v.set_xdata([tl[i], tl[i]])
        if R.design:
            when = f"hour {t[i] / 3600:.1f}" if short else f"day {(t[i] - t[0]) / 86400 + 1:.1f}"
        else:
            when = f"{tl[i]:%d %b %Y %H:%M} (UTC{R.tz:+d})"
        ttl.set_text(f"{R.name}, {R.label}: {when}, flooded {(d > 0.1).sum() * cell_km2:,.0f} km²")
        return im, line, vl, ttl

    anim = FuncAnimation(fig, frame, frames=len(t), blit=False)
    out = R.res / "flood_animation.gif"
    anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    log(f"results: animation of {len(t)} frames ({(t[1] - t[0]) / 3600:g}-hourly) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out
