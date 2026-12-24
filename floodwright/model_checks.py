"""Checks of the LISFLOOD-FP inputs, with a report (checks/model_report.txt) and two figures
(checks/model_overview.png, checks/model_inflows.png)."""
import math

import numpy as np
import pandas as pd

from .gauge_checks import C_DAILY, C_IV, INK, INK2, RULE, SURF
from .inflows import DT
from .lisflood import _bank_edges
from .rasters import _grid, mask_outline

KIND_COLORS = {"entry": "#2a78d6", "head": "#1f9e89", "lateral": "#eb6834"}


def analyse(cfg, dom, o, F, B):
    crs, x0, y0, res, nx, ny = _grid(dom)
    notes, facts = [], {}
    add = lambda level, kind, subject, detail="": notes.append((level, kind, subject, detail))
    mask = o["mask"] == 1
    bank, bed, width, depth = B["bank"], B["bed"], B["width"], B["depth"]
    nodes = np.array(list(bank))
    r, c = np.divmod(nodes, nx)
    dem = B["dem_filled"]
    upa = dict(zip((o["R"]["best"].row * nx + o["R"]["best"].col).astype(int), o["R"]["best"].upa_km2))
    up = np.array([upa[v] for v in nodes])

    # grids
    G = B["grids"]
    bad = {k: int((mask & ~np.isfinite(G[k])).sum()) for k in ("dem", "n")}
    if any(bad.values()):
        add("FAIL", "missing values in the active area", str(bad))
    diff = np.array([bank[v] for v in nodes]) - dem[r, c]
    facts["bank_change"] = {"median": float(np.median(diff)), "p05": float(np.percentile(diff, 5)),
                            "p95": float(np.percentile(diff, 95)), "lowered_2m": int((diff < -2).sum()),
                            "raised_2m": int((diff > 2).sum())}
    rising = sum(1 for u, v in _bank_edges(B["edges"], upa) if bank[v] > bank[u] + 1e-6)   # creek mouths may be lower
    rising_bed = sum(1 for u, v in B["edges"] if bed[v] > bed[u] + 1e-6)
    if rising or rising_bed:
        add("FAIL", "river bank or bed rising downstream", f"{rising} bank steps, {rising_bed} bed steps")
    if any(bed[v] >= bank[v] for v in nodes):
        add("FAIL", "channel bed not below the bank", "")
    # the thalweg lies about half a bankfull depth below the mean bed: a bed higher than that above the
    # lowest 10 m point of the cell means the channel is perched
    dmin = B["dem_min"][r, c]
    bd = np.array([bed[v] for v in nodes])
    dp = np.array([depth[v] for v in nodes])
    above, perched = bd > dmin, bd > dmin + 0.5 * dp + 0.25
    big = up >= 100
    facts["bed_above_lowest_point"] = {"all_pct": round(100 * above.mean(), 1), "big_pct": round(100 * above[big].mean(), 1) if big.any() else 0,
                                       "perched_pct": round(100 * perched.mean(), 1),
                                       "perched_big_pct": round(100 * perched[big].mean(), 1) if big.any() else 0}
    if big.any() and perched[big].mean() > 0.10:
        add("WARN", "channel bed more than half a depth above the lowest 10 m DEM point of the cell",
            f"{100 * perched[big].mean():.0f}% of cells draining 100 km2 or more")
    # neighbouring channel cells that are not on the same river: the solver links them
    S = set(nodes.tolist())
    E = B["edges"] | {(v, u) for u, v in B["edges"]}
    side = [(u, u + 1) for u in S if (u + 1) in S and (u % nx) < nx - 1] + [(u, u + nx) for u in S if (u + nx) in S]
    spurious = [p for p in side if p not in E]
    facts["side_links"] = len(spurious)
    if spurious:
        add("INFO", "channel cells side by side on different rivers (the solver connects them)", f"{len(spurious)} cell pairs")
    facts["profile"] = B["profile"]

    # dams: the water surface (lowest 10 m DEM points) drops 5 m or more within 3 cells just below open water
    wf = np.nan_to_num(o["lc"]["water_frac"], nan=0)
    zmin = B["dem_min"]
    dams = []
    for k, (rr, cc, oo) in B["chains"].items():
        cn = (rr * nx + cc).astype(int)
        for i in range(10, len(cn) - 4):
            up_, dn_ = np.nanmedian(zmin[rr[i - 3:i + 1], cc[i - 3:i + 1]]), np.nanmedian(zmin[rr[i + 1:i + 4], cc[i + 1:i + 4]])
            drop = up_ - dn_
            if drop >= 5 and wf[rr[i - 10:i], cc[i - 10:i]].mean() >= 0.5:
                if not any(abs(d["row"] - rr[i]) + abs(d["col"] - cc[i]) < 20 for d in dams):
                    dams.append({"row": int(rr[i]), "col": int(cc[i]), "drop_m": round(float(drop), 1),
                                 "upa_km2": round(float(upa[int(cn[i])]), 0), "lake_level_m": round(float(up_), 1)})
    facts["dams"] = dams
    for d in dams:
        add("WARN", "river runs through a dam: the reservoir is modelled as an open river (no gate operation)",
            f"cell ({d['row']},{d['col']}), {d['upa_km2']:,.0f} km2, drop {d['drop_m']} m below a lake at {d['lake_level_m']} m")

    # inflows
    P = F["points"]
    Q = F["Q"]
    if not np.isfinite(Q).all() or (Q < 0).any():
        add("FAIL", "inflow series with negative or missing values", "")
    ex = o["R"]["ends"].query("kind == 'exit'").upa_km2.sum()
    facts["area"] = {"points_km2": float(P.area_km2.sum()), "exits_km2": float(ex)}
    if abs(P.area_km2.sum() - ex) > 0.05 * ex:
        add("WARN", "inflow points do not cover the area that leaves through the exits",
            f"{P.area_km2.sum():,.0f} against {ex:,.0f} km2")
    if not all(int(v) in S for v in P.row * nx + P.col):
        add("FAIL", "inflow point not on a river cell", "")
    if (P.snapped_m > 0).any():
        add("INFO", "inflow points moved onto the nearest river cell", f"{int((P.snapped_m > 0).sum())}, up to {P.snapped_m.max():.0f} m")
    pits = B.get("pits")
    if pits is not None and len(pits):
        for p in pits.itertuples():
            add("INFO", f"closed pits deeper than {cfg['fill_pits_deeper_m']:g} m (quarries) filled to their spill level",
                f"({p.row},{p.col}) {p.area_km2:.2f} km2, {p.depth_m:.0f} m deep, {p.volume_hm3:.1f} hm3")
    for s, r in F["recs"].items():                      # gap filling must keep the USGS daily means
        vr, pr = r.get("daily_volume_ratio", np.nan), r.get("daily_peak_ratio", np.nan)
        if r["usable"] and ((np.isfinite(pr) and not 0.9 <= pr <= 1.1) or (np.isfinite(vr) and not 0.85 <= vr <= 1.15)):
            add("WARN", "gauge record on the model clock does not keep the USGS daily means",
                f"{s} {r['name'][:40]}: highest day x{pr}, all days x{vr}")
    for b in F["balance"].itertuples():
        if b.floor_used_pct > 10:
            add("WARN", "gauge balance: the other inflows above the gauge often exceed its flow",
                f"{b.gauge} {b.name[:40]}: floor used {b.floor_used_pct}% of the time ({b.floor_volume_pct}% of its volume added)")
    chk = pd.DataFrame([{k: v for k, v in x.items() if not k.startswith("_")} for x in F["checks"]])
    facts["gauge_checks"] = chk
    for x in chk.itertuples():
        cover = x.model_area_km2 / x.gauge_area_km2
        if cover >= 0.9 and not 0.8 <= x.volume_ratio <= 1.25:
            add("WARN", "inflow volume above a gauge differs from its record", f"{x.gauge} {x.name[:40]}: x{x.volume_ratio}")
        elif cover < 0.9:
            add("INFO", "gauge only partly drained by model rivers", f"{x.gauge} {x.name[:40]}: {100 * cover:.0f}% of its area")
    reg = P[P.method == "regional"].groupby("gauge").agg(points=("area_km2", "size"), area_km2=("area_km2", "sum"))
    reg = reg.join(pd.Series({s: r["name"] for s, r in F["recs"].items()}, name="name")).sort_values("area_km2", ascending=False)
    facts["regional"] = reg
    if len(reg):
        add("INFO", "inflows copied from a gauge on another stream (scaled by area)",
            f"{int(reg.points.sum())} points, {reg.area_km2.sum():,.0f} km2, from {len(reg)} gauges")
    # small streams whose flow comes mostly from records whose peaks are daily means (their peaks are too low)
    daily_like = {s for s, r in F["recs"].items() if r["kind"] in ("dv", "iv+dv (peak from daily)")}
    def daily_share(p):
        if p.method != "regional":
            return 1.0 if p.gauge in daily_like else 0.0
        return sum(float(w) for s, w in (x.split(":") for x in p.donors.split()) if s in daily_like)
    sh = np.array([daily_share(p) for p in P.itertuples()])
    weak = (sh > 0.5) & (P.area_km2.values < 500)
    facts["daily_peak_points"] = int(weak.sum())
    if weak.any():
        add("WARN", "small streams whose flow comes mostly from records with daily-mean peaks (their peaks are too low)",
            f"{int(weak.sum())} points, {P.area_km2.values[weak].sum():,.0f} km2")

    # rain on the grid
    if cfg.get("kind", "fluvial") != "fluvial":
        rm = B["meta"].get("rain") or {}
        st = rm.get("infiltration") or {}
        if not rm or not rm.get("total_mm"):
            add("FAIL", "rain run without rain", str(rm.get("source")))
        add("INFO", "rain on the grid (one series for the whole grid)",
            f"{rm.get('total_mm')} mm in {rm.get('hours')} h, largest hour {rm.get('max_mm_h')} mm: {rm.get('source')}")
        add("INFO", "infiltration: constant rate wherever water stands (no initial loss)",
            f"median {st.get('median_mm_h', np.nan):.2f} mm/h, mean {st.get('mean_mm_h', np.nan):.2f} mm/h; "
            f"paved {st.get('paved_mean_pct', np.nan):.0f}% on average; factor x{rm.get('infiltration_factor', 1)}")
        if not rm.get("drain_rate_mm_h"):
            add("INFO", "no storm drainage", "paved surfaces lose nothing; frequent rain floods are overstated in towns")
        if cfg["kind"] == "combined":
            add("INFO", "combined run: river inflows keep only the flow from outside the active area",
                f"{100 * F['Q'].sum() / max(F['Q_fluvial'].sum(), 1e-9):.1f}% of the fluvial inflow volume")
        add("INFO", "free outflows on the edge of the active area", str(B["meta"]["outflows"].get("edge", 0)))

    # starting water, outflows, sections, time step
    vol_bf = sum(width[v] * res * (bank[v] - bed[v]) for v in nodes)
    vol0 = sum(width[v] * res * B["h0"][v] for v in nodes)
    facts["start"] = {"bankfull_hm3": vol_bf / 1e6, "start_hm3": vol0 / 1e6, "first_day_inflow_hm3": float(Q[:, :97].sum() * DT / 1e6),
                      "cells_full": int(sum(1 for v in nodes if B["h0"][v] >= bank[v] - bed[v] - 1e-6))}
    O = B["outflows"]
    facts["outflows"] = {"river": int((O.kind == "river").sum()), "floodplain": int((O.kind == "floodplain").sum())}
    flow_g = [s for s in B["stage"][B["stage"].river_cell].site if F["recs"].get(s, {}).get("usable")]
    facts["sections"] = {"possible": len(flow_g), "written": len(B["sections"])}
    if len(B["sections"]) < len(flow_g):
        add("INFO", "gauges with flow but no clean discharge section", ", ".join(sorted(set(flow_g) - set(B["sections"].site if len(B["sections"]) else []))))
    dmax = max(bank[v] - bed[v] for v in nodes) + 2.0
    dt_cfl = 0.7 * res / math.sqrt(9.81 * dmax)
    facts["time_step"] = {"cfl_s": dt_cfl, "steps": F["t"][-1] / dt_cfl}
    if cfg["start_water"] != "normal":
        add("INFO", "rivers start empty", "the first part of the run fills them")
    return facts, notes, chk


def report(cfg, dom, o, F, B, facts, notes, chk, log=print):
    crs, x0, y0, res, nx, ny = _grid(dom)
    out = cfg["workdir"] / "checks"
    out.mkdir(exist_ok=True)
    n = {k: sum(1 for x in notes if x[0] == k) for k in ("FAIL", "WARN", "INFO")}
    m, f = B["meta"], facts
    P = F["points"]
    lines = [f"LISFLOOD-FP input check: {cfg['name']}", "",
             f"Model: {B['dir'] / (cfg['name'] + '.par')}",
             f"Period: {F['t0']:%Y-%m-%d %H:%M} UTC + {m['sim_time_s'] / 86400:g} days; grid {nx} x {ny} cells of {res:g} m; "
             f"{int(o['mask'].sum()):,} active cells; {m['river_cells']:,} river cells (subgrid channels)",
             f"Inflows: {m['inflow_points']} points in {m['inflow_cells']} cells; outflows: {m['outflows']['river']} river exits, "
             f"{m['outflows']['floodplain']} floodplain cells; {m['stage_points']} stage points; {m['sections']} discharge sections", "",
             f"Result: {n['FAIL']} FAIL, {n['WARN']} WARN, {n['INFO']} INFO", ""]
    short, full = [], []
    for level in ("FAIL", "WARN", "INFO"):
        for kind in dict.fromkeys(x[1] for x in notes if x[0] == level):
            items = [(s, d) for k, kd, s, d in notes if k == level and kd == kind]
            short.append(f"{level:4s} {kind}: {len(items)}")
            full += [short[-1]] + [f"       {s}  {d}".rstrip() for s, d in items]
    bc, st, ts = f["bank_change"], f["start"], f["time_step"]
    body = ["", "Measurements",
            f"  river bank level minus the cell-mean DEM: median {bc['median']:+.2f} m, 5-95% {bc['p05']:+.1f} to {bc['p95']:+.1f} m; "
            f"{bc['lowered_2m']} cells lowered and {bc['raised_2m']} raised by more than 2 m",
            f"  channel bed above the lowest 10 m DEM point in the cell: {f['bed_above_lowest_point']['all_pct']}% of river cells "
            f"({f['bed_above_lowest_point']['big_pct']}% of those draining 100 km2 or more); more than half a bankfull depth above it: "
            f"{f['bed_above_lowest_point']['perched_pct']}% ({f['bed_above_lowest_point']['perched_big_pct']}%)",
            f"  river bank profile: {f['profile']}",
            f"  channel water at the start: {st['start_hm3']:.1f} hm3 of {st['bankfull_hm3']:.1f} hm3 bankfull "
            f"({st['cells_full']} cells start full, e.g. lakes); inflow on the first day {st['first_day_inflow_hm3']:.1f} hm3",
            f"  inflow points cover {f['area']['points_km2']:,.0f} km2; rivers leave the active area draining {f['area']['exits_km2']:,.0f} km2",
            f"  time step from the wave speed in the deepest channel: about {ts['cfl_s']:.1f} s, so about {ts['steps'] / 1e3:,.0f} thousand steps",
            f"  river cells side by side on different rivers: {f['side_links']} pairs"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 44):
        k = P.groupby(["kind", "method"]).agg(points=("area_km2", "size"), area_km2=("area_km2", "sum"),
                                              peak_sum_m3s=("peak_m3s", "sum"), volume_hm3=("volume_hm3", "sum")).round(1)
        body += ["", "Inflow points by kind and how their flow was made:", k.to_string()]
        e = P[P.kind == "entry"].sort_values("area_km2", ascending=False)
        body += ["", "Rivers entering the active area:",
                 e[["row", "col", "area_km2", "method", "gauge", "gauge_km", "peak_m3s", "volume_hm3", "q0_m3s"]].round(1).to_string(index=False)]
        body += ["", "Gauge balance (the gauge's flow minus the other inflows above it, shared among the points):",
                 F["balance"].to_string(index=False)]
        body += ["", "Everything the model receives above each gauge (moved by the travel time) against the gauge record:",
                 chk.to_string(index=False)]
        if len(f["regional"]):
            body += ["", "Gauges lending their flow to other streams (regional):", f["regional"].round(1).to_string()]
        rec = pd.DataFrame([{"site": s, **{k: v for k, v in r.items() if k not in ("q", "lon", "lat", "tz_h")}} for s, r in F["recs"].items()])
        body += ["", "Gauge flow records on the model clock (obs = measured 15-minute values; daily = gaps filled from daily means):",
                 rec.to_string(index=False)]
        if f["dams"]:
            body += ["", "Dams found on the model rivers:", pd.DataFrame(f["dams"]).to_string(index=False)]
        body += ["", "Outflows (river exits; floodplain cells beside them):",
                 B["outflows"].query("kind == 'river'")[["row", "col", "upa_km2", "width_m", "bank_m", "slope"]].round(5).to_string(index=False)]
        if len(B["sections"]):
            body += ["", "Discharge sections:", B["sections"].to_string(index=False)]
    (out / f"model_report{cfg['tag']}.txt").write_text("\n".join(lines + full + body), encoding="utf-8")
    log("\n".join(lines + short))
    log(f"checks: full report in {out / ('model_report' + cfg['tag'] + '.txt')}")
    return n


def _main_river(B, nx, upa):
    """Cells of the largest river, from its upstream end to the exit."""
    O = B["outflows"]
    ex = O[O.kind == "river"].sort_values("upa_km2").iloc[-1]
    preds = {}
    for u, v in B["edges"]:
        preds.setdefault(v, []).append(u)
    path, v = [int(ex.cell)], int(ex.cell)
    while preds.get(v):
        u = max(preds[v], key=lambda u: upa.get(u, 0))
        if u in path or upa.get(u, 0) < 0.5 * upa.get(v, 0):   # where the big river enters, do not climb a creek
            break
        path.append(u)
        v = u
    return path[::-1]


def figure(cfg, dom, o, F, B, chk, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9})
    crs, x0, y0, res, nx, ny = _grid(dom)
    ext = [x0 / 1000, (x0 + nx * res) / 1000, (y0 - ny * res) / 1000, y0 / 1000]
    mask = o["mask"] == 1
    best = o["R"]["best"]
    upa = dict(zip((best.row * nx + best.col).astype(int), best.upa_km2))
    P, O = B["points"], B["outflows"]
    times = (F["t0"] + pd.to_timedelta(F["t"], unit="s")).tz_localize(None)

    fig = plt.figure(figsize=(17, 11.5), facecolor=SURF)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.32, wspace=0.18, left=0.04, right=0.975, top=0.93, bottom=0.07)

    # (a) map
    ax = fig.add_subplot(gs[:, 0])
    ax.set_facecolor(SURF)
    d = np.where(mask, B["dem_filled"], np.nan)
    ls = LightSource(azdeg=315, altdeg=45)
    cmap = LinearSegmentedColormap.from_list("g", ["#f4f3ef", "#cfcdc4"])
    vmin, vmax = np.nanpercentile(d, [1, 99])
    rgb = ls.shade(np.nan_to_num(d, nan=vmin), cmap=cmap, vert_exag=5, blend_mode="soft", vmin=vmin, vmax=vmax, dx=res, dy=res)
    rgb[~mask] = matplotlib.colors.to_rgba(SURF)
    ax.imshow(rgb, extent=ext, interpolation="nearest")
    for geom in mask_outline(o["mask"], o["transform"], crs).boundary.explode(index_parts=False):
        xs, ys = geom.xy
        ax.plot(np.asarray(xs) / 1000, np.asarray(ys) / 1000, color="#9a9992", lw=0.6)
    xy = lambda v: ((x0 + (v % nx + 0.5) * res) / 1000, (y0 - (v // nx + 0.5) * res) / 1000)
    for u, v in B["edges"]:
        (a1, b1), (a2, b2) = xy(u), xy(v)
        w = 0.4 + 1.6 * min(1.0, math.log10(max(upa.get(v, 25), 25) / 25) / 3)
        ax.plot([a1, a2], [b1, b2], color=C_IV, lw=w, solid_capstyle="round")
    peak = P.groupby("bdy").agg(peak=("peak_m3s", "sum"), kind=("kind", "first"), x=("x", "first"), y=("y", "first"))
    for kind, mk in (("lateral", "o"), ("head", "o"), ("entry", "D")):
        s = peak[peak.kind == kind]
        ax.scatter(s.x / 1000, s.y / 1000, s=np.clip(np.sqrt(s.peak) * 2.2, 6, 260), marker=mk, color=KIND_COLORS[kind],
                   edgecolor="white", lw=0.6, zorder=5, alpha=0.9)
    rv, fp = O[O.kind == "river"], O[O.kind == "floodplain"]
    ax.scatter(fp.x / 1000, fp.y / 1000, s=7, marker="s", color=INK2, lw=0, zorder=6)
    ax.scatter(rv.x / 1000, rv.y / 1000, s=70, marker="v", color=INK, edgecolor="white", lw=0.8, zorder=7)
    for sct in B["sections"].itertuples():
        if sct.dir in ("E", "W"):
            ax.plot([sct.x / 1000] * 2, [sct.y / 1000, (sct.y - (sct.cells - 1) * res) / 1000], color=INK, lw=1.6, zorder=8)
        else:
            ax.plot([sct.x / 1000, (sct.x + (sct.cells - 1) * res) / 1000], [sct.y / 1000] * 2, color=INK, lw=1.6, zorder=8)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal"); ax.tick_params(labelsize=7)
    ax.set_title("Model rivers, inflows (size = peak flow) and outflows", loc="left", fontweight="bold")
    ax.set_xlabel("UTM easting (km)"); ax.set_ylabel("UTM northing (km)")
    ax.legend(handles=[Line2D([], [], color=C_IV, lw=1.5, label="Subgrid channel (wider = larger)"),
                       Line2D([], [], ls="", marker="D", color=KIND_COLORS["entry"], ms=7, label="Inflow: river entering"),
                       Line2D([], [], ls="", marker="o", color=KIND_COLORS["head"], ms=6, label="Inflow: stream head"),
                       Line2D([], [], ls="", marker="o", color=KIND_COLORS["lateral"], ms=6, label="Inflow: local area along a reach"),
                       Line2D([], [], ls="", marker="v", color=INK, ms=8, label="Outflow: river exit (free)"),
                       Line2D([], [], ls="", marker="s", color=INK2, ms=4, label="Outflow: floodplain cell"),
                       Line2D([], [], color=INK, lw=1.6, label="Discharge section at a gauge"),
                       Line2D([], [], color="#9a9992", lw=0.7, label="Active area")],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=8)

    # (b) long profile of the largest river
    ax = fig.add_subplot(gs[0, 1])
    path = _main_river(B, nx, upa)
    km = np.arange(len(path)) * res / 1000
    pr_, pc_ = np.divmod(np.array(path), nx)
    ax.plot(km, B["dem_filled"][pr_, pc_], color="#c9c8c2", lw=0.8, label="Cell-mean DEM (90 m)")
    ax.plot(km, B["dem_min"][pr_, pc_], color="#9a9992", lw=0.8, ls=":", label="Lowest 10 m DEM point in the cell")
    bk = np.array([B["bank"][v] for v in path])
    bd = np.array([B["bed"][v] for v in path])
    ws = bd + np.array([B["h0"][v] for v in path])
    ax.fill_between(km, bd, ws, color="#cfe0f6", lw=0, label="Water at the start")
    ax.plot(km, bk, color=INK, lw=1.3, label="Model bank level")
    ax.plot(km, bd, color=C_IV, lw=1.3, label="Model channel bed")
    st = B["stage"].set_index("cell")
    for i, v in enumerate(path):
        if v in st.index:
            g = st.loc[[v]].iloc[0]
            ax.axvline(km[i], color=RULE, lw=0.8, zorder=0)
            ax.text(km[i], bk.max() + 1, g.site, rotation=90, fontsize=6.5, color=INK2, ha="center", va="bottom")
    ax.set_xlabel(f"Distance along the largest river from where it enters the model (km)")
    ax.set_ylabel("Elevation (m NAVD88)")
    ax.set_title(f"Largest river: {upa.get(path[0], 0):,.0f} to {upa.get(path[-1], 0):,.0f} km² drainage", loc="left", fontweight="bold")
    ax.set_ylim(bd.min() - 3, bk.max() + 12)
    ax.grid(color=RULE, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=7.5, ncol=2)

    # (c) inflows through time, by kind
    ax = fig.add_subplot(gs[1, 1])
    P, Q = B["points"].reset_index(drop=True), B["Q"]
    base = np.zeros(len(times))
    for kind in ("entry", "head", "lateral"):
        q = Q[(P.kind == kind).values].sum(axis=0)
        ax.fill_between(times, base, base + q, color=KIND_COLORS[kind], lw=0, alpha=0.85,
                        label=f"{ {'entry': 'Rivers entering', 'head': 'Stream heads', 'lateral': 'Local areas along reaches'}[kind]} "
                              f"({(P.kind == kind).sum()} points, {P.area_km2[P.kind == kind].sum():,.0f} km²)")
        base = base + q
    big = P[P.kind == "entry"].sort_values("area_km2").iloc[-1]
    ax.plot(times, Q[int(big.name)], color=INK, lw=1.0, label=f"Largest entry alone ({big.area_km2:,.0f} km², {big.method} at {big.gauge})")
    ax.set_ylabel("Inflow to the model (m³/s)")
    ax.set_title("Inflow series written to the .bdy file", loc="left", fontweight="bold")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(color=RULE, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax.set_xlim(times[0], times[-1])
    fig.suptitle(f"LISFLOOD-FP inputs for {cfg['name']} ({res:g} m, subgrid channels)", x=0.04, ha="left", fontsize=12, fontweight="bold")
    p1 = cfg["workdir"] / "checks" / f"model_overview{cfg['tag']}.png"
    fig.savefig(p1, dpi=120, facecolor=SURF)
    plt.close(fig)

    # gauge balance small multiples
    C = [x for x in F["checks"]]
    C.sort(key=lambda x: -x["gauge_area_km2"])
    n = len(C)
    if n:
        cols = 3
        rows = math.ceil(n / cols)
        fig, axs = plt.subplots(rows, cols, figsize=(16, 3.1 * rows + 0.9), facecolor=SURF, squeeze=False)
        for ax, x in zip(axs.ravel(), C):
            ax.plot(times, x["_obs"], color=INK, lw=1.0, label="Gauge record (gaps filled)")
            ax.plot(times, x["_model"], color=C_IV, lw=1.0, label="Model inflows above it, moved to the gauge")
            ax.set_title(f"{x['gauge']} {x['name'][:42].title()}", loc="left", fontsize=8.5, fontweight="bold")
            ax.text(0.99, 0.95, f"{x['record']}; {'balanced here' if x['balanced_here'] else 'not balanced here'}\n"
                                f"volume x{x['volume_ratio']}, peak x{x['peak_ratio']} ({x['compared_as']})\n"
                                f"model area {x['model_area_km2']:,.0f} of {x['gauge_area_km2']:,.0f} km²",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2, zorder=5,
                    bbox=dict(facecolor=SURF, edgecolor="none", alpha=0.85, pad=1.5))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax.grid(color=RULE, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(times[0], times[-1]); ax.set_ylabel("m³/s"); ax.tick_params(labelsize=7)
        for ax in axs.ravel()[n:]:
            ax.set_visible(False)
        h, l = axs.ravel()[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
        fig.suptitle("Inflows against the gauges inside the model", x=0.03, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        p2 = cfg["workdir"] / "checks" / f"model_inflows{cfg['tag']}.png"
        fig.savefig(p2, dpi=110, facecolor=SURF)
        plt.close(fig)
    log(f"checks: figures saved to {p1} and model_inflows.png")


def run(cfg, dom, o, F, B, log=print):
    facts, notes, chk = analyse(cfg, dom, o, F, B)
    n = report(cfg, dom, o, F, B, facts, notes, chk, log)
    figure(cfg, dom, o, F, B, chk, log)
    return n
