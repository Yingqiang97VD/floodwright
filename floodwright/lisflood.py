"""LISFLOOD-FP input files (subgrid-channel solver) on the model grid.

Writes <workdir>/model/
  <name>.par             run settings; t = 0 is the scenario start, 00:00 UTC
  dem.asc                ground: mean of the 10 m DEM in each cell; on river cells the bank level
  width.asc, bed.asc     river channels: rectangular, bankfull width and depth of Bieger et al. (2015)
  manning.asc            floodplain Manning's n (land cover)
  start.asc              water level at t = 0: each river at the normal depth of its starting flow
  <name>.bci, <name>.bdy inflows (QVAR every 15 minutes, written as m3/s divided by the cell width, because
                         LISFLOOD-FP multiplies point inflows by dx on a projected grid) and outflows (FREE)
  <name>.stage           water depth at every gauge in the active area
  <name>.gauge           discharge across a section at every gauge with a flow record
  inflows.csv, outflows.csv, stage_points.csv, sections.csv, gauge_records.csv, model.json

River cells
  bank  the lower quartile of the cell-mean DEM over 13 cells along the river (on wide rivers, of the land
        beside the river), made never to rise downstream over the network except at the mouth of a much
        smaller tributary, then a 5-cell running mean (and again never rising)
  bed   bank minus bankfull depth, never rising downstream
"""
import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from .inflows import DT
from .rasters import _grid

NODATA = -9999.0


# ---------------------------------------------------------------- river network on the grid
def _chains(R, mask):
    """Active cells of every reach, upstream to downstream, with their position along the trace."""
    out = {}
    for k, g in R["cells"].groupby("reach", sort=False):
        g = g.sort_values("order")
        keep = mask[g.row.values, g.col.values] == 1
        out[k] = (g.row.values[keep], g.col.values[keep], np.arange(len(g))[keep])
    return out


def _edges(chains, nx, upa=None):
    """Downstream links between river cells. A trace can come back to a cell it has already passed: a
    step back and forth at a corner, or the neck of a tight meander bend. No link is made into such a
    cell (and none that reverses an existing link), so the links never form a loop; the cells stay."""
    E = set()
    order = sorted(chains, key=lambda k: -(upa.get(k, 0) if upa else 0))   # large rivers first
    for k in order:
        r, c, o = chains[k]
        seen = set()
        for i in range(len(r)):
            u = int(r[i] * nx + c[i])
            if i + 1 < len(r) and o[i + 1] == o[i] + 1 and abs(r[i + 1] - r[i]) + abs(c[i + 1] - c[i]) == 1:
                v = int(r[i + 1] * nx + c[i + 1])
                if v not in seen and v != u and (v, u) not in E:
                    E.add((u, v))
            seen.add(u)
    return E


def _never_rising(val, edges):
    """Lower values so that none rises from a cell to the next one downstream (cycles end up level)."""
    succ, indeg = {}, {v: 0 for v in val}
    for u, v in edges:
        succ.setdefault(u, []).append(v)
        indeg[v] += 1
    order, stack = [], [v for v, d in indeg.items() if d == 0]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in succ.get(u, []):
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    seen = set(order)
    order += sorted((v for v in val if v not in seen), key=lambda v: -val[v])
    pos = {v: i for i, v in enumerate(order)}
    E = sorted(edges, key=lambda e: pos[e[0]])
    changed = 0
    for _ in range(100):
        n = 0
        for u, v in E:
            if val[v] > val[u]:
                val[v] = val[u]
                n += 1
        changed += n
        if n == 0:
            break
    return val, changed, len(val) - len(seen)


def _bank_edges(edges, upa):
    """The links along which the bank must not rise: all but the mouth of a much smaller tributary. A
    creek mouth is often lower than the bank of the river it joins, and must not pull that bank down."""
    if not upa:
        return set(edges)
    return {(u, v) for u, v in edges if not upa.get(u, 0.0) < 0.5 * upa.get(v, 0.0)}


def _land_bank(chains, wf, mask, dem, owner, nx, width=None, res=None, radius=3, q=0.1):
    """Bank level of wide rivers, where the cell-mean DEM is mostly the water surface rather than the top of
    the bank: the low 10% of the land cells (open water below 0.2, not river) within `radius` cells, then the
    lower quartile over 13 cells along the river. A cell counts as wide river when its channel is at least
    half a cell wide, or when open water covers half of it or of a neighbour along the river (a 4-connected
    river line steps through corner cells that hold little water)."""
    river = np.zeros(mask.shape, bool)
    rr, cc = np.divmod(np.array(list(owner)), nx)
    river[rr, cc] = True
    w = np.nan_to_num(wf)
    land = mask & ~river & (w < 0.2)
    out = {}
    for k, (r, c, o) in chains.items():
        if len(r) == 0:
            continue
        nodes = (r * nx + c).astype(int)
        wide = pd.Series(w[r, c]).rolling(5, center=True, min_periods=1).max().values >= 0.5
        if width is not None and res:
            wide |= np.array([width.get(int(v), 0.0) >= 0.5 * res for v in nodes])
        if not wide.any():
            continue
        lv = np.full(len(r), np.nan)
        for i in range(len(r)):
            r0, c0 = max(r[i] - radius, 0), max(c[i] - radius, 0)
            sel = land[r0:r[i] + radius + 1, c0:c[i] + radius + 1]
            if sel.sum() >= 3:
                lv[i] = np.quantile(dem[r0:r[i] + radius + 1, c0:c[i] + radius + 1][sel], q)
        lr = pd.Series(lv).rolling(13, center=True, min_periods=1).quantile(0.25).values
        for i in range(len(r)):
            node = int(r[i] * nx + c[i])
            if wide[i] and owner.get(node) == k and np.isfinite(lr[i]):
                out[node] = float(lr[i])
    return out


def river_profile(R, mask, dem, dem_min, depth, nx, owner, wf=None, upa=None, width=None, res=None):
    chains = _chains(R, mask)
    reach_upa = R["cells"].groupby("reach").upa_km2.max().to_dict()
    edges = _edges(chains, nx, reach_upa)
    bank_edges = _bank_edges(edges, upa)
    # bank: lower quartile of the cell means over 13 cells. In a narrow valley the 90 m mean includes the
    # valley sides, so the bank is also kept within 1.5 bankfull depths of the lowest 10 m points (their
    # median over 13 cells, so that a quarry or pit beside the river does not count): the thalweg lies
    # about half a depth below the mean bed
    low, cap = {}, {}
    for k, (r, c, o) in chains.items():
        if len(r) == 0:
            continue
        z = pd.Series(dem[r, c]).rolling(13, center=True, min_periods=1).quantile(0.25).values
        m = pd.Series(dem_min[r, c]).rolling(13, center=True, min_periods=1).median().values
        for i in range(len(r)):
            node = int(r[i] * nx + c[i])
            if owner.get(node) == k and node not in low:
                low[node], cap[node] = float(z[i]), float(m[i])
    for node in owner:                                 # cells whose owner reach is not active there (rare)
        low.setdefault(node, float(dem[node // nx, node % nx]))
    capped = 0
    for node, lo in cap.items():
        if np.isfinite(lo) and low[node] > lo + 1.5 * depth[node]:
            low[node] = float(lo + 1.5 * depth[node])
            capped += 1
    land = _land_bank(chains, wf, mask, dem, owner, nx, width, res) if wf is not None else {}
    raised = [land[v] - low[v] for v in land if land[v] > low[v]]
    for v, z in land.items():                          # mostly-water cells: bank from the land beside the river
        low[v] = max(low[v], z)
    bank, n1, cyc = _never_rising(dict(low), bank_edges)
    sm = dict(bank)
    for k, (r, c, o) in chains.items():
        if len(r) == 0:
            continue
        nodes = (r * nx + c).astype(int)
        z = pd.Series([bank[int(v)] for v in nodes]).rolling(5, center=True, min_periods=1).mean().values
        for i, v in enumerate(nodes):
            if owner.get(int(v)) == k:
                sm[int(v)] = float(z[i])
    bank, n2, _ = _never_rising(sm, bank_edges)
    return bank, chains, edges, {"capped_near_lowest_point": capped, "lowered_by_network": n1,
                                 "lowered_after_smoothing": n2, "cells_in_cycles": cyc,
                                 "wide_cells_from_land": len(land), "wide_cells_raised": len(raised),
                                 "wide_raise_median_m": round(float(np.median(raised)), 2) if raised else 0.0,
                                 "tributary_mouths_free": len(edges) - len(bank_edges)}


def _normal_depth(q, w, n, s, dmax):
    """Depth of uniform flow q (m3/s) in a rectangular channel (width w, Manning n, slope s), capped at dmax."""
    if q <= 0:
        return 0.0
    cap = lambda h: w * h * (w * h / (w + 2 * h)) ** (2 / 3) * math.sqrt(s) / n
    if cap(dmax) <= q:
        return dmax
    lo, hi = 0.0, dmax
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cap(mid) < q else (lo, mid)
    return 0.5 * (lo + hi)


def _slope_along(chain_nodes, bank, i, k, res):
    a, b = max(0, i - k), min(len(chain_nodes) - 1, i + k)
    if b == a:
        return 0.0
    return (bank[chain_nodes[a]] - bank[chain_nodes[b]]) / ((b - a) * res)


def _section(chain, k0, steps, mask, half, ny, nx):
    """A straight line of 2*half+1 cell faces across the river that river lines cross exactly once."""
    for off in sorted(range(-25, 26), key=abs):
        k = k0 + off
        if not 0 <= k < len(chain) - 1:
            continue
        a, b = chain[k], chain[k + 1]
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            continue
        if a[0] == b[0]:                                   # flow east or west: section runs north-south
            rows = range(a[0] - half, a[0] + half + 1)
            face = max(a[1], b[1])
            if rows[0] < 0 or rows[-1] >= ny or not all(mask[r, a[1]] and mask[r, b[1]] for r in rows):
                continue
            n = sum(1 for u, v in steps if u[0] == v[0] and u[0] in rows and max(u[1], v[1]) == face)
            if n == 1:
                return {"index": k, "dir": "E" if b[1] > a[1] else "W", "start": (rows[0], a[1])}
        else:                                              # flow north or south: section runs west-east
            cols = range(a[1] - half, a[1] + half + 1)
            face = max(a[0], b[0])
            if cols[0] < 0 or cols[-1] >= nx or not all(mask[a[0], c] and mask[b[0], c] for c in cols):
                continue
            n = sum(1 for u, v in steps if u[1] == v[1] and u[1] in cols and max(u[0], v[0]) == face)
            if n == 1:
                return {"index": k, "dir": "S" if b[0] > a[0] else "N", "start": (a[0], cols[0])}
    return None


def _spill_levels(z, active):
    """Priority-flood depression filling (Barnes et al. 2014) seeded from the edge of the active area,
    4-connected like the solver: the level at which water in each cell would spill out."""
    import heapq
    from scipy import ndimage
    ny, nx = z.shape
    f = np.where(active, z, np.nan)
    done = ~active
    edge = active & ~ndimage.binary_erosion(active, border_value=0)
    heap = [(float(f[r, c]), int(r), int(c)) for r, c in zip(*np.nonzero(edge))]
    heapq.heapify(heap)
    done = done | edge
    while heap:
        h, r, c = heapq.heappop(heap)
        for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= rr < ny and 0 <= cc < nx and not done[rr, cc]:
                done[rr, cc] = True
                v = f[rr, cc] if f[rr, cc] > h else h
                f[rr, cc] = v
                heapq.heappush(heap, (v, rr, cc))
    return f


def fill_deep_pits(z, active, min_depth, x0, y0, res):
    """Raise every closed pit deeper than min_depth (quarries) to its spill level. Shallow hollows
    (sinkholes, ponds) stay. Returns the new grid and a table of the pits filled."""
    from scipy import ndimage
    f = _spill_levels(z, active)
    d = np.where(active, f - z, 0.0)
    lab, n = ndimage.label(d > 1e-6)
    if not n:
        return z, pd.DataFrame()
    idx = np.arange(1, n + 1)
    deep = ndimage.maximum(d, lab, idx)
    rows, out = [], z.copy()
    for k in idx[deep > min_depth]:
        w = lab == k
        out[w] = f[w]
        r, c = np.argwhere(w)[d[w].argmax()]
        rows.append({"row": int(r), "col": int(c), "x": x0 + (c + 0.5) * res, "y": y0 - (r + 0.5) * res,
                     "cells": int(w.sum()), "area_km2": round(w.sum() * res * res / 1e6, 3), "spill_m": round(float(f[r, c]), 2),
                     "lowest_m": round(float(z[r, c]), 2), "depth_m": round(float(d[w].max()), 1),
                     "volume_hm3": round(float(d[w].sum()) * res * res / 1e6, 2)})
    return out, pd.DataFrame(rows).sort_values("volume_hm3", ascending=False).reset_index(drop=True)


def channel_bed_start(bank, depth0, factor, edges, width, q0, slope, n, start_water):
    """Channel depth (factor x bankfull depth), bed (bank minus that depth, never rising downstream) and the
    starting depth (normal depth of the starting flow, never above the bank)."""
    depth = {v: factor * depth0[v] for v in bank}
    bed, nbed, _ = _never_rising({v: bank[v] - depth[v] for v in bank}, edges)
    h0 = {v: (_normal_depth(q0[v], width[v], n, slope[v], bank[v] - bed[v]) if start_water == "normal" else 0.0)
          for v in bank}
    return depth, bed, h0, nbed


def snapshot_interval_s(cfg, sim_s=None):
    """Depth maps are written every save_interval_h, or every animation_interval_h when that is shorter; a short
    run (a design storm) gets at least about 48 frames, but no snapshot closer than 15 minutes."""
    h = [float(cfg["save_interval_h"])]
    if cfg.get("animation_interval_h"):
        h.append(float(cfg["animation_interval_h"]))
        if sim_s:
            h.append(max(0.25, math.floor(sim_s / 3600 / 48 * 4) / 4))
    return min(h) * 3600


def par_text(name, sim, save, n, start_water, base="", dirroot="results", bed="bed.asc", start="start.asc", rain=False,
             infil=None):
    """Run settings. `base` is the path from the run folder to the shared model files (calibration runs).
    rain: also the rain series (<name>.rain, mm/h, uniform) and the infiltration grid (infiltration.asc, mm/h)."""
    st = f"startfile        {start}\nstartelev\n" if start_water == "normal" else ""
    # routing: LISFLOOD-FP's scheme for thin rain-fed flow on steep ground (water-surface slope above 0.1 moves at
    # 0.1 m/s). Without it the subgrid solver loses about 9% of the rain (tested on Nashville: the water balance
    # misses 8.8% of the rain without routing, 1.0% with it; 0.0% without subgrid channels)
    rn = (f"rainfall         {base}{name}.rain\ninfilfile        {infil or base + 'infiltration.asc'}\nrouting\n"
          if rain else "")
    return (f"DEMfile          {base}dem.asc\nresroot          {name}\ndirroot          {dirroot}\nsim_time         {sim:.0f}\n"
            f"initial_tstep    10\nmassint          900\nsaveint          {save:.0f}\n"
            f"SGCwidth         {base}width.asc\nSGCbank          {base}dem.asc\nSGCbed           {bed}\nSGCn             {n:g}\n"
            f"manningfile      {base}manning.asc\nfpfric           0.06\n{st}{rn}"
            f"bcifile          {base}{name}.bci\nbdyfile          {base}{name}.bdy\nstagefile        {base}{name}.stage\n"
            f"gaugefile        {base}{name}.gauge\nelevoff\n")


def write_variant(cfg, B, out_dir, depth_factor, n, sim, label=""):
    """A calibration run sharing the model files: its own bed, start and settings in out_dir (inside model/)."""
    name = cfg["name"]
    md = B["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    m = B["meta"]["grid"]
    x0, y0, res, nx = m["x_min"], m["y_max"], m["resolution_m"], m["nx"]
    _, bed, h0, _ = channel_bed_start(B["bank"], B["depth0"], depth_factor, B["edges"], B["width"], B["q0"], B["slope"],
                                      n, cfg["start_water"])
    rr, cc = np.divmod(np.array(list(B["bank"])), nx)
    gb = np.full_like(B["grids"]["bed"], NODATA)
    gb[rr, cc] = [bed[v] for v in B["bank"]]
    _asc(out_dir / "bed.asc", gb, "%.3f", x0, y0, res)
    gs = np.full_like(gb, NODATA)
    wet = np.array([h0[v] > 0 for v in B["bank"]])
    gs[rr[wet], cc[wet]] = [bed[v] + h0[v] for v, w in zip(B["bank"], wet) if w]
    _asc(out_dir / "start.asc", gs, "%.3f", x0, y0, res)
    base = "/".join([".."] * len(out_dir.relative_to(md).parts)) + "/"
    (out_dir / f"{name}.par").write_text(f"# calibration run {label}: channel depth x{depth_factor:g}, channel n {n:g}\n"
                                         + par_text(name, sim, sim, n, cfg["start_water"], base=base))
    return out_dir / f"{name}.par"


def _asc(path, a, fmt, x0, y0, res):
    ny, nx = a.shape
    hdr = (f"ncols         {nx}\nnrows         {ny}\nxllcorner     {x0:.3f}\nyllcorner     {y0 - ny * res:.3f}\n"
           f"cellsize      {res:g}\nNODATA_value  {NODATA:g}")
    np.savetxt(path, a, fmt=fmt, header=hdr, comments="")


def write_rain_inputs(cfg, dom, o, F, river_cells, md, sim, log=print):
    """Rain series (<name>.rain) and infiltration grid (infiltration.asc) of a pluvial or combined run."""
    from . import rain
    crs, x0, y0, res, nx, ny = _grid(dom)
    name = cfg["name"]
    Hr = rain.get_hourly(cfg, dom, o["mask"], log)
    sc = cfg["scenario"]
    p = cfg["pluvial"]
    if sc.get("type") == "design":
        Fq = rain.frequency(cfg, Hr, log)
        T, D = float(sc["return_period"]), int(p["storm_duration_h"])
        hourly = rain.nested_storm(Fq, T, D)
        what = (f"{T:g}-year nested storm of {D} h from the NLDAS-2 rain frequency "
                f"({Fq['years'][0]}-{Fq['years'][-1]}{', point values' if p.get('point_rainfall', True) else ''})")
        table = rain.ddf_table(Fq, periods=(T,), durations=sorted({1, 2, 3, 6, 12, 24, 48, D}))
        rain_info = {"return_period": T, "storm_duration_h": D, "depths_mm": {int(d): float(v) for d, v in table.iloc[:, 0].items()}}
    else:
        hourly = rain.event_series(cfg, Hr, F["t0"], sim)
        what = "NLDAS-2 hourly precipitation, mean over the active area"
        rain_info = {}
    rain.write_rain(md / f"{name}.rain", hourly, comment=what)
    rate, st = rain.infiltration_grid(cfg, dom, o, river_cells, log)
    g = np.where(np.isfinite(rate), rate, NODATA)
    _asc(md / "infiltration.asc", g, "%.4f", x0, y0, res)
    pd.DataFrame({"hour": np.arange(len(hourly)), "rain_mm": np.round(hourly, 3)}).to_csv(md / "rain_hourly.csv", index=False)
    meta = {"source": what, "total_mm": round(float(hourly.sum()), 1), "max_mm_h": round(float(hourly.max()), 1),
            "hours": len(hourly), "infiltration": st, "drain_rate_mm_h": float(p.get("drain_rate_mm_h", 0.0)),
            "infiltration_factor": float(p.get("infiltration_factor", 1.0)), **rain_info}
    log(f"model: rain {meta['total_mm']:.0f} mm in {len(hourly)} h (largest hour {meta['max_mm_h']:.1f} mm), {what} -> {name}.rain; "
        f"infiltration grid -> infiltration.asc")
    return meta


# ---------------------------------------------------------------- the model
def build(cfg, dom, o, F, log=print):
    crs, x0, y0, res, nx, ny = _grid(dom)
    name = cfg["name"]
    md = cfg["workdir"] / cfg["model_folder"]
    md.mkdir(parents=True, exist_ok=True)
    mask = o["mask"] == 1
    R = o["R"]
    dem = o["dem"]["mean"].astype("float64").copy()
    dem_min = o["dem"]["min"].astype("float64")
    nfill = int((mask & ~np.isfinite(dem)).sum())
    if nfill:                                          # fill the odd missing cell from its neighbours
        from scipy import ndimage
        idx = ndimage.distance_transform_edt(~np.isfinite(dem), return_distances=False, return_indices=True)
        dem = dem[tuple(idx)]
    nch = float(cfg["channel_manning_n"])

    best = R["best"]
    best = best[mask[best.row.values, best.col.values]]
    nodes = (best.row.values * nx + best.col.values).astype(int)
    owner = dict(zip(nodes.tolist(), best.reach.astype(int).tolist()))
    width = dict(zip(nodes.tolist(), best.width_m.astype(float).tolist()))
    depth = dict(zip(nodes.tolist(), best.depth_m.astype(float).tolist()))
    upa_node = dict(zip(nodes.tolist(), best.upa_km2.astype(float).tolist()))
    bank, chains, edges, prof = river_profile(R, mask, dem, dem_min, depth, nx, owner, o["lc"]["water_frac"], upa_node,
                                              width, res)
    depth0 = depth                                     # Bieger bankfull depth; the channel uses channel_depth_factor x it

    # starting flow and local bank slope of every river cell
    cell_px = dict(zip(nodes.tolist(), best.merit_pixel.astype(int).tolist()))
    pos = {}
    for k, (r, c, oo) in chains.items():
        cn = [int(v) for v in (r * nx + c)]
        for i, v in enumerate(cn):
            if owner.get(v) == k and v not in pos:
                pos[v] = (k, i, cn)
    q0, slope = {}, {}
    for v in bank:
        q0[v] = float(F["q0"].get(cell_px[v], 0.0))
        k, i, cn = pos.get(v, (None, 0, [v]))
        slope[v] = max(_slope_along(cn, bank, i, 5, res), 1e-5)
    depth, bed, h0, nbed = channel_bed_start(bank, depth0, float(cfg["channel_depth_factor"]), edges, width, q0, slope,
                                             nch, cfg["start_water"])
    prof["bed_lowered"] = nbed

    # grids
    G = {k: np.full((ny, nx), NODATA) for k in ("dem", "width", "bed", "n", "start")}
    G["dem"][mask] = dem[mask]
    G["width"][mask] = 0.0
    G["n"][mask] = np.nan_to_num(o["lc"]["manning"][mask], nan=0.06)
    rr, cc = np.divmod(np.array(list(bank)), nx)
    G["dem"][rr, cc] = [bank[v] for v in bank]
    G["width"][rr, cc] = [width[v] for v in bank]
    G["bed"][rr, cc] = [bed[v] for v in bank]
    pits = pd.DataFrame()
    if cfg.get("fill_pits_deeper_m") is not None:     # quarries: closed pits a flood would otherwise fill
        river = np.zeros((ny, nx), bool)
        river[rr, cc] = True
        filled, pits = fill_deep_pits(G["dem"], mask, float(cfg["fill_pits_deeper_m"]), x0, y0, res)
        G["dem"] = np.where(river | ~mask, G["dem"], filled)
        if len(pits):
            log(f"model: {len(pits)} closed pits deeper than {cfg['fill_pits_deeper_m']:g} m filled to their spill level "
                f"({pits.area_km2.sum():.2f} km2, {pits.volume_hm3.sum():.1f} hm3, deepest {pits.depth_m.max():.0f} m)")
    wet = np.array([h0[v] > 0 for v in bank])
    G["start"][rr[wet], cc[wet]] = [bed[v] + h0[v] for v, w in zip(bank, wet) if w]
    for key, fn, fmt in (("dem", "dem.asc", "%.3f"), ("width", "width.asc", "%.2f"), ("bed", "bed.asc", "%.3f"),
                         ("n", "manning.asc", "%.4f"), ("start", "start.asc", "%.3f")):
        _asc(md / fn, G[key], fmt, x0, y0, res)
    if prof.get("wide_cells_from_land"):
        log(f"model: {prof['wide_cells_from_land']} cells of wide rivers (half a cell or more, or open water): their bank comes from the land beside "
            f"the river ({prof['wide_cells_raised']} raised, median {prof['wide_raise_median_m']:+.2f} m); "
            f"{prof['tributary_mouths_free']} creek mouths may stay below the bank of the river they join")
    log(f"model: {len(bank)} river cells; bank = lower quartile of the cell-mean DEM along the river "
        f"({prof['capped_near_lowest_point']} capped near the lowest 10 m point), never rising downstream "
        f"({prof['lowered_by_network'] + prof['lowered_after_smoothing']} cell values lowered for that); bed = bank - bankfull depth")

    # inflows, merged per cell; a point on a river exit cell would leave at once, so it is left out
    P, Q = F["points"], F["Q"]
    P = P.assign(cell=(P.row * nx + P.col).astype(int))
    exit_cells = {int(e.row * nx + e.col) for e in R["ends"][R["ends"].kind == "exit"].itertuples()}
    gone = P.cell.isin(exit_cells).values
    if gone.any():
        log(f"model: {int(gone.sum())} inflow point(s) on a river exit cell left out "
            f"({P.area_km2[gone].sum():.1f} km2, peak {P.peak_m3s[gone].sum():.1f} m3/s): that water leaves the model at once")
    P, Q = P[~gone], Q[~gone]
    cells_in = list(dict.fromkeys(P.cell.tolist()))
    bdy_name = {v: f"q{i + 1:03d}" for i, v in enumerate(cells_in)}
    P["bdy"] = P.cell.map(bdy_name)
    Qc = {v: Q[(P.cell == v).values].sum(axis=0) for v in cells_in}

    # outflows: each river exit, plus floodplain cells on the active-area edge next to it
    edge = mask & ~(np.pad(mask, 1, constant_values=False)[:-2, 1:-1] & np.pad(mask, 1, constant_values=False)[2:, 1:-1]
                    & np.pad(mask, 1, constant_values=False)[1:-1, :-2] & np.pad(mask, 1, constant_values=False)[1:-1, 2:])
    er, ec = np.nonzero(edge)
    river_cells = set(bank)
    outs, used = [], set(cells_in)
    for e in R["ends"][R["ends"].kind == "exit"].itertuples():
        v = int(e.row * nx + e.col)
        if v not in bank:
            d = (rr - e.row) ** 2 + (cc - e.col) ** 2
            v = int(rr[np.argmin(d)] * nx + cc[np.argmin(d)])
        k, i, cn = pos.get(v, (None, 0, [v]))
        s = min(max(_slope_along(cn, bank, max(i - 25, 0), 25, res), 5e-5), 0.01)
        if v in used:
            log(f"model: exit at cell {divmod(v, nx)} also has an inflow; no outflow put there")
            continue
        outs.append({"kind": "river", "cell": v, "row": v // nx, "col": v % nx, "slope": s, "upa_km2": e.upa_km2,
                     "width_m": width[v], "bank_m": bank[v]})
        used.add(v)
        rad = max(1000.0, 3 * width[v]) / res
        top = bank[v] + max(3.0, depth[v])
        near = ((er - e.row) ** 2 + (ec - e.col) ** 2 <= rad ** 2) & (dem[er, ec] <= top)
        for r2, c2 in zip(er[near], ec[near]):
            u = int(r2 * nx + c2)
            if u not in river_cells and u not in used:
                outs.append({"kind": "floodplain", "cell": u, "row": int(r2), "col": int(c2), "slope": s,
                             "upa_km2": e.upa_km2, "width_m": 0.0, "bank_m": float(dem[r2, c2])})
                used.add(u)
    kind = cfg.get("kind", "fluvial")
    if kind != "fluvial" and cfg["pluvial"].get("free_edges", True):
        # rain falls everywhere, also on cells that drain away from the rivers across the edge of the active area
        # (the far side of a divide); without an outflow there the water would pile up against a closed wall
        gy, gx = np.gradient(dem, res)
        s_edge = np.clip(np.hypot(gx, gy), 1e-3, 0.1)
        n_edge = 0
        for r2, c2 in zip(er, ec):
            u = int(r2 * nx + c2)
            if u not in river_cells and u not in used:
                outs.append({"kind": "edge", "cell": u, "row": int(r2), "col": int(c2), "slope": float(s_edge[r2, c2]),
                             "upa_km2": 0.0, "width_m": 0.0, "bank_m": float(dem[r2, c2])})
                used.add(u)
                n_edge += 1
        log(f"model: {n_edge} cells on the edge of the active area made free outflows (rain run)")
    O = pd.DataFrame(outs)
    O["x"], O["y"] = x0 + (O.col + 0.5) * res, y0 - (O.row + 0.5) * res
    xy = lambda v: (x0 + (v % nx + 0.5) * res, y0 - (v // nx + 0.5) * res)
    with open(md / f"{name}.bci", "w") as f:
        for v in cells_in:
            f.write("P {:.1f} {:.1f} QVAR {}\n".format(*xy(v), bdy_name[v]))
        for r in O.itertuples():
            f.write(f"P {r.x:.1f} {r.y:.1f} FREE {r.slope:.6f}\n")
    # On a projected grid LISFLOOD-FP multiplies point inflows by the cell width (it reads them as m2/s;
    # sgm_fast.cpp, Q_multiplier = dx unless latlong), so the series are written as m3/s divided by dx.
    t = F["t"]
    with open(md / f"{name}.bdy", "w") as f:
        f.write(f"{name}: inflows in m2/s = m3/s / {res:g} m cell width (LISFLOOD-FP multiplies point inflows by dx), "
                f"t = 0 at {F['t0']:%Y-%m-%d %H:%M} UTC (floodwright)\n")
        for v in cells_in:
            f.write(f"{bdy_name[v]}\n{len(t)} seconds\n")
            f.writelines(f"{a / res:.6f} {b:.0f}\n" for a, b in zip(Qc[v], t))

    # stage points: every gauge placed in the active area
    gp = o["gp"]
    S = gp[gp.placed & gp.in_active_area.fillna(False).astype(bool)].copy()
    S["row"], S["col"] = S.row.astype(int), S.col.astype(int)
    S["cell"] = S.row * nx + S.col
    S["river_cell"] = S.cell.isin(river_cells)
    S["bed_m"] = [bed.get(int(v), np.nan) for v in S.cell]
    S["bank_m"] = [bank.get(int(v), dem[int(v) // nx, int(v) % nx]) for v in S.cell]
    g = o["gauges"].set_index("site")
    S["datum_m"] = S.site.map(g.datum_m)
    S["x"], S["y"] = x0 + (S.col + 0.5) * res, y0 - (S.row + 0.5) * res
    with open(md / f"{name}.stage", "w") as f:
        f.write(f"{len(S)}\n")
        f.writelines(f"{r.x:.1f} {r.y:.1f}\n" for r in S.itertuples())

    # discharge sections at gauges with a usable flow record, on a model river
    steps = [(divmod(u, nx), divmod(v, nx)) for u, v in edges]
    half0 = max(3, int(round(1500.0 / res)))
    secs = []
    for r in S[S.river_cell].itertuples():
        rec = F["recs"].get(r.site)
        if not rec or not rec["usable"]:
            continue
        k, i, cn = pos[int(r.cell)]
        chain = [divmod(v, nx) for v in cn]
        sec = None
        for half in range(half0, 2, -2):
            sec = _section(chain, i, steps, mask, half, ny, nx)
            if sec:
                break
        if sec is None:
            log(f"model: no clean discharge section found at gauge {r.site}")
            continue
        sr, sc_ = sec["start"]
        secs.append({"site": r.site, "name": r.name, "dir": sec["dir"], "row": sr, "col": sc_, "cells": 2 * half + 1,
                     "moved_cells": sec["index"] - i, "x": x0 + (sc_ + 0.5) * res, "y": y0 - (sr + 0.5) * res,
                     "length_m": (2 * half + 0.5) * res})
    SE = pd.DataFrame(secs)
    with open(md / f"{name}.gauge", "w") as f:
        f.write(f"{len(SE)}\n")
        f.writelines(f"{r.x:.1f} {r.y:.1f} {r.dir} {r.length_m:.1f}\n" for r in SE.itertuples())

    sim = float(t[-1])
    save = snapshot_interval_s(cfg, sim)
    rain_meta = None
    if kind != "fluvial":
        rain_meta = write_rain_inputs(cfg, dom, o, F, set(bank), md, sim, log)
    head = (f"# {name}: LISFLOOD-FP input written by floodwright on {dt.date.today()} ({kind}"
            + (f", {cfg['scenario']['return_period']:g}-year" if cfg["scenario"].get("type") == "design" else "") + ")\n"
            f"# t = 0 is {F['t0']:%Y-%m-%d %H:%M} UTC; {sim / 86400:g} days; grid {nx} x {ny} cells of {res:g} m, {crs}\n")
    (md / f"{name}.par").write_text(head + par_text(name, sim, save, nch, cfg["start_water"], rain=kind != "fluvial"))

    P.drop(columns=["pixel", "cell"]).to_csv(md / "inflows.csv", index=False)
    O.drop(columns="cell").to_csv(md / "outflows.csv", index=False)
    S.drop(columns=["merit_pixel", "cell"], errors="ignore").to_csv(md / "stage_points.csv", index=False)
    SE.to_csv(md / "sections.csv", index=False)
    if F.get("design") is not None:
        F["design"].to_csv(md / "design_records.csv", index=False)
    pd.DataFrame([{"site": s, **{k: v for k, v in r.items() if k != "q"}} for s, r in F["recs"].items()]
                 ).to_csv(md / "gauge_records.csv", index=False)
    meta = {"name": name, "scenario": cfg["scenario"], "t0_utc": F["t0"].isoformat(), "sim_time_s": sim, "series_step_s": DT,
            "bdy_units": f"m2/s (m3/s divided by the {res:g} m cell width)",
            "grid": {"crs": crs, "x_min": x0, "y_max": y0, "resolution_m": res, "nx": nx, "ny": ny},
            "kind": kind, "rain": rain_meta,
            "river_cells": len(bank), "inflow_cells": len(cells_in), "inflow_points": len(P),
            "outflows": {"river": int((O.kind == "river").sum()), "floodplain": int((O.kind == "floodplain").sum()),
                         "edge": int((O.kind == "edge").sum())},
            "stage_points": len(S), "sections": len(SE), "channel_manning_n": nch,
            "channel_depth_factor": float(cfg["channel_depth_factor"]), "snapshot_interval_s": save,
            "wave_celerity_m_s": cfg["wave_celerity_m_s"], "start_water": cfg["start_water"], "profile": prof,
            "dem_cells_filled": nfill, "pits_filled": pits.to_dict("records"), "stage_order": S.site.tolist(), "section_order": SE.site.tolist() if len(SE) else []}
    (md / "model.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"model: {len(cells_in)} inflow cells ({len(P)} points), {int((O.kind == 'river').sum())} river outflows and "
        f"{int((O.kind == 'floodplain').sum())} floodplain outflow cells, {len(S)} stage points, {len(SE)} discharge sections "
        f"-> {md}")
    return {"dir": md, "grids": G, "bank": bank, "bed": bed, "width": width, "depth": depth, "depth0": depth0, "h0": h0, "q0": q0,
            "slope": slope, "chains": chains, "edges": edges, "owner": owner, "pos": pos, "outflows": O, "stage": S,
            "sections": SE, "points": P, "Q": Q, "Qc": Qc, "bdy_name": bdy_name, "meta": meta, "dem_filled": dem,
            "dem_min": dem_min, "profile": prof, "pits": pits}
