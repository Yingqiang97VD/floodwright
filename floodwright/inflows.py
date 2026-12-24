"""Inflow hydrographs: where water enters the model rivers and how much, from the USGS gauge records.

Inflow points (together they cover all the area that drains through the model's river exits)
  entry    a river crossing into the active area (its upstream area outside)
  head     a stream that reaches river_min_area_km2 inside the active area
  lateral  the area draining straight into a reach between its start and end, in pieces of about
           river_min_area_km2 spread along the reach

Flow at each point
  scaled    an entry with a gauge on the same river above it (0.5-2 times its area): Q = Q_gauge * A / A_gauge
  balanced  the first gauge downstream: its flow minus every other inflow above it (each moved by its travel
            time to the gauge) is shared by area among the balanced points. Used for an entry that only has a
            gauge below it (a large river entering ungauged) and for the streams above a gauge that drains
            at most share_max_area_km2
  regional  otherwise: the flow per km2 of the three gauges of most similar drainage area nearby (weighted by
            how close they are in area, distance and record quality), times the point's area

Gauge records are put on a 15-minute clock from the scenario start (00:00 UTC). Gaps in the 15-minute
record are filled from the USGS daily means, keeping each day's mean; gauges with daily values only get a
smooth curve with the same daily means.
"""
import math

import numpy as np
import pandas as pd
from pyproj import Transformer

from .rasters import _flow_path, _grid

DT = 900.0                                            # s, clock of all series
TZ = {"EST": -5, "CST": -6, "MST": -7, "PST": -8, "AKST": -9, "HST": -10, "AST": -4}
# donor choice: a record whose high flows are daily means misses the peaks of small, fast streams
Q_PENALTY = {"iv": 0.0, "iv+dv": 0.15, "iv-gaps": 0.3, "iv+dv (peak from daily)": 1.0, "dv": 1.0}
DAILY_LIKE = ("dv", "iv+dv (peak from daily)")
FLOOR = 0.2                                           # a balanced share never drops below this part of the area-scaled gauge flow
REGIONAL_DONORS = 3                                   # a regional point takes the weighted flow per km2 of this many gauges


def time_axis(cfg):
    sc = cfg["scenario"]
    t0, t1 = pd.Timestamp(sc["start"], tz="UTC"), pd.Timestamp(sc["end"], tz="UTC")
    return t0, np.arange(int(round((t1 - t0).total_seconds() / DT)) + 1) * DT


# ---------------------------------------------------------------- gauge records on the model clock
def _daily_curve(dates, vals, tz_h, t0, t):
    """Smooth curve through daily means (local standard-time days) that keeps every day's mean."""
    starts = np.array([(pd.Timestamp(d, tz="UTC") - pd.Timedelta(hours=tz_h) - t0).total_seconds() for d in dates])
    centres, target = starts + 43200.0, np.asarray(vals, float)
    v = target.copy()
    sel = [(t >= s) & (t < s + 86400) for s in starts]
    for _ in range(30):
        c = np.interp(t, centres, v)
        m = np.array([c[k].mean() if k.any() else np.nan for k in sel])
        ok = np.isfinite(m) & (m > 0)
        v[ok] *= target[ok] / m[ok]
    return np.maximum(np.interp(t, centres, v), 0.0), starts, target


def _fill(obs, daily, t):
    """Fill gaps of a 15-minute record. Returns the series and the source of each value
    (0 observed, 1 from the daily means, 2 interpolated)."""
    q, n = obs.copy(), len(obs)
    have = np.isfinite(q)
    src = np.where(have, 0, 2)
    idx = np.flatnonzero(~have)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
    hidx = np.flatnonzero(have)
    for run in runs:
        i0, i1 = int(run[0]), int(run[-1]) + 1
        left = obs[i0 - 1] if i0 > 0 else np.nan
        right = obs[i1] if i1 < n else np.nan
        if i1 - i0 <= 8 and np.isfinite(left) and np.isfinite(right):
            q[i0:i1] = np.interp(np.arange(i0, i1), [i0 - 1, i1], [left, right])
        elif daily is not None:
            c = daily["curve"]
            rl = left / c[i0 - 1] if np.isfinite(left) and c[i0 - 1] > 0 else np.nan
            rr = right / c[i1] if np.isfinite(right) and c[i1] > 0 else np.nan
            rl = rl if np.isfinite(rl) else (rr if np.isfinite(rr) else 1.0)
            rr = rr if np.isfinite(rr) else rl
            # a gap that starts or ends on a steep rise sees a curve far from the last observed value; a ratio
            # taken there would scale the whole gap (and its flood) by it, so the edge ratios stay within 0.5-2
            rl, rr = float(np.clip(rl, 0.5, 2.0)), float(np.clip(rr, 0.5, 2.0))
            q[i0:i1] = c[i0:i1] * np.interp(np.arange(i0, i1), [i0 - 1, i1], [rl, rr])
            src[i0:i1] = 1
        else:
            q[i0:i1] = np.interp(np.arange(i0, i1), hidx, obs[hidx])
    if daily is not None:                              # keep each day's mean where the daily curve filled a gap
        for s, v in zip(daily["starts"], daily["vals"]):
            day = (t >= s) & (t < s + 86400)
            gap = day & (src == 1)
            if gap.any() and np.isfinite(v):
                need, got = v * day.sum() - q[day & ~gap].sum(), q[gap].sum()
                if got > 0 and need > 0:
                    q[gap] *= np.clip(need / got, 0.1, 10.0)
    return np.maximum(q, 0.0), src


def gauge_records(cfg, g, t0, t):
    ts = cfg["workdir"] / "gauges" / "timeseries"
    recs = {}
    for r in g.itertuples():
        f15, fd = ts / f"{r.site}_15min.csv", ts / f"{r.site}_daily.csv"
        if not (f15.exists() or fd.exists()):
            continue
        tz_h = TZ.get(str(r.time_zone), -6)
        daily = None
        if fd.exists():
            d = pd.read_csv(fd).dropna(subset=["discharge_m3s"])
            if len(d):
                curve, starts, vals = _daily_curve(d.date.values, d.discharge_m3s.values, tz_h, t0, t)
                daily = {"curve": curve, "starts": starts, "vals": vals, "ndays": len(d)}
        obs = np.full(len(t), np.nan)
        if f15.exists():
            d = pd.read_csv(f15, usecols=["time_utc", "discharge_m3s"]).dropna()
            if len(d):
                k = np.round((pd.to_datetime(d.time_utc, utc=True) - t0).dt.total_seconds().values / DT).astype(int)
                ok = (k >= 0) & (k < len(t))
                s = pd.Series(d.discharge_m3s.values[ok]).groupby(k[ok]).mean()
                obs[s.index.values] = s.values
        have = np.isfinite(obs)
        if not have.any() and daily is None:
            continue
        days = (t[-1] - t[0]) / 86400.0
        if not have.any():
            q, src, kind = daily["curve"], np.ones(len(t), int), "dv"
            usable = daily["ndays"] >= 0.9 * days
            gap_h = 0.0
        else:
            q, src = _fill(obs, daily, t)
            gaps = np.flatnonzero(~have)
            runs = np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1) if len(gaps) else []
            gap_h = max((len(x) for x in runs), default=0) * DT / 3600
            kind = "iv" if have.mean() >= 0.95 else ("iv+dv" if daily is not None else "iv-gaps")
            usable = kind != "iv-gaps" or gap_h <= 24
        high = q >= np.quantile(q, 0.9)                  # were the high flows measured, or filled in?
        peak_obs = float(have[high].mean())
        if kind == "iv+dv" and peak_obs < 0.8:
            kind = "iv+dv (peak from daily)"
        dvr = dpr = np.nan                               # the record's own day means against the USGS daily values
        if daily is not None:
            full = [(s, v) for s, v in zip(daily["starts"], daily["vals"]) if ((t >= s) & (t < s + 86400)).sum() == 86400 // DT]
            if full:
                mine = np.array([q[(t >= s) & (t < s + 86400)].mean() for s, _ in full])
                usgs = np.array([v for _, v in full])
                if usgs.sum() > 0:
                    dvr = mine.sum() / usgs.sum()
                    k = int(np.argmax(usgs))
                    dpr = mine[k] / usgs[k] if usgs[k] > 0 else np.nan
        recs[r.site] = {"q": q, "kind": kind, "usable": bool(usable), "obs_pct": round(100 * have.mean(), 1),
                        "high_flow_obs_pct": round(100 * peak_obs, 1),
                        "daily_volume_ratio": round(float(dvr), 3), "daily_peak_ratio": round(float(dpr), 3),
                        "daily_pct": round(100 * float((src == 1).mean()), 1),
                        "interp_pct": round(100 * float(((src == 2) & ~have).mean()), 1),
                        "longest_gap_h": round(gap_h, 1), "name": r.name, "drainage_km2": r.drainage_km2,
                        "lon": r.lon, "lat": r.lat, "tz_h": tz_h}
    return recs


# ---------------------------------------------------------------- inflow points
def outside_area(R):
    """Upstream area (km2) of every MERIT pixel that lies outside the active area: what rain on the model grid
    cannot cover. A pixel's own area is its upstream area minus that of the pixels draining into it (at the edge
    of the window this includes everything upstream of the window, which is outside)."""
    upa = np.nan_to_num(R["upa_px"], nan=0.0)
    down = R["down_all"]
    ok = down >= 0
    into = np.bincount(down[ok], weights=upa[ok], minlength=len(upa))
    own = np.maximum(upa - into, 0.0)
    acc = np.where(R["active_px"], 0.0, own)
    for p in np.argsort(upa, kind="stable"):                          # upstream before downstream
        q = down[p]
        if q >= 0:
            acc[q] += acc[p]
    return acc


def inflow_points(o):
    R = o["R"]
    upa, act, ndon, down, river = R["upa_px"], R["active_px"], R["ndon"], R["down"], R["river"]
    thr = R["thr"]
    out = R.get("outside_km2")
    if out is None:
        out = R["outside_km2"] = outside_area(R)
    pts = []
    for e in R["ends"][R["ends"].kind == "entry"].itertuples():
        p = int(e.merit_pixel)
        inside_up = np.flatnonzero((down == p) & act & river)          # active streams already counted above it
        a = float(upa[p] - upa[inside_up].sum())
        pts.append({"kind": "entry", "pixel": p, "area_km2": a, "reach": -1,
                    "outside_km2": min(a, float(out[p] - out[inside_up].sum()))})
    for p in R["heads"]:
        pts.append({"kind": "head", "pixel": int(p), "area_km2": float(upa[p]), "reach": -1, "outside_km2": float(out[p])})
    for k, path in R["paths"].items():
        a = act[path]
        last = len(path) - 1 if ndon[path[-1]] >= 2 else len(path)  # the closing confluence belongs to the next reach
        i = 0
        while i < last:
            if not a[i]:
                i += 1
                continue
            j = i
            while j + 1 < last and a[j + 1]:
                j += 1
            dA = float(upa[path[j]] - upa[path[i]])
            if dA > 0.05:
                m = max(1, int(round(dA / thr)))
                u = upa[path[i:j + 1]]
                # outside part of the side area: its rise along the stretch (no river joins inside a stretch; the
                # closing confluence belongs to the next reach)
                dO = min(max(float(out[path[j]] - out[path[i]]), 0.0), dA)
                for q in range(m):
                    jj = min(j, i + int(np.searchsorted(u, upa[path[i]] + (q + 0.5) * dA / m)))
                    pts.append({"kind": "lateral", "pixel": int(path[jj]), "area_km2": dA / m, "reach": int(k),
                                "outside_km2": dO / m})
            i = j + 1
    P = pd.DataFrame(pts)
    P["upa_km2"] = upa[P.pixel.values]
    P["row"], P["col"] = R["pr"][P.pixel.values], R["pc"][P.pixel.values]
    P["x"], P["y"] = R["X"][P.pixel.values], R["Y"][P.pixel.values]
    return P


def _snap(P, o, dom):
    """Make sure every point sits on an active river cell (it does unless the trace crossed a corner)."""
    crs, x0, y0, res, nx, ny = _grid(dom)
    best = o["R"]["best"]
    best = best[o["mask"][best.row, best.col] == 1]
    rc = set(zip(best.row, best.col))
    br, bc = best.row.values, best.col.values
    moved = np.zeros(len(P))
    rows, cols = P.row.values.copy(), P.col.values.copy()
    for i, (r, c) in enumerate(zip(rows, cols)):
        if (r, c) not in rc:
            d = (br - r) ** 2 + (bc - c) ** 2
            j = int(np.argmin(d))
            rows[i], cols[i], moved[i] = br[j], bc[j], math.sqrt(d[j]) * res
    P["row"], P["col"], P["snapped_m"] = rows, cols, moved
    P["x"], P["y"] = x0 + (P.col + 0.5) * res, y0 - (P.row + 0.5) * res
    return P


# ---------------------------------------------------------------- donors and flows
def _shift(q, t, lag):
    """q moved later by lag seconds (the value that arrives downstream)."""
    return np.interp(t - lag, t, q, left=q[0], right=q[-1])


def _smooth(q, n):
    if n <= 1:
        return q
    k = np.ones(n) / n
    pad = np.concatenate([np.full(n, q[0]), q, np.full(n, q[-1])])
    return np.convolve(pad, k, mode="same")[n:-n]


def assign(cfg, dom, o, P, recs, t, log):
    R = o["R"]
    crs = _grid(dom)[0]
    c = float(cfg["wave_celerity_m_s"])
    share_max = float(cfg["share_max_area_km2"])
    thr = R["thr"]
    gp = o["gp"]
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    G = {}
    for s, r in recs.items():
        if not r["usable"]:
            continue
        row = gp[gp.site == s]
        placed = len(row) and bool(row.placed.iloc[0])
        gx, gy = to_utm.transform(r["lon"], r["lat"])
        G[s] = {"pixel": int(row.merit_pixel.iloc[0]) if placed else None,
                "area": float(row.merit_upa_km2.iloc[0]) if placed else float(r["drainage_km2"]),
                "x": gx, "y": gy, "kind": r["kind"]}
    gpaths = {s: _flow_path(R, g["pixel"]) for s, g in G.items() if g["pixel"] is not None}
    paths = [_flow_path(R, int(p)) for p in P.pixel]
    n = len(P)
    method, donor, gkm, mix = [None] * n, [None] * n, [np.nan] * n, {}
    downs = []
    for i, p in enumerate(P.itertuples()):
        dn = sorted((paths[i][G[s]["pixel"]], s) for s in gpaths if G[s]["pixel"] in paths[i])
        downs.append(dn)
        if p.kind != "entry":
            continue
        up = [(gpaths[s][p.pixel], s) for s in gpaths if p.pixel in gpaths[s] and G[s]["pixel"] != p.pixel]
        cand = [(abs(math.log(p.area_km2 / G[s]["area"])) + km / 100 + Q_PENALTY[G[s]["kind"]], s, km)
                for km, s in up if 0.5 <= p.area_km2 / G[s]["area"] <= 2]
        if cand:
            _, s, km = min(cand)
            method[i], donor[i], gkm[i] = "scaled", s, km
            continue
        cand = [(km, s) for km, s in dn if 0.5 <= p.area_km2 / G[s]["area"] <= 2]
        if cand:
            km, s = cand[0]
            method[i], donor[i], gkm[i] = ("balanced" if (G[s]["area"] - p.area_km2) / G[s]["area"] > 0.05 else "scaled"), s, km
    entry_balanced = {donor[i] for i in range(n) if method[i] == "balanced"}
    for i, p in enumerate(P.itertuples()):
        if method[i]:
            continue
        dn = [(km, s) for km, s in downs[i] if km <= 200]
        if dn and G[dn[0][1]]["area"] <= share_max and dn[0][1] not in entry_balanced:
            method[i], donor[i], gkm[i] = "balanced", dn[0][1], dn[0][0]
            continue
        a_ref = p.area_km2 if p.kind == "entry" else max(p.area_km2, thr)
        def score(s):
            return (abs(math.log(a_ref / G[s]["area"])) + math.hypot(p.x - G[s]["x"], p.y - G[s]["y"]) / 30000
                    + Q_PENALTY[G[s]["kind"]])
        near = sorted([s for s in G if 0.1 <= a_ref / G[s]["area"] <= 10] or list(G), key=score)[:REGIONAL_DONORS]
        w = np.array([1 / (0.1 + score(s)) ** 2 for s in near])
        mix[i] = dict(zip(near, w / w.sum()))
        s = near[0]
        method[i], donor[i], gkm[i] = "regional", s, math.hypot(p.x - G[s]["x"], p.y - G[s]["y"]) / 1000
    P = P.assign(method=method, gauge=donor, gauge_km=np.round(gkm, 1),
                 donors=[" ".join(f"{s}:{w:.2f}" for s, w in mix[i].items()) if i in mix else "" for i in range(n)])

    Q = np.zeros((n, len(t)))
    for i, p in enumerate(P.itertuples()):
        if p.method == "scaled":
            Q[i] = recs[p.gauge]["q"] * p.area_km2 / G[p.gauge]["area"]
        elif p.method == "regional":                   # weighted flow per km2 of the best few gauges
            Q[i] = sum(w * recs[s]["q"] / G[s]["area"] for s, w in mix[i].items()) * p.area_km2
    balance = []
    A = P.area_km2.values
    for s in sorted({x for x in P.gauge[P.method == "balanced"]}, key=lambda s: G[s]["area"]):
        S = np.flatnonzero((P.method == "balanced").values & (P.gauge == s).values)
        gpx, Sset = G[s]["pixel"], set(S.tolist())
        F = [j for j in range(n) if gpx in paths[j] and j not in Sset]
        arr = sum((_shift(Q[j], t, paths[j][gpx] * 1000 / c) for j in F), np.zeros(len(t)))
        qg = recs[s]["q"]
        # what the gauge measures beyond the other inflow points; a daily record only knows daily volumes
        res = _smooth(qg - arr, (96 if recs[s]["kind"] in DAILY_LIKE else 4) if F else 1)
        a_s = A[S].sum()
        a_int = max(G[s]["area"] - A[F].sum(), a_s)    # the gauge's area not covered by the other points
        floor = FLOOR * qg * a_int / G[s]["area"]
        low = res < floor
        res = np.maximum(res, floor)
        for i in S:
            Q[i] = np.interp(t + paths[i][gpx] * 1000 / c, t, res, right=res[-1]) * A[i] / a_int
        balance.append({"gauge": s, "name": recs[s]["name"], "gauge_area_km2": round(G[s]["area"], 1),
                        "points": len(S), "shared_area_km2": round(a_s, 1), "uncovered_area_km2": round(a_int, 1),
                        "other_points_above": len(F), "floor_used_pct": round(100 * low.mean(), 1),
                        "floor_volume_pct": round(100 * float(np.maximum(floor - (qg - arr), 0)[low].sum()
                                                               / max(qg.sum(), 1e-9)), 1)})
    P["peak_m3s"] = Q.max(axis=1).round(3)
    P["volume_hm3"] = (Q.sum(axis=1) * DT / 1e6).round(4)
    P["q0_m3s"] = Q[:, 0].round(4)

    # check: the inflows whose water reaches each gauge inside the model, moved to the gauge, against its record
    act = R["active_px"]
    km_out = [min((km for px, km in pth.items() if not act[px]), default=np.inf) for pth in paths]
    checks = []
    for s, gpx in ((s, G[s]["pixel"]) for s in gpaths):
        if not act[gpx]:
            continue
        above = [j for j in range(n) if gpx in paths[j] and paths[j][gpx] < km_out[j]]
        if not above:
            continue
        m = sum((_shift(Q[j], t, paths[j][gpx] * 1000 / c) for j in above), np.zeros(len(t)))
        qg = recs[s]["q"]
        daily = recs[s]["kind"] in DAILY_LIKE
        if daily:                                      # a daily record is compared as daily means
            k = 96
            nd = (len(t) - 1) // k
            m_c, q_c = m[:nd * k].reshape(nd, k).mean(1), qg[:nd * k].reshape(nd, k).mean(1)
            step = 24.0
        else:
            m_c, q_c, step = m, qg, DT / 3600
        checks.append({"gauge": s, "name": recs[s]["name"], "record": recs[s]["kind"],
                       "gauge_area_km2": round(G[s]["area"], 1), "model_area_km2": round(float(A[above].sum()), 1),
                       "points_above": len(above), "balanced_here": s in set(P.gauge[P.method == "balanced"]),
                       "compared_as": "daily means" if daily else "15-min",
                       "volume_ratio": round(float(m.sum() / max(qg.sum(), 1e-9)), 3),
                       "peak_ratio": round(float(m_c.max() / max(q_c.max(), 1e-9)), 3),
                       "peak_shift_h": round(float((np.argmax(m_c) - np.argmax(q_c)) * step), 1),
                       "_model": m, "_obs": qg})
    # starting flow at every MERIT pixel on the way down (for the starting water level)
    q0 = {}
    for j in range(n):
        for px in paths[j]:
            q0[px] = q0.get(px, 0.0) + Q[j, 0]
    log(f"inflows: {n} points ({', '.join(f'{k} {v}' for k, v in P.kind.value_counts().items())}); "
        f"flows {', '.join(f'{k} {v}' for k, v in P.method.value_counts().items())}")
    return P, Q, pd.DataFrame(balance), checks, q0, G


def run(cfg, dom, o, log=print):
    t0, t = time_axis(cfg)
    g = o["gauges"]
    if g is None:
        raise SystemExit("model stage needs the gauges stage first (gauges/gauges.csv)")
    recs = gauge_records(cfg, g, t0, t)
    design = None
    kind = cfg.get("kind", "fluvial")
    if cfg["scenario"].get("type") == "design" and kind == "fluvial":   # each record scaled to the gauge's T-year peak
        from . import frequency
        design = frequency.scale_records(cfg, recs, cfg["scenario"]["return_period"], log)
    usable = [s for s, r in recs.items() if r["usable"]]
    log(f"inflows: {len(recs)} gauges have flow in the period, {len(usable)} usable as donors "
        f"({', '.join(f'{k} {v}' for k, v in pd.Series([recs[s]['kind'] for s in usable]).value_counts().items())})")
    if not usable:
        raise SystemExit("no gauge with a usable flow record in the period: no inflows can be made")
    P = _snap(inflow_points(o), o, dom)
    P, Q, balance, checks, q0, G = assign(cfg, dom, o, P, recs, t, log)
    F = {"t0": t0, "t": t, "recs": recs, "points": P, "Q": Q, "balance": balance, "checks": checks, "q0": q0, "G": G,
         "design": design}
    if kind != "fluvial":
        F = rain_inflows(cfg, F, log)
    return F


def rain_inflows(cfg, F, log=print):
    """River inflows of the runs with rain on the grid.
    pluvial   every point at its starting flow throughout (rivers at base flow; the rain makes the rest), on the
              run's own clock (a design storm runs storm_duration_h + recession_h)
    combined  every point keeps only the part of its flow that drains from outside the active area (the rain on
              the grid makes the part inside): Q * outside_km2 / area_km2"""
    P, Q, t = F["points"].copy(), F["Q"], F["t"]
    F = {**F, "Q_fluvial": Q, "t_fluvial": t}
    if cfg["kind"] == "combined":
        f = np.clip(P.outside_km2.values / np.maximum(P.area_km2.values, 1e-9), 0.0, 1.0)
        Qn = Q * f[:, None]
        P["rain_share"] = np.round(1 - f, 4)
        kept = Qn.sum() / max(Q.sum(), 1e-9)
        log(f"inflows (combined): each point keeps the flow of its area outside the active area; "
            f"{100 * kept:.1f}% of the river inflow volume stays (entries {P.outside_km2[P.kind == 'entry'].sum():,.0f} km2, "
            f"heads and laterals {P.outside_km2[P.kind != 'entry'].sum():,.0f} of {P.area_km2[P.kind != 'entry'].sum():,.0f} km2 outside); "
            f"rain on the grid covers {P.area_km2.sum() - P.outside_km2.sum():,.0f} km2")
    else:
        if cfg["scenario"].get("type") == "design":
            p = cfg["pluvial"]
            sim = (float(p["storm_duration_h"]) + float(p["recession_h"])) * 3600
            t = np.arange(int(round(sim / DT)) + 1) * DT
        Qn = np.repeat(Q[:, :1], len(t), axis=1)
        P["rain_share"] = 1.0
        F["checks"] = []                               # the gauge checks compare river inflows with the records
        log(f"inflows (pluvial): every river at its starting flow ({Q[:, 0].sum():,.1f} m3/s in all) for "
            f"{t[-1] / 3600:g} h; the rain on the grid makes the rest")
    P["peak_m3s"] = Qn.max(axis=1).round(3)
    P["volume_hm3"] = (Qn.sum(axis=1) * DT / 1e6).round(4)
    return {**F, "points": P, "Q": Qn, "t": t}
