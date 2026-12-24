"""Peak-flow frequency at the USGS gauges, and design-flood records for return-period scenarios.

Annual peaks (gauges/peaks/<site>_peaks.csv) -> log-Pearson type III at each gauge, after Bulletin 17B/17C:
- peaks coded 3 (dam failure) are left out. A gauge whose recent peaks are regulated (USGS codes 5 or 6 in at
  least half of its last 20 years) is fitted on its regulated years only, otherwise on its unregulated years
- low outliers (Grubbs-Beck test, 10% level) are censored, with the conditional-probability adjustment
- skew: the station skew weighted with a regional skew (the record-weighted mean station skew of the unregulated
  gauges in the area with 25 years or more), each by its mean square error (Bulletin 17B formulas)
A gauge with fewer than `min_peak_years` takes the fit of a gauge on the same river within 2 km whose drainage area
differs by less than 5% (scaled by area), or else the regional relation log Q_T = a + b log A fitted to the
unregulated gauges with 20 years or more.

Design records: every gauge record of the calibration event is scaled so that its peak equals the gauge's T-year
peak; the inflow assignment then runs on these records exactly as for the event, so the inflows above each gauge
add up to its T-year flood with the event's timing.
"""
import math

import numpy as np
import pandas as pd

PERIODS = (2, 10, 25, 50, 100, 500)
REGULATED = {"5", "6"}


def _codes(s):
    return set(str(s).replace(",", " ").split()) if pd.notna(s) else set()


def _peaks(cfg, site):
    p = cfg["workdir"] / "gauges" / "peaks" / f"{site}_peaks.csv"
    if not p.exists():
        return None
    k = pd.read_csv(p, dtype={"codes": str})
    k = k[k.peak_m3s.notna() & (k.peak_m3s > 0)].copy()
    k["c"] = k.codes.map(_codes)
    return k[~k.c.map(lambda c: "3" in c)].sort_values("water_year")


def _select(k):
    """The homogeneous part of a record: regulated years if the recent record is regulated, else natural years."""
    reg = k.c.map(lambda c: bool(c & REGULATED))
    recent = k.tail(20)
    if len(recent) and reg.loc[recent.index].mean() >= 0.5:
        return k[k.water_year >= k.loc[reg, "water_year"].min()], "regulated"   # every year since regulation began
    return k[~reg], "natural"


def _skew(x):
    n = len(x)
    s = x.std(ddof=1)
    return float(n / ((n - 1) * (n - 2)) * (((x - x.mean()) / s) ** 3).sum()) if n > 2 and s > 0 else 0.0


def _mse_skew(g, n):
    """Mean square error of a station skew (Bulletin 17B, Wallis et al.)."""
    a = abs(g)
    A = -0.33 + 0.08 * a if a <= 0.90 else -0.52 + 0.30 * a
    B = 0.94 - 0.26 * a if a <= 1.50 else 0.55
    return 10 ** (A - B * math.log10(max(n, 10) / 10))


def _grubbs_beck_kn(n):
    return -0.9043 + 3.345 * math.sqrt(math.log10(n)) - 0.4046 * math.log10(n)


def fit(q, g_reg=None, mse_reg=None):
    """LP3 fit to annual peaks q (m3/s). Returns the log10 statistics and the low-outlier censoring."""
    x = np.log10(np.asarray(q, float))
    n = len(x)
    low = np.zeros(n, bool)
    if n >= 10:
        xl = x.mean() - _grubbs_beck_kn(n) * x.std(ddof=1)
        low = x < xl
    xk = x[~low]
    g = _skew(xk)
    mse_s = _mse_skew(g, len(xk))
    gw = g if g_reg is None else (mse_reg * g + mse_s * g_reg) / (mse_reg + mse_s)
    return {"n": n, "n_low": int(low.sum()), "mean": float(xk.mean()), "sd": float(xk.std(ddof=1)), "skew_station": g,
            "skew": float(gw), "keep_frac": len(xk) / n}


def quantile(f, T):
    from scipy.stats import pearson3
    p = min(1.0 / T / f["keep_frac"], 0.999)          # conditional probability above the low-outlier threshold
    return float(10 ** (f["mean"] + pearson3.ppf(1 - p, f["skew"]) * f["sd"]))


def _dist_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[1], a[0], b[1], b[0]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def analyse(cfg, periods=PERIODS, log=print):
    """LP3 at every gauge with enough annual peaks, regional skew and the regional relation Q_T(A)."""
    G = pd.read_csv(cfg["workdir"] / "gauges" / "gauges.csv", dtype={"site": str}).set_index("site")
    nmin = int(cfg.get("min_peak_years", 10))
    recs = {}
    for s in G.index:
        k = _peaks(cfg, s)
        if k is None or len(k) < nmin or pd.isna(G.drainage_km2.get(s)):
            continue
        sel, kind = _select(k)
        if len(sel) >= nmin:
            recs[s] = (sel, kind)
    # regional skew from the long unregulated records
    st = [(fit(sel.peak_m3s)["skew_station"], len(sel)) for s, (sel, kind) in recs.items() if kind == "natural" and len(sel) >= 25]
    if len(st) >= 3:
        gs, ns = np.array([a for a, _ in st]), np.array([b for _, b in st], float)
        g_reg = float(np.average(gs, weights=ns))
        mse_reg = float(max(np.average((gs - g_reg) ** 2, weights=ns), 0.05))
    else:
        g_reg, mse_reg = None, None
    rows = []
    for s, (sel, kind) in recs.items():
        f = fit(sel.peak_m3s, g_reg, mse_reg)
        rows.append({"site": s, "name": G.name.get(s, ""), "area_km2": float(G.drainage_km2[s]), "record": kind,
                     "years": f"{int(sel.water_year.min())}-{int(sel.water_year.max())}", "n": f["n"], "low_outliers": f["n_low"],
                     "skew_station": round(f["skew_station"], 3), "skew_weighted": round(f["skew"], 3),
                     "largest_m3s": float(sel.peak_m3s.max()), "largest_year": int(sel.loc[sel.peak_m3s.idxmax(), "water_year"]),
                     **{f"Q{T:g}": quantile(f, T) for T in periods}, "_fit": f, "_peaks": sel.peak_m3s.values})
    T_ = pd.DataFrame(rows).set_index("site") if rows else pd.DataFrame()
    # regional relation from the natural gauges with 20+ years
    reg = {}
    nat = T_[(T_.record == "natural") & (T_.n >= 20)] if len(T_) else T_
    if len(nat) >= 3:
        xa = np.log10(nat.area_km2.values)
        w = nat.n.values.astype(float)
        for T in periods:
            y = np.log10(nat[f"Q{T:g}"].values)
            b, a = np.polyfit(xa, y, 1, w=np.sqrt(w))
            se = float(np.sqrt(np.average((y - (a + b * xa)) ** 2, weights=w)))
            reg[T] = (float(a), float(b), se)
    log(f"frequency: LP3 at {len(T_)} gauges ({int((T_.record == 'regulated').sum()) if len(T_) else 0} on their regulated "
        f"record); regional skew {g_reg if g_reg is None else round(g_reg, 3)}; regional Q100 = "
        + (f"{10 ** reg[100][0]:.2f} x A^{reg[100][1]:.3f} (standard error {reg[100][2]:.2f} log units)" if 100 in reg else "none"))
    return T_, reg, {"skew": g_reg, "mse": mse_reg}


def design_peak(cfg, site, T, table, reg, G):
    """T-year peak at a gauge: its own fit, a co-located gauge's, or the regional relation."""
    A = float(G.drainage_km2.get(site, np.nan))
    own = int(table.loc[site, "n"]) if site in table.index else 0
    here = (float(G.lon[site]), float(G.lat[site]))
    best = None
    for s2 in table.index:                             # a gauge on the same river nearby with a much longer record
        A2 = float(table.loc[s2, "area_km2"])
        n2 = int(table.loc[s2, "n"])
        if s2 != site and np.isfinite(A) and abs(A2 / A - 1) <= 0.05 and n2 >= max(20, 1.5 * own)                 and _dist_km(here, (float(G.lon[s2]), float(G.lat[s2]))) <= 2.0 and (best is None or n2 > best[1]):
            best = (s2, n2, A2)
    if best:
        b = reg.get(T, (0, 0.7, 0))[1]
        return float(table.loc[best[0], f"Q{T:g}"] * (A / best[2]) ** b), f"LP3 at {best[0]} ({best[1]} years, same river within 2 km)"
    if own:
        return float(table.loc[site, f"Q{T:g}"]), f"LP3 at the gauge ({own} years)"
    if T in reg and np.isfinite(A):
        a, b, _ = reg[T]
        return float(10 ** (a + b * math.log10(A))), "regional relation"
    return np.nan, "none"


def scale_records(cfg, recs, T, log=print):
    """Scale every event record so that its peak equals the gauge's T-year peak (in place)."""
    G = pd.read_csv(cfg["workdir"] / "gauges" / "gauges.csv", dtype={"site": str}).set_index("site")
    table, reg, _ = analyse(cfg, sorted(set(PERIODS) | {T}), log)
    rows = []
    for s, r in recs.items():
        qT, src = design_peak(cfg, s, T, table, reg, G)
        pk = float(np.max(r["q"]))
        if not np.isfinite(qT) or pk <= 0:
            r["usable"] = False
            rows.append({"site": s, "event_peak_m3s": pk, f"Q{T:g}_m3s": qT, "factor": np.nan, "source": src + " (record not used)"})
            continue
        f = qT / pk
        lim = float(cfg.get("design_max_scale", 3.0))
        used = 1 / lim <= f <= lim                       # the shape event must have been a flood here too
        r["q"] = r["q"] * f
        if not used:
            r["usable"] = False
        rows.append({"site": s, "name": r["name"], "event_peak_m3s": round(pk, 1), f"Q{T:g}_m3s": round(qT, 1),
                     "factor": round(f, 3), "used": used,
                     "source": src + ("" if used else f" (not used: the shape event peak here is more than x{lim:g} off)")})
    D = pd.DataFrame(rows)
    u = D[D.used.fillna(False).astype(bool)]
    log(f"design: {T:g}-year flood; {len(u)} gauge records scaled to their {T:g}-year peak (factor {u.factor.min():.2f}-"
        f"{u.factor.max():.2f}), {len(D) - len(u)} left out (no flood there in the shape event); the inflows are made "
        f"from these records as for the event")
    return D


# ---------------------------------------------------------------- report and figure
def run(cfg, log=print, periods=PERIODS):
    table, reg, sk = analyse(cfg, periods, log)
    out = cfg["workdir"] / "checks"
    out.mkdir(exist_ok=True)
    cols = ["name", "area_km2", "record", "years", "n", "low_outliers", "skew_station", "skew_weighted", "largest_m3s",
            "largest_year"] + [f"Q{T:g}" for T in periods]
    t = table[cols].copy().sort_values("area_km2", ascending=False)
    t["name"] = t["name"].str[:34].str.title()
    t.round(1).to_csv(cfg["workdir"] / "gauges" / "design_peaks.csv")
    lines = [f"Peak-flow frequency: {cfg['name']}", "",
             "Log-Pearson type III per gauge (Bulletin 17B/17C style): annual peaks of the homogeneous record (regulated years "
             "only where the recent record is regulated), Grubbs-Beck low outliers censored, station skew weighted with the "
             f"regional skew {sk['skew'] if sk['skew'] is None else round(sk['skew'], 3)} (mean square error "
             f"{sk['mse'] if sk['mse'] is None else round(sk['mse'], 3)}). Flows in m3/s.", ""]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        lines.append(t.round(1).to_string())
    lines += ["", "Regional relation log10 Q_T = a + b log10 A (A in km2), from the unregulated gauges with 20 years or more:"]
    lines += [f"  T = {T:>3}: a = {a:.3f}, b = {b:.3f}, standard error {se:.3f} log units (x{10 ** se:.2f})" for T, (a, b, se) in reg.items()]
    (out / "frequency_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"frequency: report in {out / 'frequency_report.txt'}; table in gauges/design_peaks.csv")
    _figure(cfg, table, reg, periods, out)
    return table, reg


def _figure(cfg, table, reg, periods, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    from . import results
    results._style(plt)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6), facecolor=results.SURF)
    nat, regd = table[table.record == "natural"], table[table.record == "regulated"]
    a1.scatter(nat.area_km2, nat.Q100, s=np.clip(nat.n, 10, 100), color=results.C_MODEL, alpha=0.75, edgecolor="white",
               label="Gauge, natural record (size = years)")
    a1.scatter(regd.area_km2, regd.Q100, s=np.clip(regd.n, 10, 100), color=results.C_PEAK, alpha=0.85, edgecolor="white",
               marker="D", label="Gauge, regulated record (below dams)")
    if 100 in reg:
        a, b, se = reg[100]
        xa = np.logspace(np.log10(table.area_km2.min()), np.log10(table.area_km2.max()), 50)
        a1.plot(xa, 10 ** (a + b * np.log10(xa)), color=results.INK, lw=1.2, label=f"Regional relation: {10 ** a:.1f} x A^{b:.2f}")
        a1.fill_between(xa, 10 ** (a - se + b * np.log10(xa)), 10 ** (a + se + b * np.log10(xa)), color=results.RULE, lw=0,
                        label="± one standard error")
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xlabel("Drainage area (km²)"); a1.set_ylabel("100-year peak flow (m³/s)")
    a1.set_title("100-year peak flow against drainage area", loc="left", fontweight="bold")
    a1.grid(color=results.RULE, lw=0.5, which="both"); a1.legend(frameon=False, fontsize=8); a1.spines[["top", "right"]].set_visible(False)

    pick = table.sort_values("n", ascending=False)
    pick = pd.concat([pick[pick.record == "regulated"].head(1), pick[pick.record == "natural"].sort_values("area_km2", ascending=False).head(3)])
    colors = [results.C_PEAK, results.C_MODEL, "#1f9e89", results.INK2]
    Tg = np.array([1.05, 1.25, 2, 5, 10, 25, 50, 100, 200, 500])
    for (s, r), c in zip(pick.iterrows(), colors):
        q = np.sort(r["_peaks"])[::-1]
        pe = np.arange(1, len(q) + 1) / (len(q) + 1)               # Weibull plotting position (exceedance)
        a2.scatter(norm.ppf(1 - pe), q, s=12, color=c, alpha=0.7)
        a2.plot(norm.ppf(1 - 1 / Tg), [quantile(r["_fit"], T) for T in Tg], color=c, lw=1.4,
                label=f"{r['name'][:30].title()} ({r['n']} yr, {r['record']})")
    a2.set_yscale("log")
    a2.set_xticks(norm.ppf(1 - 1 / np.array([2, 10, 50, 100, 500])), ["2", "10", "50", "100", "500"])
    a2.set_xlabel("Return period (years)"); a2.set_ylabel("Annual peak flow (m³/s)")
    a2.set_title("Log-Pearson III fits (dots: recorded annual peaks)", loc="left", fontweight="bold")
    a2.grid(color=results.RULE, lw=0.5, which="both"); a2.legend(frameon=False, fontsize=8, loc="lower right")
    a2.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{cfg['name']}: peak-flow frequency at the USGS gauges", x=0.03, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "frequency.png", dpi=110, facecolor=results.SURF)
    plt.close(fig)
