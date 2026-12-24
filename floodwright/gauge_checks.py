"""Checks on the downloaded gauge data: completeness, consistency, peaks, site facts."""
import numpy as np
import pandas as pd

from .usgs import STD_UTC_OFFSET

INK, INK2, SURF, RULE = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5df"
C_IV, C_DAILY, C_PEAK = "#2a78d6", "#eb6834", "#9a9992"
EMPTY = "no data in the event window although USGS lists the series as spanning it"


def _read(path, **kw):
    return pd.read_csv(path, **kw) if path.exists() else None


def water_year(t):
    t = pd.Timestamp(t)
    return t.year + 1 if t.month >= 10 else t.year


def analyse(cfg, g):
    """One row of facts per gauge, plus notes (level, kind, site, detail)."""
    gd = cfg["workdir"] / "gauges"
    start, end = pd.Timestamp(cfg["scenario"]["start"], tz="UTC"), pd.Timestamp(cfg["scenario"]["end"], tz="UTC")
    hours = (end - start).total_seconds() / 3600
    wy = water_year(cfg["scenario"]["start"])
    rows, notes, series = [], [], {}
    for r in g.itertuples():
        rec = {"site": r.site, "name": r.name, "inside_outline": r.inside_outline, "drainage_km2": r.drainage_km2,
               "datum_m": r.datum_m, "vertical_datum": r.vertical_datum, "iv_step_min": np.nan, "iv_covered_pct": np.nan,
               "iv_peak_m3s": np.nan, "daily_peak_m3s": np.nan, "peak_years": np.nan, "published_peak_m3s": np.nan,
               "published_peak_date": None}
        iv = _read(gd / "timeseries" / f"{r.site}_15min.csv", parse_dates=["time_utc"], index_col="time_utc")
        dv = _read(gd / "timeseries" / f"{r.site}_daily.csv", parse_dates=["date"], index_col="date")
        pk = _read(gd / "peaks" / f"{r.site}_peaks.csv", parse_dates=["date"])
        q = iv["discharge_m3s"].dropna().sort_index() if iv is not None and "discharge_m3s" in iv else None
        if r.iv_flow and (q is None or not len(q)):
            notes.append(("WARN", EMPTY, r.site, "15-minute flow"))
        if r.daily_flow and dv is None:
            notes.append(("WARN", EMPTY, r.site, "daily flow"))
        if q is not None and len(q):
            step = q.index.to_series().diff().dt.total_seconds().div(60).mode().iloc[0]
            edges = pd.DatetimeIndex([start]).append(q.index).append(pd.DatetimeIndex([end]))
            gap = pd.Series(edges[1:] - edges[:-1], index=edges[:-1]).dt.total_seconds() / 3600
            missing = gap[gap > max(1.0, 3 * step / 60)].sum()          # hours the record does not cover
            rec.update(iv_step_min=step, iv_covered_pct=round(100 * (1 - missing / hours), 1),
                       iv_largest_gap_h=round(gap.max(), 1), iv_gap_from_utc=gap.idxmax().strftime("%Y-%m-%d %H:%M"),
                       iv_peak_m3s=round(q.max(), 1), iv_peak_utc=q.idxmax().strftime("%Y-%m-%d %H:%M"))
            if rec["iv_covered_pct"] < 95:
                notes.append(("WARN", "15-minute flow has gaps", r.site, f"covers {rec['iv_covered_pct']}% of the window; "
                              f"largest gap {rec['iv_largest_gap_h']} h from {rec['iv_gap_from_utc']} UTC"))
            if dv is not None:
                loc = q.copy()
                loc.index = (q.index + pd.Timedelta(hours=STD_UTC_OFFSET.get(str(r.time_zone), 0))).tz_localize(None)
                day = loc.groupby(loc.index.normalize()).agg(["mean", "count"])
                day = day[day["count"] >= 0.9 * 1440 / step]["mean"]
                both = pd.concat([day, dv["discharge_m3s"]], axis=1, join="inner").dropna()
                if len(both):
                    rel = (both.iloc[:, 0] - both.iloc[:, 1]).abs() / both.iloc[:, 1].clip(lower=1e-6)
                    rec.update(daily_check_days=len(both), daily_check_median_pct=round(100 * rel.median(), 2),
                               daily_check_max_pct=round(100 * rel.max(), 1))
                    if rel.median() > 0.05:
                        notes.append(("WARN", "daily means from the 15-minute record differ from USGS daily values", r.site,
                                      f"{rec['daily_check_median_pct']}% (median)"))
        if dv is not None:
            rec.update(daily_days=len(dv), daily_peak_m3s=round(dv["discharge_m3s"].max(), 1),
                       daily_peak_date=dv["discharge_m3s"].idxmax().strftime("%Y-%m-%d"))
            ref = cfg["reference_daily_dir"] / f"{r.site}_discharge.csv" if cfg["reference_daily_dir"] else None
            if ref is not None and ref.exists():
                old = pd.read_csv(ref)
                old.index = pd.to_datetime(old.iloc[:, 0], utc=True).dt.tz_localize(None).dt.normalize()
                both = pd.concat([old["discharge_cms"], dv["discharge_m3s"]], axis=1, join="inner").dropna()
                if len(both):
                    rec.update(reference_days=len(both),
                               reference_max_diff_m3s=round(float((both.iloc[:, 0] - both.iloc[:, 1]).abs().max()), 3))
        if pk is not None and len(pk):
            rec.update(peak_years=len(pk), peak_record=f"{int(pk.water_year.min())}-{int(pk.water_year.max())}")
            ev = pk[(pk.water_year == wy) & (pk.date >= start.tz_localize(None) - pd.Timedelta(days=1))
                    & (pk.date <= end.tz_localize(None) + pd.Timedelta(days=1))]
            if len(ev):
                e = ev.iloc[0]
                rec.update(published_peak_m3s=round(e.peak_m3s, 1), published_peak_date=e.date.strftime("%Y-%m-%d"),
                           published_peak_stage_m=e.gauge_height_m, published_peak_codes=e.codes,
                           event_rank=f"{int((pk.peak_m3s > e.peak_m3s).sum()) + 1} of {len(pk)}")
                if pd.notna(rec["iv_peak_m3s"]):
                    rec["iv_peak_over_published"] = round(rec["iv_peak_m3s"] / e.peak_m3s, 3)
                    if rec["iv_peak_over_published"] < 0.9:
                        notes.append(("WARN", "15-minute record misses the crest", r.site,
                                      f"record peaks at {rec['iv_peak_m3s']} m3/s, published annual peak is {rec['published_peak_m3s']} m3/s"))
                    elif rec["iv_peak_over_published"] > 1.1:
                        notes.append(("WARN", "15-minute peak is more than 10% above the published annual peak", r.site, ""))
        if pd.notna(rec["iv_peak_m3s"]) or pd.notna(rec["daily_peak_m3s"]):
            if pd.isna(r.datum_m):
                notes.append(("WARN", "no gauge datum (levels cannot be turned into elevations)", r.site, str(r.name)))
            elif str(r.vertical_datum) != "NAVD88":
                notes.append(("WARN", "gauge datum is not NAVD88 (convert before comparing with the DEM)", r.site, str(r.vertical_datum)))
            if pd.isna(r.drainage_km2):
                notes.append(("WARN", "no drainage area", r.site, str(r.name)))
        if pd.notna(rec["daily_peak_m3s"]) and pd.isna(rec["iv_peak_m3s"]):
            notes.append(("INFO", "daily flow only for the event", r.site, f"{r.name}, {r.drainage_km2} km2"))
        rows.append(rec)
        series[r.site] = (q, dv["discharge_m3s"] if dv is not None else None)
    return pd.DataFrame(rows), notes, series


def _event(t):
    return t[t["iv_peak_m3s"].notna() | t["daily_peak_m3s"].notna()].sort_values("drainage_km2", ascending=False)


def report(cfg, g, t, notes, log=print):
    out = cfg["workdir"] / "checks"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "gauge_checks.csv", index=False)
    ev = _event(t)
    n = {k: sum(1 for x in notes if x[0] == k) for k in ("FAIL", "WARN", "INFO")}
    head = [f"Gauge data check: {cfg['name']}, {cfg['scenario']['start']} to {cfg['scenario']['end']}", "",
            f"Gauges in the search area: {len(g)} ({int(g.inside_outline.sum())} inside the study outline)",
            f"  15-minute flow in the event window: {int(t['iv_peak_m3s'].notna().sum())}",
            f"  daily flow only:                    {int((t['daily_peak_m3s'].notna() & t['iv_peak_m3s'].isna()).sum())}",
            f"  annual-peak files:                  {int(t['peak_years'].notna().sum())}",
            "", f"Result: {n['FAIL']} FAIL, {n['WARN']} WARN, {n['INFO']} INFO", ""]
    short, full = [], []
    for level in ("FAIL", "WARN", "INFO"):
        for kind in dict.fromkeys(x[1] for x in notes if x[0] == level):
            items = [(s, d) for k, kd, s, d in notes if k == level and kd == kind]
            short.append(f"{level:4s} {kind}: {len(items)} gauge(s)")
            full += [short[-1]] + [f"       {s}  {d}".rstrip() for s, d in items]
    cols = [c for c in ("site", "name", "drainage_km2", "iv_covered_pct", "iv_largest_gap_h", "iv_peak_m3s", "daily_peak_m3s",
                        "published_peak_m3s", "published_peak_date", "event_rank", "daily_check_median_pct",
                        "reference_max_diff_m3s", "datum_m", "vertical_datum") if c in ev]
    with pd.option_context("display.width", 250, "display.max_colwidth", 34):
        table = ["", "Gauges with event flow data (largest drainage area first):", ev[cols].to_string(index=False, na_rep="-")]
    (out / "gauge_report.txt").write_text("\n".join(head + full + table), encoding="utf-8")
    log("\n".join(head + short))
    log(f"checks: full report in {out / 'gauge_report.txt'}")
    return n


def figure(cfg, dom, g, t, series, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 8.5})
    ev = _event(t).head(15)
    ncol = 3
    nrow = max(int(np.ceil(len(ev) / ncol)), 3)
    height = 1.2 + 1.75 * nrow
    fig = plt.figure(figsize=(15, height), facecolor=SURF)
    gs = fig.add_gridspec(nrow, ncol + 2, width_ratios=[1.25, 0.06, 1, 1, 1], hspace=0.62, wspace=0.3,
                          left=0.045, right=0.985, top=1 - 0.75 / height, bottom=0.5 / height)
    ax = fig.add_subplot(gs[:, 0])
    ax.set_facecolor(SURF)
    dom["search"].boundary.plot(ax=ax, color="#b9b8b1", linewidth=0.8, linestyle="--")
    dom["outline"].plot(ax=ax, color="#eeede8", edgecolor=INK2, linewidth=0.9)
    tt = t.set_index("site")
    cls = np.where(tt.loc[g.site, "iv_peak_m3s"].notna(), 0, np.where(tt.loc[g.site, "daily_peak_m3s"].notna(), 1, 2))
    for k, (c, ms) in enumerate(((C_IV, 62), (C_DAILY, 62), (C_PEAK, 16))):
        s = g[cls == k]
        ax.scatter(s.lon, s.lat, s=ms, color=c, edgecolor="white", lw=0.9, zorder=5 - k)
    lab = g[g.site.isin(set(ev.site))]
    k = 1 / np.cos(np.radians(float(g.lat.mean())))
    for r in lab.itertuples():                      # push each label away from its nearest labelled neighbours
        dx, dy = (r.lon - lab.lon) / k, r.lat - lab.lat
        d2 = dx ** 2 + dy ** 2
        w = np.where(d2 > 0, 1 / np.maximum(d2, 1e-6), 0)
        vx, vy = float((dx * w).sum()), float((dy * w).sum())
        nrm = np.hypot(vx, vy) or 1.0
        ox, oy = 9 * vx / nrm, 9 * vy / nrm
        ax.annotate(r.site, (r.lon, r.lat), xytext=(ox, oy), textcoords="offset points", fontsize=6.5, color=INK,
                    ha="left" if ox >= 0 else "right", va="bottom" if oy >= 0 else "top")
    ax.set_aspect(k)
    ax.set_anchor("N")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=C_IV, mec="white", ms=8, label="15-minute flow in the event"),
                       Line2D([], [], marker="o", ls="", mfc=C_DAILY, mec="white", ms=8, label="Daily flow only"),
                       Line2D([], [], marker="o", ls="", mfc=C_PEAK, mec="white", ms=5, label="No flow data in the event"),
                       Line2D([], [], color=INK2, lw=0.9, label="Study outline"),
                       Line2D([], [], color="#b9b8b1", lw=0.8, ls="--", label="Gauge search area"),
                       Line2D([], [], color=C_IV, lw=1.3, label="Hydrographs: 15-minute flow"),
                       Line2D([], [], color=C_DAILY, lw=1.3, label="Hydrographs: daily mean flow"),
                       Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=5.5, label="Hydrographs: published annual peak")],
              loc="upper left", bbox_to_anchor=(0, -0.11), fontsize=7.5, frameon=False)
    ax.set_title(f"USGS gauges found ({len(g)})", loc="left", fontweight="bold", fontsize=10)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    t0, t1 = pd.Timestamp(cfg["scenario"]["start"]), pd.Timestamp(cfg["scenario"]["end"])
    for i, r in enumerate(ev.itertuples()):
        a = fig.add_subplot(gs[i // ncol, 2 + i % ncol])
        q, dv = series[r.site]
        top = 0
        if dv is not None and len(dv):
            x = list(dv.index) + [dv.index[-1] + pd.Timedelta(days=1)]
            a.step(x, list(dv.values) + [dv.values[-1]], where="post", color=C_DAILY, lw=1.3)
            top = dv.max()
        if q is not None and len(q):
            qq = q.copy(); qq.index = qq.index.tz_localize(None)
            qq = qq.resample(f"{int(r.iv_step_min)}min").mean()            # leaves gaps empty so the line breaks there
            a.plot(qq.index, qq.values, color=C_IV, lw=1.3)
            top = max(top, q.max())
        if pd.notna(r.published_peak_m3s):
            a.plot(pd.Timestamp(r.published_peak_date) + pd.Timedelta(hours=12), r.published_peak_m3s, "o", ms=5.5,
                   mfc=INK, mec="white", mew=0.9, zorder=6)
            top = max(top, r.published_peak_m3s)
        a.set_xlim(t0, t1); a.set_ylim(0, top * 1.15 if top > 0 else 1)
        a.xaxis.set_major_locator(mdates.DayLocator(interval=4)); a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        a.grid(axis="y", color=RULE, lw=0.6); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False); a.set_facecolor(SURF)
        area = f"{r.drainage_km2:,.0f} km²" if pd.notna(r.drainage_km2) else "area unknown"
        a.set_title(f"{str(r.name).title().replace(', Tn', '')[:48]}\n{r.site} · {area}", loc="left", fontsize=7.5)
        if i % ncol == 0:
            a.set_ylabel("Flow (m³/s)")
    fig.suptitle(f"Gauge data for {cfg['name']}: {t0:%d %b} to {t1:%d %b %Y} (times in UTC), {len(ev)} largest gauges with event flow",
                 x=0.045, ha="left", fontsize=12, fontweight="bold")
    p = cfg["workdir"] / "checks" / "gauge_overview.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    log(f"checks: figure saved to {p}")
    return p


def run(cfg, dom, g, log=print):
    t, notes, series = analyse(cfg, g)
    n = report(cfg, g, t, notes, log)
    figure(cfg, dom, g, t, series, log)
    return n
