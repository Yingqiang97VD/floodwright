"""USGS gauges: find them in an area, download flows, levels, annual peaks and site facts.

Uses the `dataretrieval` package. No login is needed. If the environment variable
API_USGS_PAT holds a USGS API key, dataretrieval uses it (higher request limits);
this module never reads or stores a key itself (it only checks whether one is set, to explain a rate limit).
"""
import os
import time
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd

CFS, FT, MI2 = 0.028316846592, 0.3048, 2.589988110336
Q, H = "00060", "00065"           # discharge, gauge height
MAX_STAGE_M = 60.0                # a peak "gauge height" above this is an elevation, not a stage (see peaks)
STD_UTC_OFFSET = {"EST": -5, "CST": -6, "MST": -7, "PST": -8, "AKST": -9, "HST": -10, "AST": -4}


def _call(fn, label, tries=4, **kw):
    """Call a dataretrieval function; wait and retry on rate limits or server errors."""
    for k in range(tries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = fn(**kw)
            return r[0] if isinstance(r, tuple) else r
        except Exception as e:  # noqa: BLE001 - dataretrieval raises several types
            msg = " ".join(str(e).split())[:200]
            if k == tries - 1:
                if "429" in msg and not os.environ.get("API_USGS_PAT"):
                    msg = ("USGS limits the number of requests per hour without an API key, and the limit is reached. "
                           "Wait an hour and run again (files already downloaded are kept), or get a free key at "
                           "https://api.waterdata.usgs.gov/signup/ and put it in the environment variable API_USGS_PAT.")
                raise RuntimeError(f"USGS request failed ({label}): {msg}") from e
            time.sleep(20 * (k + 1) if "429" in msg else 3 * (k + 1))


def _utc(s):
    return pd.to_datetime(s, utc=True, errors="coerce")


def discover(search, start, end, log=print):
    """Series available at stream gauges inside `search` (GeoDataFrame, EPSG:4326)."""
    from dataretrieval import waterdata
    bbox = [round(float(v), 5) for v in search.total_bounds]
    parts = [_call(waterdata.get_time_series_metadata, f"series list {p}", bbox=bbox, parameter_code=p) for p in (Q, H)]
    m = pd.concat([p for p in parts if p is not None and len(p)], ignore_index=True)
    m = gpd.GeoDataFrame(m, geometry="geometry", crs=4326)
    m = m[m.within(search.union_all())].copy()
    m["b"] = _utc(m["begin_utc"] if "begin_utc" in m else m["begin"])
    m["e"] = _utc(m["end_utc"] if "end_utc" in m else m["end"])
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    covers = (m.b <= t1) & (m.e >= t0)
    inst = (m.computation_identifier == "Instantaneous") & (m.computation_period_identifier == "Points")
    daily = (m.statistic_id == "00003") & (m.computation_period_identifier == "Daily")
    peak = m.computation_identifier == "Max At Event Time"
    rows = []
    for gid, g in m.groupby("monitoring_location_id"):
        i = g.index
        pk = g[peak.loc[i] & (g.parameter_code == Q)]
        rows.append({
            "site": gid.replace("USGS-", ""), "lon": g.geometry.iloc[0].x, "lat": g.geometry.iloc[0].y,
            "iv_flow": bool((covers.loc[i] & inst.loc[i] & (g.parameter_code == Q)).any()),
            "iv_stage": bool((covers.loc[i] & inst.loc[i] & (g.parameter_code == H)).any()),
            "daily_flow": bool((covers.loc[i] & daily.loc[i] & (g.parameter_code == Q)).any()),
            "peak_first": pk.b.min().year if len(pk) else None, "peak_last": pk.e.max().year if len(pk) else None,
        })
    d = pd.DataFrame(rows).sort_values("site").reset_index(drop=True)
    log(f"gauges: {len(d)} with flow or level series in the search area; in the event window "
        f"{int(d.iv_flow.sum())} have 15-minute flow, {int((d.daily_flow & ~d.iv_flow).sum())} daily flow only")
    return d


def site_info(sites, log=print):
    from dataretrieval import waterdata
    out = []
    for k in range(0, len(sites), 50):
        df = _call(waterdata.get_monitoring_locations, "site facts",
                   monitoring_location_id=["USGS-" + s for s in sites[k:k + 50]], skip_geometry=True)
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    return pd.DataFrame({
        "site": df.monitoring_location_number.astype(str),
        "name": df.monitoring_location_name,
        "drainage_km2": (num("drainage_area") * MI2).round(1),
        "datum_m": (num("altitude") * FT).round(3),
        "datum_ft": num("altitude"),
        "vertical_datum": df.get("vertical_datum"),
        "datum_accuracy_ft": num("altitude_accuracy"),
        "huc12": df.get("hydrologic_unit_code"),
        "time_zone": df.get("time_zone_abbreviation"),
    })


def _chunks(start, end, days=360):
    a, end = pd.Timestamp(start), pd.Timestamp(end)
    while a < end:
        b = min(a + pd.Timedelta(days=days), end)
        yield f"{a:%Y-%m-%dT%H:%M:%SZ}/{b:%Y-%m-%dT%H:%M:%SZ}"
        a = b


def continuous(site, code, start, end):
    """15-minute (instantaneous) values as a Series indexed by UTC time; SI units."""
    from dataretrieval import waterdata
    parts = [_call(waterdata.get_continuous, f"{site} {code} 15-minute", monitoring_location_id="USGS-" + site,
                   parameter_code=code, time=t) for t in _chunks(start, end)]
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return pd.DataFrame(columns=["value", "approval", "qualifier"])
    df = pd.concat(parts, ignore_index=True)
    df["time_utc"] = _utc(df["time"])
    df = df.dropna(subset=["time_utc"]).drop_duplicates("time_utc").set_index("time_utc").sort_index()
    val = pd.to_numeric(df["value"], errors="coerce") * (CFS if code == Q else FT)
    return pd.DataFrame({"value": val, "approval": df.get("approval_status"), "qualifier": df.get("qualifier")})


def daily(site, start, end):
    from dataretrieval import waterdata
    df = _call(waterdata.get_daily, f"{site} daily", monitoring_location_id="USGS-" + site, parameter_code=Q,
               statistic_id="00003", time=f"{pd.Timestamp(start):%Y-%m-%d}/{pd.Timestamp(end):%Y-%m-%d}")
    if df is None or not len(df):
        return pd.Series(dtype=float, name="discharge_m3s")
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").values * CFS,
                  index=pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize(), name="discharge_m3s")
    return s[~s.index.duplicated()].sort_index()


# Qualifiers of the Water Data peaks API -> the codes of the old USGS peak-flow file (checked on 52 Nashville gauges,
# Dec 2026: every coded year matched). frequency.py reads the codes (3 dam failure; 5, 6 regulated).
PEAK_CODES = {"MAXDAILYMEAN": "1", "ESTIMATED": "2", "DAMFAILURE": "3", "LESSTHAN": "4", "UNKNOWNREGULATION": "5",
              "REGULATED": "6", "HISTORIC": "7", "URBAN": "C", "REVISED": "R"}


def _peak_codes(q):
    q = q if isinstance(q, (list, tuple, np.ndarray)) else ([] if q is None or (isinstance(q, float) and q != q) else [q])
    codes = [PEAK_CODES.get(str(x), str(x)) for x in q]
    return ",".join(codes) if codes else None


def peaks(site):
    """Annual peak flows (water years) from the USGS Water Data peaks API, with the gauge height of the same flood
    (the water year's stage peak, kept only when it falls within a day of the flow peak). SI units."""
    from dataretrieval import waterdata
    empty = pd.DataFrame(columns=["date", "water_year", "peak_m3s", "gauge_height_m", "codes"])
    df = _call(waterdata.get_peaks, f"{site} annual peaks", monitoring_location_id="USGS-" + site,
               parameter_code=[Q, H], skip_geometry=True)
    if isinstance(df, tuple):
        df = df[0]
    if df is None or not len(df):
        return empty
    df = df.assign(value=pd.to_numeric(df["value"], errors="coerce"),
                   date=pd.to_datetime(df["time"], errors="coerce"))
    q = df[(df.parameter_code == Q) & df.value.notna()].sort_values("value").groupby("water_year").tail(1)
    if not len(q):
        return empty
    h = df[(df.parameter_code == H) & df.value.notna()].sort_values("value").groupby("water_year").tail(1)
    h = h.set_index("water_year")
    out = pd.DataFrame({"date": q.date.dt.tz_localize(None) if q.date.dt.tz is not None else q.date,
                        "water_year": q.water_year.astype(int).values, "peak_m3s": q.value.values * CFS,
                        "codes": q.qualifier.map(_peak_codes).values})
    gh = []
    for r in out.itertuples():
        if r.water_year in h.index and pd.notna(r.date) and pd.notna(h.loc[r.water_year, "date"]) and \
                abs((pd.Timestamp(h.loc[r.water_year, "date"]).tz_localize(None) - r.date).days) <= 1:
            gh.append(h.loc[r.water_year, "value"] * FT)
        else:
            gh.append(np.nan)
    # A few stations (dam tailwaters, e.g. 03426310 Old Hickory) publish their stage peaks as a water-surface
    # elevation, not a height above the gauge datum; no river stage is anywhere near 60 m, so those are dropped
    # (the old peak-flow file left them empty too).
    out["gauge_height_m"] = [g if g == g and g <= MAX_STAGE_M else np.nan for g in gh]
    return out[["date", "water_year", "peak_m3s", "gauge_height_m", "codes"]].sort_values("water_year").reset_index(drop=True)


def run(cfg, dom, log=print, refresh=False):
    """Gauge stage: writes <workdir>/gauges/ and returns the gauge table."""
    out = cfg["workdir"] / "gauges"
    ts, pk = out / "timeseries", out / "peaks"
    for p in (ts, pk):
        p.mkdir(parents=True, exist_ok=True)
    start, end = cfg["scenario"]["start"], cfg["scenario"]["end"]
    table = out / "gauges.csv"
    if table.exists() and not refresh:
        g = pd.read_csv(table, dtype={"site": str, "huc12": str})
        log(f"gauges: using the existing list of {len(g)} gauges (add --refresh to query USGS again)")
    else:
        g = discover(dom["search"], start, end, log)
        g = g.merge(site_info(g.site.tolist(), log), on="site", how="left")
        pts = gpd.GeoSeries(gpd.points_from_xy(g.lon, g.lat), crs=4326)
        g.insert(3, "inside_outline", pts.within(dom["outline"].union_all()).values)
        g.to_csv(table, index=False)
    n_iv = n_dv = n_pk = 0
    for r in g.itertuples():
        f_iv, f_dv, f_pk = ts / f"{r.site}_15min.csv", ts / f"{r.site}_daily.csv", pk / f"{r.site}_peaks.csv"
        if (r.iv_flow or r.iv_stage) and (refresh or not f_iv.exists()):
            q = continuous(r.site, Q, start, end) if r.iv_flow else None
            h = continuous(r.site, H, start, end) if r.iv_stage else None
            cols = {}
            if q is not None and len(q):
                cols["discharge_m3s"], cols["flow_approval"], cols["flow_qualifier"] = q.value.round(4), q.approval, q.qualifier
            if h is not None and len(h):
                cols["stage_m"] = h.value.round(4)
            if cols:
                pd.DataFrame(cols).sort_index().rename_axis("time_utc").to_csv(f_iv, date_format="%Y-%m-%dT%H:%M:%SZ")
                n_iv += 1
        if r.daily_flow and (refresh or not f_dv.exists()):
            d = daily(r.site, start, end)
            if len(d):
                d.round(4).rename_axis("date").to_csv(f_dv, date_format="%Y-%m-%d")
                n_dv += 1
        years = (r.peak_last - r.peak_first + 1) if pd.notna(r.peak_first) else 0
        if years >= cfg["min_peak_years"] and (refresh or not f_pk.exists()):
            try:
                p = peaks(r.site)
            except RuntimeError as e:
                log(f"  warning: {e}")
                continue
            if len(p):
                p.round({"peak_m3s": 4, "gauge_height_m": 4}).to_csv(f_pk, index=False, date_format="%Y-%m-%d")
                n_pk += 1
    log(f"gauges: downloaded {n_iv} 15-minute files, {n_dv} daily files, {n_pk} annual-peak files into {out}")
    return g
