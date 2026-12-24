"""Read a case configuration (JSON). Paths in it are relative to the config file."""
import json
from pathlib import Path

DEFAULTS = {
    "resolution_m": 90,             # model cell size
    "grid_buffer_m": 2000,          # model grid extends this far beyond the study outline
    "gauge_search_buffer_m": 10000, # gauges are searched this far beyond the outline
    "min_peak_years": 10,           # annual-peak records shorter than this are not downloaded
    "reference_daily_dir": None,    # optional folder of earlier <site>_discharge.csv files to compare with
    # raster stage
    "ee_project": None,             # Earth Engine Cloud project (or environment variable EE_PROJECT)
    "dem_fine_m": 10,               # DEM is downloaded at this cell size, then averaged onto the model grid
    "landcover_year": None,         # default: year of the event (or the latest year for design floods)
    "river_min_area_km2": 25,       # streams draining less than this are not traced as river channels
    "bankfull_region": "USA",       # Bieger et al. (2015) region for bankfull width/depth, e.g. "Interior Low Plateaus"
    "manning_n": {},                # overrides of the land-cover Manning's n table, e.g. {"24": 0.2}
    "reference_dem": None,          # optional earlier DEM of the area to compare with (any grid)
    "close_loops_km": 25,           # a river leaving the active area and coming back within this distance is added to it
    # model stage (LISFLOOD-FP)
    "lisflood_exe": None,           # path to lisflood.exe (default: found on PATH)
    "channel_manning_n": 0.035,     # Manning's n of the river channels
    "channel_depth_factor": 1.0,    # channel depth = this x the Bieger bankfull depth (set by calibration)
    "wave_celerity_m_s": 1.0,       # flood-wave speed used to move gauge flows to where they enter the model
    "share_max_area_km2": 2000,     # gauges draining up to this share their flow with the ungauged streams above them
    "save_interval_h": 12,          # water depth maps written every this many hours (the peak map is always written)
    "fill_pits_deeper_m": 30,       # closed pits deeper than this (quarries) are raised to their spill level; None keeps them
    "start_water": "normal",        # "normal": rivers start at the depth of the starting flow; "dry": empty
    "design_max_scale": 3.0,        # design floods: a gauge record scaled by more than this (or less than 1/this) is left out
    # results stage
    "animation_interval_h": 3,      # snapshots for the flood animation every this many hours; None: no animation
    "keep_animation_snapshots": False,  # keep the extra ASCII snapshots once they are packed into the animation file
    "results_zoom_km": None,        # side of the zoomed map; default: a third of the grid, at least 15 km
    # calibrate stage: every combination is run (sequentially) and scored against the gauge peak levels
    # infiltration_factor: the rain calibration (calibrate --kind combined)
    "calibration": {"channel_depth_factor": [1.0, 0.8, 0.6], "channel_manning_n": [0.035, 0.05],
                    "infiltration_factor": [1.0, 0.5, 0.25, 0.1, 0.0]},
    "calibration_workers": 1,       # calibration runs at the same time (each gets its share of the CPU cores)
    # rain on the grid: pluvial runs (rain only, rivers at their starting flow) and combined runs (rain plus the
    # river inflows from outside the active area); see rain.py
    "pluvial": {
        "storm_duration_h": 24,     # design storm: nested storm of this many hours (every shorter duration at its T-year depth)
        "recession_h": 24,          # design storm: simulated hours after the rain stops
        "point_rainfall": True,     # raise the 1/8-degree NLDAS cell values to point values (inverse TP-29 areal reduction)
        "first_year": 1979,         # first year of the rain frequency analysis (NLDAS-2 starts in 1979)
        "infiltration_factor": 1.0, # multiplies the soil infiltration rates (calibration)
        "drain_rate_mm_h": 0.0,     # storm drains: extra loss on the paved part of a cell; 0 = no drainage
        "free_edges": True,         # rain runs: water can leave across the whole edge of the active area
    },
    # what the `all` stage (Case.run_all) makes: the event for each kind, then a T-year flood for each return period
    # (fluvial and pluvial runs; the T-year combined map when both are there), then the maps
    "plan": {"kinds": ["fluvial"], "return_periods": []},
}
REQUIRED = ("name", "study_area", "workdir", "scenario")
KINDS = ("fluvial", "pluvial", "combined")


def folder_and_tag(return_period=None, kind="fluvial"):
    """Model folder and file tag of a scenario: the event or a T-year flood, and the kind of flooding.
    fluvial: model/ or model_T<T>/ (as before); pluvial and combined: model_<kind>/ or model_T<T>_<kind>/."""
    base = f"T{float(return_period):g}" if return_period else ""
    tail = "" if kind == "fluvial" else kind
    parts = [p for p in (base, tail) if p]
    return ("model_" + "_".join(parts)) if parts else "model", ("_" + "_".join(parts)) if parts else ""


def scenario_name(return_period=None, kind="fluvial"):
    """Name used for the exported maps: event_fluvial, T100_pluvial, ..."""
    return f"{'T%g' % float(return_period) if return_period else 'event'}_{kind}"


def load(path, return_period=None, kind="fluvial"):
    """return_period: a design flood of that many years instead of the event in `scenario` (the event then gives
    the time window and the hydrograph shapes); its model goes to model_T<years>/.
    kind: "fluvial" (river inflows only), "pluvial" (rain on the grid, rivers at their starting flow) or
    "combined" (rain plus the inflows from outside the active area; event only: a T-year combined map is the
    larger depth of the T-year fluvial and pluvial maps)."""
    path = Path(path).resolve()
    user = json.loads(path.read_text(encoding="utf-8"))
    cfg = {**DEFAULTS, **user}
    cfg["pluvial"] = {**DEFAULTS["pluvial"], **(user.get("pluvial") or {})}
    cfg["calibration"] = {**DEFAULTS["calibration"], **(user.get("calibration") or {})}
    cfg["plan"] = {**DEFAULTS["plan"], **(user.get("plan") or {})}
    bad = [k for k in cfg["plan"]["kinds"] if k not in KINDS]
    if bad:
        raise SystemExit(f"plan.kinds: unknown {bad}; use {list(KINDS)}")
    if any(float(T) <= 1 for T in cfg["plan"]["return_periods"]):
        raise SystemExit("plan.return_periods: every return period must be more than 1 year")
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise SystemExit(f"{path.name}: missing keys {missing}")
    for key in ("study_area", "workdir", "reference_daily_dir", "reference_dem", "lisflood_exe"):
        if cfg[key]:
            cfg[key] = (path.parent / cfg[key]).resolve()
    sc = cfg["scenario"]
    if sc.get("type") != "event" or not sc.get("start") or not sc.get("end"):
        raise SystemExit('scenario must be {"type": "event", "start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}')
    if kind not in KINDS:
        raise SystemExit(f"kind must be one of {KINDS}")
    if kind == "combined" and return_period:
        raise SystemExit("a T-year combined map is made from the T-year fluvial and pluvial runs (maps stage); "
                         "combined runs are for events")
    cfg["config_path"] = path
    cfg["kind"] = kind
    cfg["model_folder"], cfg["tag"] = folder_and_tag(return_period, kind)
    if return_period:
        T = float(return_period)
        cfg["scenario"] = {**sc, "type": "design", "return_period": T}
    cfg["workdir"].mkdir(parents=True, exist_ok=True)
    return cfg
