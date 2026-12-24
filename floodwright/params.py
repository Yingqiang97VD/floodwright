"""Every setting of a case, described once: the guided window builds its forms from this list, so the window,
the config file and the README cannot disagree. Keys with a dot are nested ("pluvial.infiltration_factor" is
cfg["pluvial"]["infiltration_factor"]). Defaults come from config.DEFAULTS.

Each entry: key, page (the window step that shows it), label, type, help, and for numbers min/max/step/decimals,
for choices the list. advanced=True folds it under "More settings".
"""
import json
from pathlib import Path

from . import config

BIEGER_REGIONS = ["USA", "Laurentian Upland", "Atlantic Plain", "Appalachian Highlands", "Appalachian Plateaus",
                  "Blue Ridge", "New England", "Piedmont", "Valley and Ridge", "Interior Plains", "Central Lowland",
                  "Great Plains", "Interior Low Plateaus", "Interior Highlands", "Ozark Plateaus", "Rocky Mountain System",
                  "Middle Rocky Mountains", "Northern Rocky Mountains", "Southern Rocky Mountains", "Wyoming Basin",
                  "Intermontane Plateaus", "Basin and Range", "Colorado Plateaus", "Columbia Plateau",
                  "Pacific Mountain System", "Cascade-Sierra Mountains", "Pacific Border"]

P = [
    # ---- study area and grid
    dict(key="resolution_m", page="area", label="Model cell size", type="int", unit="m", min=30, max=1000, step=10,
         help="Smaller cells show more detail but take much longer: halving the cell size makes a run about 8 times "
              "longer. Must be a multiple of the DEM download size (10 m). 90 m suits a county."),
    dict(key="grid_buffer_m", page="area", label="Margin around the area", type="int", unit="m", min=0, max=20000, step=500,
         help="The model reaches this far beyond the study outline, so water at the edge of the area is not cut off."),
    dict(key="gauge_search_buffer_m", page="area", label="Gauge search margin", type="int", unit="m", min=0, max=50000,
         step=1000, help="USGS gauges are searched this far beyond the outline (inflows often come from just outside)."),
    # ---- scenario: rain
    dict(key="pluvial.storm_duration_h", page="scenario", label="Design storm length", type="int", unit="h", min=1, max=72,
         help="Length of the design rain storm. One nested storm holds every shorter duration at its T-year depth."),
    dict(key="pluvial.recession_h", page="scenario", label="Time after the rain", type="int", unit="h", min=0, max=96,
         help="Hours simulated after the design rain stops, so the water can drain to the rivers."),
    dict(key="pluvial.point_rainfall", page="scenario", label="Point rainfall", type="bool", advanced=True,
         help="Raise the 1/8-degree NLDAS rain to point values (inverse TP-29 areal reduction)."),
    dict(key="pluvial.first_year", page="scenario", label="First year of the rain record", type="int", min=1979, max=2030,
         advanced=True, help="Start of the rain frequency analysis (NLDAS-2 begins in 1979)."),
    dict(key="design_max_scale", page="scenario", label="Largest flow scaling", type="float", min=1, max=10, decimals=1,
         advanced=True, help="Design floods reuse the event's hydrograph shapes. A gauge record that would be scaled by "
                             "more than this is left out, because the event was no flood there."),
    # ---- data
    dict(key="dem_fine_m", page="data", label="DEM download cell size", type="choice", choices=[10, 30], unit="m",
         help="The 3DEP elevation is downloaded at this size and averaged onto the model cells."),
    dict(key="landcover_year", page="data", label="Land cover year", type="optint", min=1985, max=2025,
         help="Year of the NLCD land cover. Empty: the year of the event (or the latest year)."),
    dict(key="min_peak_years", page="data", label="Shortest peak record", type="int", unit="years", min=1, max=100,
         advanced=True, help="Annual-peak records shorter than this are not used for flood frequency."),
    dict(key="river_min_area_km2", page="data", label="Smallest river traced", type="float", unit="km²", min=1, max=1000,
         decimals=0, help="Streams draining less than this are not modelled as channels (rain still flows over the ground)."),
    dict(key="bankfull_region", page="data", label="River size region", type="choice", choices=BIEGER_REGIONS,
         help="Region of the Bieger et al. (2015) curves that give each river its bankfull width and depth from its "
              "drainage area. Pick the physiographic region of the study area; 'USA' is the national curve."),
    dict(key="close_loops_km", page="data", label="Close river loops within", type="float", unit="km", min=0, max=200,
         decimals=0, advanced=True, help="A river that leaves the area and comes back within this distance is added to it."),
    dict(key="reference_dem", page="data", label="Reference DEM to compare with", type="path", advanced=True,
         help="Optional earlier DEM of the area, only for the data check."),
    dict(key="reference_daily_dir", page="data", label="Reference gauge files", type="dir", advanced=True,
         help="Optional folder of earlier <site>_discharge.csv files, only for the data check."),
    # ---- model
    dict(key="channel_manning_n", page="model", label="River channel roughness (Manning's n)", type="float", min=0.01,
         max=0.2, decimals=3, step=0.005, help="Friction of the river channels. Set by the calibration step."),
    dict(key="channel_depth_factor", page="model", label="River channel depth factor", type="float", min=0.2, max=3,
         decimals=2, step=0.05, help="Channel depth = this x the bankfull depth of the region curve. Set by the calibration step."),
    dict(key="pluvial.infiltration_factor", page="model", label="Infiltration factor", type="float", min=0, max=3,
         decimals=2, step=0.05, help="Multiplies the soil infiltration rates in rain runs (0: no infiltration). "
                                     "Set by the rain calibration."),
    dict(key="pluvial.drain_rate_mm_h", page="model", label="Storm drain capacity", type="float", unit="mm/h", min=0,
         max=100, decimals=1, help="Extra loss on paved ground for storm drains. 0 = no drains (there is no US-wide drain data)."),
    dict(key="start_water", page="model", label="Rivers at the start", type="choice", choices=["normal", "dry"],
         help="normal: rivers start at the depth of their first flow; dry: they start empty."),
    dict(key="save_interval_h", page="model", label="Depth map every", type="float", unit="h", min=0.25, max=48, decimals=2,
         help="How often a depth map is written (the highest depth is always written)."),
    dict(key="animation_interval_h", page="model", label="Animation frame every", type="optfloat", unit="h", min=0.25,
         max=24, decimals=2, help="Snapshots for the flood animation. Empty: no animation."),
    dict(key="wave_celerity_m_s", page="model", label="Flood wave speed", type="float", unit="m/s", min=0.1, max=10,
         decimals=1, advanced=True, help="Used to move gauge flows to where they enter the model."),
    dict(key="share_max_area_km2", page="model", label="Gauges shared with ungauged streams up to", type="float", unit="km²",
         min=0, max=100000, decimals=0, advanced=True,
         help="Gauges draining up to this area share their flow with the ungauged streams above them."),
    dict(key="fill_pits_deeper_m", page="model", label="Fill pits deeper than", type="optfloat", unit="m", min=1, max=500,
         decimals=0, advanced=True, help="Closed pits deeper than this (quarries) are raised to their spill level. Empty: keep them."),
    dict(key="pluvial.free_edges", page="model", label="Water leaves across the whole edge (rain runs)", type="bool",
         advanced=True, help="Rain on the far side of a divide can leave the model instead of piling up at its edge."),
    dict(key="keep_animation_snapshots", page="model", label="Keep animation snapshots", type="bool", advanced=True,
         help="Keep the ASCII snapshots after they are packed into the animation file (uses much disk)."),
    dict(key="lisflood_exe", page="model", label="LISFLOOD-FP program", type="path", advanced=True,
         help="Path to lisflood.exe. Empty: found on PATH."),
    # ---- calibration
    dict(key="calibration.channel_depth_factor", page="calibration", label="Channel depth factors to try", type="list",
         help="Each combination of a depth factor and a roughness is one run."),
    dict(key="calibration.channel_manning_n", page="calibration", label="Channel roughness values to try", type="list",
         help="Manning's n of the channels."),
    dict(key="calibration.infiltration_factor", page="calibration", label="Infiltration factors to try (rain)", type="list",
         help="One combined event run per factor, scored on the flows of the gauges fed mostly by rain."),
    dict(key="calibration_workers", page="calibration", label="Runs at the same time", type="int", min=1, max=16,
         help="Calibration runs are independent; on a computer with many cores a few can run at once."),
]
BY_KEY = {p["key"]: p for p in P}
STEP_KEYS = {}
for _p in P:
    STEP_KEYS.setdefault(_p["page"], []).append(_p["key"])

def default(key):
    return get(config.DEFAULTS, key)


def get(d, key, fallback=None):
    cur = d
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return fallback
        cur = cur[part]
    return cur


def value(user, key):
    """The value in effect: the user's config, else the default."""
    v = get(user, key, fallback=_MISSING)
    return default(key) if v is _MISSING else v


def put(d, key, v):
    parts = key.split(".")
    cur = d
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = v


def drop(d, key):
    parts = key.split(".")
    cur = d
    for part in parts[:-1]:
        if part not in cur:
            return
        cur = cur[part]
    cur.pop(parts[-1], None)
    if len(parts) > 1 and not cur:
        drop(d, ".".join(parts[:-1]))


class _Missing:
    pass


_MISSING = _Missing()


def read_user(path):
    """The config file as written (no defaults merged)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_user(path, user):
    """Write the config; settings equal to their default are left out, so the file lists only choices made."""
    out = json.loads(json.dumps(user))
    for p in P:
        v = get(out, p["key"], fallback=_MISSING)
        if v is not _MISSING and _same(v, default(p["key"])):
            drop(out, p["key"])
    Path(path).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 1e-12
    return a == b
