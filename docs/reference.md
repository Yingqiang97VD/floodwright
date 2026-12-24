# Floodwright reference

Every command, setting, data source, method and check. To install Floodwright and run a first case, see the
[tutorial](tutorial.md).

Three kinds of flooding (`--kind`):

| Kind | Water in the model | Event | T-year |
|---|---|---|---|
| `fluvial` | river inflows from the gauge records | yes | flow frequency (LP3) at the gauges |
| `pluvial` | rain on the grid; rivers carry their starting flow | yes | rain frequency (NLDAS-2, GEV), 24-h nested storm |
| `combined` | rain on the grid plus the river inflow from outside the model | yes (its own run) | larger depth of the T-year fluvial and pluvial maps |

Nothing in the code is specific to one place: every step follows a rule that works from the public data of any US
area (see How the model is built), and every rule can be tuned in the settings file. The one choice made by hand is
`bankfull_region`. The methods were developed and calibrated on one case, Nashville in May 2010
(`examples/nashville_2010/`); the numbers for Nashville below come from it.

## Commands

`floodwright <stage> case.json`, in the activated `floodwright` environment. `--kind` (fluvial, pluvial, combined) and
`--return-period T` choose the scenario for `model`, `run` and `results`.

| Stage | What it does |
|---|---|
| `all` | everything the config's `plan` asks for, in order: `prepare`, `rain` (if a kind needs it), `frequency` (if there are return periods), model + run + results of the event of each kind, `design` for each return period, `maps`. Calibration is separate. Python: `Case(cfg).run_all()` |
| `gauges` | model grid; USGS gauges in the area; 15-minute and daily flows, levels, annual peaks; checks |
| `rasters` | DEM, land cover and rivers from Earth Engine onto the model grid; checks |
| `prepare` | both |
| `model` | LISFLOOD-FP input files from the prepared data; checks (about 25 s, no downloads) |
| `run` | runs LISFLOOD-FP on them. `--hours H` runs a short test into `model/test_<H>h/` and reports the speed; `--detach` starts the full run in the background; `--results` makes the results when the run ends |
| `calibrate` | one run per combination in `calibration` (channel depth factor x channel n) in `model/cal/`, sharing the model files. Without options it only writes them and `cal/run_all.cmd`; `--run` runs them here (`calibration_workers` at a time) and scores them; `--score` scores finished runs. Each run takes as long as a full run. `--kind combined` calibrates the rain infiltration instead |
| `frequency` | peak-flow frequency (log-Pearson III) at every gauge with annual peaks, and the regional relation for ungauged streams; `checks/frequency_report.txt`, `frequency.png`, `gauges/design_peaks.csv` (seconds) |
| `results` | checks a finished run against the gauges; flood map, figures, and the flood animation `model/results/flood_animation.gif` (about 2 minutes). `--results-dir NAME` reads another folder in `model/`; `--no-animation` skips it |
| `rain` | NLDAS-2 hourly rain over the active area from Earth Engine (1979 to now, about 8 minutes the first time), rain frequency and depth-duration table: `checks/rain_frequency_report.txt`, `rain_frequency.csv`, `rain_frequency.png` |
| `design` | a flood of any return period (`--return-period T`): `model`, `run` and `results` for each of `--kinds` (default `fluvial,pluvial`), then `maps` with the T-year combined map |
| `maps` | exports every finished scenario into `maps/` (see Maps) |
| `gui` | the Floodwright window (config optional) |

Add `--refresh` to download again; without it, files that already exist are reused (a re-run of
`rasters` then needs no Earth Engine at all and takes about 10 s).

**Logins.** USGS needs none. If the environment variable `API_USGS_PAT` holds a USGS API key, it is
used automatically (higher request limits; without one, USGS allows a limited number of requests per hour, which a large area or repeated downloads can use up: a free key is at https://api.waterdata.usgs.gov/signup/); do not write the key into code. Earth Engine uses the
login saved by `earthengine authenticate` (or the window's **Sign in with Google**) and the Cloud project in
`ee_project` (or the environment variable `EE_PROJECT`). When the login expires, renew it with
`earthengine authenticate --force`. Step 1 of the window explains the one-time registration, with links.

## Settings file

| Key | Meaning |
|---|---|
| `name` | case name |
| `study_area` | any vector file with the study outline (path relative to the config file) |
| `workdir` | where everything is written |
| `scenario` | `{"type": "event", "start": "...", "end": "..."}`; the model clock starts at `start` 00:00 UTC |
| `resolution_m` | model cell size, default 90 |
| `grid_buffer_m` | how far the grid and the active area extend beyond the outline, default 2000 |
| `gauge_search_buffer_m` | how far beyond the outline gauges are searched, default 10000 |
| `min_peak_years` | shortest annual-peak record worth downloading, default 10 |
| `reference_daily_dir` | optional folder of earlier `<site>_discharge.csv` files to compare with |
| `ee_project` | Earth Engine Cloud project |
| `dem_fine_m` | cell size the DEM is downloaded at, default 10 (`resolution_m` must be a multiple) |
| `landcover_year` | default: the event year (nearest available) |
| `river_min_area_km2` | smallest upstream area traced as a river channel, default 25 |
| `bankfull_region` | region of the bankfull width/depth curve (Bieger et al. 2015), default `USA`; the examples use `Interior Low Plateaus`. Not chosen automatically yet |
| `manning_n` | overrides of the Manning's n table, e.g. `{"24": 0.2}` |
| `reference_dem` | optional earlier DEM of the area to compare with (any grid) |
| `close_loops_km` | a river that leaves the active area and comes back within this distance is added to it, default 25 |
| `lisflood_exe` | path to `lisflood.exe`; default: the installed `lisflood_fp` package, else PATH |
| `channel_manning_n` | Manning's n of the river channels, default 0.035 |
| `wave_celerity_m_s` | flood-wave speed used to move gauge flows to where they enter the model, default 1.0 |
| `share_max_area_km2` | gauges draining up to this share their flow with the ungauged streams above them, default 2000 |
| `save_interval_h` | depth maps written every this many hours (the peak map is always written), default 12 |
| `start_water` | `normal`: rivers start at the depth of their starting flow (default); `dry`: empty |
| `fill_pits_deeper_m` | closed pits in the model DEM deeper than this (quarries) are raised to their spill level, default 30; `null` keeps them |
| `channel_depth_factor` | channel depth = this x the Bieger bankfull depth, default 1.0 (set from calibration) |
| `animation_interval_h` | depth snapshots for the animation every this many hours, default 3; `null`: no animation |
| `keep_animation_snapshots` | keep the extra ASCII snapshots after they are packed into `animation_frames.npz`, default `false` |
| `results_zoom_km` | side of the zoomed map in the results; default a third of the grid (at least 15 km), placed on the most flooded square |
| `design_max_scale` | design floods: a gauge record that would be scaled by more than this (or less than 1/this) is left out, because the shape event was no flood there, default 3 |
| `calibration` | the values tried by `calibrate`, default `{"channel_depth_factor": [1.0, 0.8, 0.6], "channel_manning_n": [0.035, 0.05], "infiltration_factor": [1.0, 0.5, 0.25, 0.1, 0.0]}`; keys left out keep their default |
| `calibration_workers` | calibration runs at the same time, default 1 (each then gets cores / workers threads) |
| `plan` | what `all` (and the window's Run step) makes: `{"kinds": [...], "return_periods": [...]}`, default `{"kinds": ["fluvial"], "return_periods": []}` |
| `area` | written by the window: the county (and watershed extension) the outline came from |
| `pluvial.storm_duration_h` | design rain: length of the nested storm, default 24 |
| `pluvial.recession_h` | design rain: hours simulated after the rain stops, default 24 |
| `pluvial.point_rainfall` | raise the 1/8-degree NLDAS cell values to point values (inverse TP-29 areal reduction), default `true` |
| `pluvial.first_year` | first year of the rain frequency analysis, default 1979 |
| `pluvial.infiltration_factor` | multiplies the soil infiltration rates, default 1.0 |
| `pluvial.drain_rate_mm_h` | storm drains: extra loss on the paved part of each cell, default 0 (no drainage; there is no US-wide drainage data) |
| `pluvial.free_edges` | rain runs: water can leave across the whole edge of the active area, default `true` |

## Data sources

| What | Source | How it is put on the grid |
|---|---|---|
| Gauges | USGS Water Data APIs through `dataretrieval` (1.5 or later; annual peaks from the Water Data peaks API since Dec 2026, the old peak-flow file service is being retired) | flows in m3/s, levels in m, UTC |
| DEM | `USGS/3DEP/10m_collection` (1/3 arc-second, NAVD88) | bilinear to 10 m in UTM, then the mean (and minimum) of each 9 x 9 block |
| Land cover | Annual NLCD land cover and impervious surface (`projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/...`), every year 1985-2025 | 30 m, majority class per cell; Manning's n = mean of the 30 m cells |
| Manning's n | HEC-RAS 2D User's Manual NLCD table, typical values (as in GRASS `r.manning`, `source=hecras`) | `grid/manning_table.csv` lists the values used |
| Rivers | `MERIT/Hydro/v1_0_1` (upstream area, flow direction) on its own 3 arc-second grid | traced to lines, then to a 4-connected chain of model cells |
| Channel size | Bieger et al. (2015) bankfull width and depth from upstream area | per river cell |
| Rain | `NASA/NLDAS/FORA0125_H002` (NLDAS-2 forcing, hourly `total_precipitation`, 1/8 degree, 1979 to now) | every NLDAS cell over the active area; the model gets their area-weighted mean |
| Soil | `OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02` (USDA texture class at 0, 10, 30 cm, 250 m) | nearest onto the model grid; saturated conductivity of Rawls et al. (1983) |

MERIT's own river width is not used: in this area it is missing for most streams, set to a
constant (11.2 m) along the Harpeth, or measures a lake a stream flows into. It is kept in
`rivers/river_cells.csv` (`merit_width_m`) for comparison.

## How the model is built (`model` stage)

**Solver.** LISFLOOD-FP subgrid-channel solver on the projected model grid. Every traced river cell
has a rectangular channel (Bieger bankfull width and depth; `SGCn` = `channel_manning_n`); the rest
of the cell is floodplain with the land-cover Manning's n. No rain falls on the grid: water enters
only through the inflow points.

**River bank and bed.** The bank level of a river cell (its DEM value in the model) is the lower
quartile of the cell-mean DEM over 13 cells along the river, kept within 1.5 bankfull depths of the
lowest 10 m DEM points nearby (their median over 13 cells, so quarries do not count). On wide rivers
(channel at least half a cell wide, or open water) the cell mean is mostly the water surface, so
the bank comes from the land beside the river instead: the low 10% of the land cells within 3 cells,
then the lower quartile over 13 cells along the river. The bank is then made never to rise downstream
over the network (except at the mouth of a much smaller tributary, which may stay lower than the river
it joins) and lightly smoothed. The bed is the bank minus the bankfull depth, never rising downstream.

**Inflow points.** They cover all the area that drains through the model's river exits:
- *entry*: a river crossing into the active area
- *head*: a stream reaching `river_min_area_km2` inside it
- *lateral*: the local area draining straight into a reach, in pieces of about `river_min_area_km2`

**Quarries.** Closed pits deeper than `fill_pits_deeper_m` are raised to the level where they would
spill. Nashville has 10, 38 to 107 m deep; left open, the one beside Mill Creek swallowed most of its
flood. Shallower hollows stay as they are (also any low ground behind a levee).

**Inflow series.** Each point's flow comes from the gauge records, on a 15-minute clock. Gaps in a
15-minute record are filled from the USGS daily means, keeping each day's mean (the checks warn if a
filled record's peak day or total differs from the USGS daily values).
- *scaled*: an entry with a gauge on the same river above it, of 0.5 to 2 times its area. Flow =
  gauge flow × area ratio.
- *balanced*: the first gauge downstream. Its flow, minus every other inflow above it (each moved by
  its travel time at `wave_celerity_m_s`), is shared among these points by area. Used for a large
  river entering with only a gauge below it (the Cumberland, balanced at Woodland St), and for the
  streams above any gauge draining up to `share_max_area_km2`. A share never drops below 20% of the
  area-scaled gauge flow.
- *regional*: everything else. Flow = the weighted flow per km² of the three gauges most alike in
  drainage area, distance and record quality, times the point's area.

**Outflows.** A free outflow (`FREE` with the local bank slope) at every river exit, plus the
floodplain cells on the active-area edge next to it. Elsewhere the edge of the active area is a wall.

**Start.** Each river starts at the normal depth of its starting flow, never above its bank. A reservoir
starts the same way, so it begins below its pool (Old Hickory Lake about 9 m below), because the model
has no dam to hold it.

**Outputs requested.**
- depth maps every `save_interval_h` and the peak depth
- water depth at every gauge in the active area (`.stage`; `stage_points.csv` gives the order, bed and
  datum)
- discharge across a 3 km section at every gauge with a flow record (`.gauge`; `sections.csv`)

**Two solver details found in the LISFLOOD-FP source.**
- On a projected grid, LISFLOOD-FP multiplies point inflows by the cell width: it reads them as m²/s,
  while on a lat/lon grid it reads m³/s. The `.bdy` file therefore holds m³/s divided by the cell
  width. `run --hours` checks that the solver's inflow matches the file.
- With a channel Manning's n *file* (`SGCmanningfile`), the friction between two channel cells is
  `g · 0.5 · n1 · n2`, which is an effective n of n/√2. That looks like a bug. The tool uses one
  `SGCn` value instead, which is applied as given. The 500 m Nashville model used a file, so its
  calibrated channel values include that factor.

## Results, animation and calibration

**`results`** reads a finished run: water balance and the solver's inflow against the `.bdy` file;
discharge at the gauge sections against the 15-minute and daily records and the USGS annual peak; water
level at the gauges against datum + stage and the annual peak level; flood extent (also on land only and
inside the outline); the long profile of the largest river. Times are shown in the gauges' local
standard time. The zoomed map is placed on the most flooded square automatically.

**Animation.** The model asks LISFLOOD-FP for depth snapshots every `animation_interval_h` (3 h: 129
frames for 16 days). `results` packs them into `model/results/animation_frames.npz` (compressed), removes
the extra ASCII snapshots (the `save_interval_h` maps stay), and draws `flood_animation.gif`: the flood
depth map, the water level along the largest river (with its highest level and the gauge peaks), and
the model's inflow and outflow with a moving time marker. It costs no extra solver time; drawing takes
about a minute. Any GIF viewer or browser plays it.

**`calibrate`** fits the two least known channel properties, globally: the channel depth (as a factor on
the Bieger bankfull depth, whose regional curves scatter widely) and the channel Manning's n. It runs
every combination in `calibration` and scores each run by the RMSE of its peak water level against the
USGS annual peak level, at the gauges on model rivers where the run's peak flow is within 15% of the
USGS peak (at the gauge or at a discharge section within 2 km). Gauges whose flow the model gets wrong
are left out, because their level error comes from the inflow, not the channel. The best pair goes into
the config (`channel_depth_factor`, `channel_manning_n`); then run `model`, `run` and `results` again.
`checks/calibration_report.txt` lists every run and the error at every gauge.

## Design floods (return periods)

`--return-period T` (on `model`, `run`, `results`) makes the T-year flood with the calibrated model, in
`model_T<T>/`, keeping the event in `scenario` as the source of the hydrograph shapes.

- **Peak flows at the gauges** (`frequency`): log-Pearson type III on each gauge's USGS annual peaks, in
  the manner of Bulletin 17B/17C. Peaks coded as dam failures are left out. A gauge whose recent peaks are
  coded as regulated is fitted on every year since regulation began, otherwise on its unregulated years.
  Grubbs-Beck low outliers are censored (conditional-probability adjustment). The station skew is weighted
  with a regional skew, the record-weighted mean skew of the long unregulated records in the area, by their
  mean square errors. A short record takes the fit of a gauge on the same river within 2 km with a much
  longer record. A gauge with too few peaks takes the regional relation log Q_T = a + b log A, fitted to the
  unregulated gauges with 20 years or more.
- **Hydrographs:** every gauge record of the event is scaled so that its peak equals the gauge's T-year
  peak. The inflow assignment then runs on these records exactly as for the event (balanced, scaled and
  regional points), so the inflows above each gauge add up to its T-year flood, with the event's timing.
  A record that would be scaled by more than `design_max_scale` is left out: the event was no flood there.
- **Assumption:** each gauge gets its own T-year flood at the same time. Where tributaries join a large
  river, the combined flow exceeds the large river's own T-year flood (above Woodland St about x1.5 before
  routing for the 100-year flood), so the main-stem map is on the high side. The real T-year floods of the
  tributaries and the main river do not coincide.
- `results` compares each gauge section's peak with its T-year flow, and each gauge's peak level with the
  event's. Its map, profile and animation are as for the event.

## Rain on the grid (pluvial and combined runs)

The same model (grid, channels, outflows) with rain falling on every cell (`rain.py`).

- **Rain.** NLDAS-2 hourly precipitation over the active area, downloaded once (1979 to the last full month)
  into `raw/nldas_precip_hourly.npz`. This LISFLOOD-FP build takes one rain series for the whole grid (rain
  maps that vary in space need its NetCDF build), so the model gets the area-weighted mean of the NLDAS cells.
- **Rain frequency** (`rain` stage; cached in `raw/rain_frequency.json`): for every NLDAS cell and every
  duration of 1-72 h, the annual maxima of the running sums; a GEV fitted by L-moments, its shape shared by
  all cells (regional L-skewness); clock-hour sums raised to true maxima (Weiss 1964, as in NOAA Atlas 14);
  cell means raised to point values by inverting the TP-29 areal reduction. The design depth is the
  weighted mean of the cells' T-year depths. Any return period works.
- **Design storm:** a nested storm of `storm_duration_h` hours in 1-hour blocks (alternating block): every
  duration inside it has its T-year depth, the largest hour in the middle. Because it nests every shorter
  duration, one 24-h storm covers the 1-, 3- and 6-hour storms too (and is on the safe side: real storms do
  not reach the T-year depth at every duration at once).
- **Losses:** a constant infiltration rate per cell (LISFLOOD-FP `infilfile`), taken away wherever water
  stands: the saturated conductivity of the least permeable texture class in the top 30 cm (Rawls et al.
  1983), times the unpaved fraction (NLCD impervious surface), times `infiltration_factor`; no loss on river
  and open-water cells. No initial loss: the soil is taken as wet. **No storm drainage** by default.
- **Pluvial runs** keep every river inflow at its starting flow (the event's first value), so the rivers
  sit at base flow and the rain makes the rest. A design storm runs `storm_duration_h + recession_h` hours.
- **Combined runs** (events): each inflow point keeps only the flow of its area outside the active area
  (`inflows.csv` column `outside_km2`; the outside area of every MERIT pixel is accumulated down the flow
  directions). Rain on the grid makes the rest, so no water is counted twice. For Nashville the rain covers
  3,618 km² and 66% of the river inflow volume stays (almost all of it the Cumberland and other entries).
- **Edges:** in rain runs every cell on the edge of the active area is a free outflow (local ground slope),
  so rain on the far side of a divide can leave instead of piling up against the edge.
- **T-year combined map** = at each cell the larger depth of the T-year fluvial and pluvial maps; its
  GeoTIFF has a second band saying which is deeper. It is not a joint T-year probability.
- **Solver fix.** LISFLOOD-FP 8.0's subgrid solver took the `infilfile` rate (m/s) as a depth per time step,
  so the loss depended on the time step. The build used here (`8.0.3.post3`) multiplies it by the time step
  (`lisflood2/sgm_fast.cpp`).
- **Routing.** With subgrid channels, LISFLOOD-FP loses about 9% of the rain on the grid (its own volume
  error; tested on Nashville: 8.8% of the rain in 12 hours of the 100-year storm, 0.0% without subgrid channels).
  Its `routing` scheme for thin flow on steep ground (water-surface slope above 0.1 moves at 0.1 m/s) cuts the
  loss to about 1%, so every rain run uses it. The cause inside the solver is not found yet.
- **Calibration** (`calibrate --kind combined --run`): one combined event run per factor in
  `calibration.infiltration_factor` (default 1, 0.5, 0.25, 0.1, 0), scored by the peak flow and daily-mean volume at the
  gauges that drain less than the active area (their water comes mostly from the rain on the grid);
  `checks/calibration_infiltration_report.txt`. Put the best factor in `pluvial.infiltration_factor`.

**Nashville results (23 Nov 2026).** Infiltration calibration: the best factor is 0 (no infiltration), on the
edge of the factors tried, and even then the rain-fed tributaries are low (median peak x0.78, volume x0.70;
Mill Creek and Whites Creek peaks within 10%, Harpeth below Franklin and Browns Creek x0.45). Infiltration is
not the main cause: one area-mean rain series (313 mm in 16 days) misses that the heaviest rain fell over these
tributaries, and hollows and the lakes (which start below their pool) hold water. So the factor stands in for
missing rain, and rain maps that vary in space (a NetCDF build of LISFLOOD-FP) are the next improvement.
The combined May 2010 run floods 649 km² deeper than 0.1 m (river-only 323 km²); the Cumberland at
Nashville is 2.1 m low (river-only -0.2 m), because rain-fed tributaries deliver less than the gauges did.
Rain-only design storms flood 547, 636, 674 and 760 km² (10-, 50-, 100-, 500-year; each run about 4 minutes);
the T-year combined maps 643-857 km², the rain deeper on about 60% of it. Water balance of the rain runs:
-0.6 to -0.7% with routing.

**NLDAS-2 against NOAA Atlas 14 (Nashville).** The 24-hour depths are the ones that matter most for a
24-h storm on a 90 m grid. Short bursts are low: the 100-year hour is 50 mm here against about 81 mm (3.2 in) in
Atlas 14. Hourly NLDAS-2 smooths convective peaks. Atlas 14 is not in Earth Engine; using it would mean a
download from NOAA's server.

## Maps

**`maps`** writes every finished scenario into `<workdir>/maps/` under one naming scheme
(`event_fluvial`, `event_pluvial`, `event_combined`, `T<T>_fluvial`, `T<T>_pluvial`, `T<T>_combined`):

| File | What |
|---|---|
| `<scenario>_depth_max.tif` | highest depth above the ground (above the bank on river cells), m, GeoTIFF in the model's UTM grid |
| `<scenario>_map.png` | static map: whole model and a zoom (the same square for every scenario) |
| `<scenario>_depth.nc` | NetCDF (CF-1.8) of the depth through time (int16 mm, compressed) and the highest depth; QGIS, ArcGIS, xarray and GDAL read it |
| `<scenario>_animation.gif` | the run's animation |
| `index.csv` | every scenario with its flooded area (all, land, inside the outline) and files |

A T-year combined scenario has no time series (it is the larger of two runs), so only the GeoTIFF and PNG.

## The window

`floodwright_gui.bat` (finds the `floodwright` environment itself) or `python -m floodwright gui [config]`; PySide6.
**New case** makes `<folder>/<name>/<name>.json` with everything of the case in that folder; **Open case** opens
any config. The steps on the left show ✓ done, ! needs a look, ✗ failed, ○ not done:

1. **Earth Engine**: the one-time registration in six steps with links, the Cloud project ID, **Sign in with
   Google** (Google's own page; nothing is stored by Floodwright) and **Test connection**.
2. **Study area**: a US county (Census TIGER 2026 from Earth Engine), optionally grown to the HUC-10 or HUC-12
   watersheds that overlap it by more than 5%, or an outline file; the cell size and margins; a preview of the
   grid with the cell count and the run time to expect.
3. **Scenario**: the historical event, the kinds of flooding, the return periods, the design storm.
4. **Data**: downloads and checks everything (`prepare`, `rain`, `frequency`); the result of every check
   report, its warnings, and buttons for the reports and figures.
5. **Model**: the model settings, each explained; less-used ones under More settings.
6. **Calibration**: the values to try and how long that takes; runs the river (and rain) calibration, shows the
   result and figure, and **Use the best values** writes them into the config.
7. **Run**: the planned scenarios with their state and run time; runs the ticked ones (build, run, results,
   design floods, maps) one after another.
8. **Maps**: the viewer: finished scenarios with flooded areas, highest depth or depth through time (slider,
   play), zoom, **Save** as GeoTIFF, ESRI ASCII, NetCDF, PNG, GIF or CSV.

Every setting is saved to the config as it is changed (values equal to the default are left out). Downloads
and runs are separate processes: the window stays usable, their output shows at the bottom with a progress
bar (the run's model time from its `.mass` file) and **Stop**. Run-time estimates scale the Nashville run
on a 16-core laptop (2.3 min for 3,740 km² at 90 m, 16 days) by area x (90/cell)³ x days. Screenshots of every
step: `docs/screenshots/` (made with `gui.main(config, screenshots="folder")`).

## Python

```python
from floodwright import Case
case = Case("examples/nashville_2010/nashville_2010.json")
case.run_all()                                    # everything in the config's plan (= floodwright all)
case.scenarios()                                  # table of finished scenarios
case.design(25)                                   # 25-year river and rain floods, maps included
depth, info = case.depth_max("T25_combined")      # numpy array (m) and the grid
t, frames = case.frames("event_combined")         # depth through time
case.save("T25_pluvial", "out/t25_rain.nc")       # .tif .asc .nc .png .gif .csv
```

## Known limits of the automatic model (Nashville shows all of them)

- **Calibration (Nashville 2010).** Six runs (channel depth x1.0/0.8/0.6, n 0.035/0.05); best depth x0.8,
  n 0.05: mean absolute peak-level error 1.18 m at the six calibration gauges (1.93 m before). Cumberland at
  Nashville -0.2 m (was -2.7 m), Mill Creek -0.1/+0.5 m, Harpeth below Franklin -0.7 m, Richland Creek
  -1.2 m. The Harpeth near Kingston Springs stays about 4.4 m low in every run (narrow valley at 90 m, or
  its estimated USGS peak), and the Harpeth at Bellevue, Whites and Browns Creeks are 1.4-2.8 m low
  because their inflow peaks are daily means. n 0.05 is on the edge of the grid tried. At low flow the
  calibrated channels run about 1.3 m above the gauges. Banks of wide rivers still come out in flat
  steps (never-rising rule).
- **Dams** (Old Hickory, J. Percy Priest) are open river: the model channel runs through them, gate
  operation is unknown, and the lake level is not held at its pool. A lake that starts below its pool
  fills during the run, and the flood map shows that filling as flooding (J. Percy Priest Lake). The
  checks list every dam found.
- **Pools held by a dam downstream of the model** (the Cumberland at Nashville, Cheatham pool) are not
  held either. At low flow the river runs several metres below the real pool. The flood crest
  depends on the channel depth, which the calibration will have to set (as in the 500 m model).
- **Ungauged streams** get the flow of other gauges. In May 2010 most small gauges lost their record at
  the crest, so their peaks are daily means and too low. Urban and rural creeks also differed a lot.
  The checks count the points concerned.
- **Channels side by side**: where two rivers' cells touch, the solver connects their channels.
- **Rain runs:** one rain series for the whole grid (no spatial pattern of the storm); no storm drains;
  constant infiltration without initial loss; at 90 m the map shows ponding in hollows, overland flow paths
  and small streams, not streets. The NLDAS-2 design rain is low for short bursts (see above). Hollows
  (sinkholes) fill and keep their water: the karst drains them in reality.

## What is written

```
<workdir>/domain/    outline.geojson, gauge_search_area.geojson, grid.json      model grid in UTM
<workdir>/gauges/    gauges.csv, timeseries/<site>_15min.csv and _daily.csv, peaks/<site>_peaks.csv, design_peaks.csv
<workdir>/raw/       dem_10m.tif, landcover_30m.tif, impervious_30m.tif, landcover_official_30m.tif,
                     merit_hydro.tif, sources.json (dataset ids, years, download dates),
                     nldas_precip_hourly.npz, rain_frequency.json, soil_texture_90m.tif
<workdir>/grid/      mask.tif + active_area.geojson (outline + buffer + river loops), dem.tif (mean),
                     dem_min.tif, landcover.tif, manning_n.tif, manning_table.csv, impervious_pct.tif,
                     water_frac.tif, river_upa_km2.tif, river_width_m.tif, river_depth_m.tif,
                     infiltration_mm_h.tif (rain runs)
<workdir>/model_T<T>/ the same for the T-year design flood; model_pluvial/, model_combined/, model_T<T>_pluvial/
                     for the rain runs (also <name>.rain, infiltration.asc, rain_hourly.csv)
<workdir>/maps/      the exported scenarios (see Maps)
<workdir>/rivers/    reaches.gpkg, river_cells.csv (ordered cells per reach), gauges_on_rivers.csv,
                     entries_exits.csv, loops_closed.csv
<workdir>/model/     <name>.par, dem.asc, width.asc, bed.asc, manning.asc, start.asc, <name>.bci, <name>.bdy,
                     <name>.stage, <name>.gauge, inflows.csv, outflows.csv, stage_points.csv, sections.csv,
                     gauge_records.csv, design_records.csv (design floods), model.json; results/ (full run; flood_animation.gif,
                     animation_frames.npz), test_<H>h/ (test runs), cal/<run>/ (calibration runs, run_all.cmd)
<workdir>/checks/    gauge_report.txt, gauge_checks.csv, gauge_overview.png,
                     raster_report.txt, raster_overview.png,
                     model_report.txt, model_overview.png, model_inflows.png,
                     results_report.txt, results_map.png, results_flows.png, results_levels.png,
                     results_profile.png, calibration_report.txt, calibration.png, calibration_best.json,
                     frequency_report.txt, frequency.png; design floods add _T<T> to the model and results files
```

All grid files share the grid in `grid.json`. Values are SI (m, m3/s, km2); elevations are NAVD88.

## Checks

Gauges: whether the 15-minute record covers the event and where its gaps are; daily means from the
15-minute record against USGS daily values; the 15-minute peak against the published annual peak;
gauge datum and drainage area; optional comparison with earlier downloads.

Rasters: missing DEM cells; DEM against MERIT Hydro elevation and the optional reference DEM, each
with a shift test for georeferencing; closed pits below the main river exit (quarries); gauge
low-flow water level (datum + stage) against the lowest 10 m DEM point near the gauge; Annual NLCD
against the official NLCD release; land-cover classes without a Manning's n; river cells joined
only at a corner; river cells at the valley bottom; open water under wide rivers; USGS drainage
area against MERIT upstream area at each gauge; drainage inside the active area (exits minus
entries) against its size; rivers entering without a gauge.

Model:
- **Grids and rivers:** missing values; bank and bed never rising downstream; bed below the bank;
  how far the bank departs from the cell-mean DEM; beds perched above the lowest DEM point; dams on
  the rivers; channel cells side by side.
- **Inflows:** inflow points covering the area that leaves through the exits; every inflow on a river
  cell with a valid series; how often a gauge balance needed its floor; ungauged streams fed from
  records with daily-mean peaks.
- **At each gauge:** everything the model receives above it (moved by the travel time) against its
  record, for volume, peak and timing.
- **Run settings:** starting water volume; time-step estimate.

Results: see Results, animation and calibration.

`scripts/mask_to_outline.py` turns a raster mask into an outline file.
