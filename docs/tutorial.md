# Floodwright tutorial

Floodwright makes flood maps for an area of the United States from public data. You give it an area (a
county or any outline), a historical flood event and the return periods you want; it downloads the
gauges, elevation, land cover, rivers and rain, builds a LISFLOOD-FP model, runs it, checks it against
the USGS gauges and writes depth maps (GeoTIFF, NetCDF, PNG, GIF).

Three kinds of flooding:

| Kind | Water in the model |
|---|---|
| `fluvial` | river flood: the USGS gauge flows enter the rivers |
| `pluvial` | rain on every cell (NLDAS-2), rivers at their starting flow |
| `combined` | rain plus the river inflow from outside the area (event); for a T-year flood, the larger depth of the T-year river and rain maps |

There are three ways to use it, all on the same settings file:

- **one command**: `floodwright all case.json` runs a whole case, like `lisflood case.par` runs a LISFLOOD-FP model;
- **stage by stage** from the command line, or the same steps from **Python**;
- **the Floodwright window**, which takes a new area through every step with the settings explained.

This tutorial covers installing, a 5-minute test case, the settings file, and each way of running.
Every setting, data source, method and check is in the [reference](reference.md).

---

## 1. What you need

| | |
|---|---|
| Operating system | Windows 10 or 11, 64-bit. The LISFLOOD-FP solver ships as a Windows build. The Python part runs anywhere; on Linux or macOS you would build LISFLOOD-FP yourself and set `lisflood_exe` (not tested). |
| Processor | Any 64-bit CPU; the solver uses all cores (OpenMP). Measured: the 16-day Nashville river flood (3,740 km², 90 m) takes 2.3 min on a 16-core Ryzen 9 laptop and 18 min on a 4-core desktop. No GPU is needed. |
| Memory | 16 GB is comfortable for a county at 90 m. |
| Disk | About 0.3 GB for a county-size river case; up to about 5 GB for a large case with rain, calibration and several return periods. Plus 2.5 GB for the Python environment. |
| Internet | Needed for every download (USGS, Google Earth Engine). Runs themselves work offline. |
| Accounts | A **Google Earth Engine** project (free for research, teaching and non-profit use; see 2.4). USGS needs no account (an optional free API key raises its request limit). |

Software installed in the steps below: Miniforge or Anaconda (Python 3.11 and the geospatial libraries),
LISFLOOD-FP 8.0.3 (a patched Windows build, on the Releases page), and Floodwright itself.

## 2. Install

Download Floodwright: on its [GitHub page](https://github.com/Yingqiang97VD/floodwright), **Code > Download ZIP**,
and unpack it (or `git clone https://github.com/Yingqiang97VD/floodwright`). A folder that is not synced by
OneDrive or Dropbox is best. Run the commands below in the **Miniforge Prompt** or **Anaconda Prompt** (Start
menu), from that folder (`cd path\to\floodwright`).

### 2.1 Conda

If you have neither, install **Miniforge** from <https://conda-forge.org/download/> (Anaconda or
Miniconda work the same way).

### 2.2 The Python environment

One environment, `floodwright`, with every dependency from conda-forge (about 2.5 GB, 5-15 minutes):

```bat
conda env create -f environment.yml
```

What each package is for:

| Package | Used for |
|---|---|
| `gdal`, `rasterio`, `pyproj`, `shapely`, `geopandas` | grids, projections, outlines, GeoTIFF |
| `numpy`, `pandas`, `scipy` | arrays, tables, statistics (flood frequency) |
| `netcdf4`, `xarray` | NetCDF output (depth through time) |
| `matplotlib`, `pillow` | check figures, maps, animations |
| `earthengine-api` | DEM, land cover, rivers, rain, soil, county outlines |
| `dataretrieval` (1.5 or later) | USGS Water Data: gauges, flows, levels, annual peaks |
| `pyside6` | the Floodwright window (optional for command-line use) |

### 2.3 LISFLOOD-FP and Floodwright

```bat
conda activate floodwright
```

```bat
pip install https://github.com/Yingqiang97VD/floodwright/releases/download/v1.0.1/lisflood_fp-8.0.3.post3-py3-none-win_amd64.whl
```

```bat
pip install -e .
```

The first installs a modified LISFLOOD-FP 8.0 with two fixes Floodwright needs (a crash with several
inflow series, and rain infiltration that depended on the time step). It is under the GNU GPL v3; its source
code and the list of changes are on the [Releases page](https://github.com/Yingqiang97VD/floodwright/releases).
LISFLOOD-FP 8.3 still has the infiltration problem, so do not swap it in for rain runs. Floodwright
finds this solver by itself; `lisflood_exe` in a settings file is only needed for another build.

The second installs Floodwright from this folder, with the commands `floodwright` and `floodwright-gui`. To update
later, download the new version over this folder (or `git pull`); nothing needs installing again unless the
changelog says so.

Check:

```bat
floodwright --help
```

```bat
python -c "import lisflood_fp; print(lisflood_fp.__version__, lisflood_fp.exe_path())"
```

### 2.4 Google Earth Engine (once per user)

1. Use a Google account (a university account works). Check that the use is non-commercial:
   <https://earthengine.google.com/noncommercial/>.
2. Create a Google Cloud project, or use one you have: <https://console.cloud.google.com/projectcreate>.
   Note its **project ID** (lower-case, like `my-project-123456`), not its display name.
3. Register the project for Earth Engine, non-commercial:
   <https://console.cloud.google.com/earth-engine/configuration>. No billing is needed.
4. Turn on the Earth Engine API for it:
   <https://console.cloud.google.com/apis/library/earthengine.googleapis.com>.
5. Sign in on this computer (a browser page opens; the login is saved in
   `%USERPROFILE%\.config\earthengine\credentials`, not in Floodwright):

   ```bat
   earthengine authenticate
   ```

   Or use **Sign in with Google** in step 1 of the Floodwright window.
6. Tell Floodwright the project: `"ee_project": "my-project-123456"` in the settings file, or for every case:

   ```bat
   setx EE_PROJECT my-project-123456
   ```

   (`setx` applies to prompts opened afterwards.)

Test it:

```bat
python -c "from floodwright import earthengine as e; print(e.test('my-project-123456'))"
```

### 2.5 USGS API key (optional)

Without a key, USGS Water Data allows a limited number of requests per hour. A large area, or
downloading the same area several times, can reach it; Floodwright then stops with a message saying so,
and running again an hour later continues (files already downloaded are kept). A free key from
<https://api.waterdata.usgs.gov/signup/> raises the limit:

```bat
setx API_USGS_PAT your-key
```

## 3. Test case: Davidson County, Tennessee, May 2010

`examples/davidson_2010/` holds a small complete case: the outline of Davidson County
(Nashville) and a settings file for the flood of 1-3 May 2010, the river event plus the 100-year river
flood.

```bat
cd examples\davidson_2010
```

```bat
set EE_PROJECT=my-project-123456
```

```bat
floodwright all davidson_2010.json
```

(`set` is for the Anaconda/Miniforge Prompt; in PowerShell use `$env:EE_PROJECT = "my-project-123456"`.)

What happens, and how long it took on the 16-core test laptop (December 2026):

| Step | Time |
|---|---|
| model grid: 585 x 585 cells of 90 m (1,359 km² county, 1,772 km² active area) | |
| USGS: 75 gauges in the search area, 15-minute and daily flows, 41 annual-peak records | 1 min for all the data |
| Earth Engine: 3DEP 10 m DEM, Annual NLCD 2010, MERIT Hydro rivers | |
| flood frequency (log-Pearson III) at 40 gauges | |
| event: model, 16-day LISFLOOD-FP run (1.1 min), results and animation | 2 min |
| 100-year flood: model, run, results and animation | 2 min |
| maps | seconds |
| **total** | **5.2 min**, 0.5 GB in `output\` |

On a 4-core computer expect the runs to take about 8 times longer.

Results in `output\`:

- `output\maps\event_fluvial_map.png`, `T100_fluvial_map.png`: the maps; `..._depth_max.tif`: highest
  depth (GeoTIFF, open in QGIS or ArcGIS); `..._depth.nc`: depth through time; `..._animation.gif`.
- `output\maps\index.csv`: every scenario with its flooded area.
- `output\checks\*_report.txt`: the checks of each step (every report ends with a line
  `Result: X FAIL, Y WARN, Z INFO`), and figures.
- `output\log.txt`: everything printed.

Expected numbers (they change a little as USGS and Earth Engine update their data):

| | |
|---|---|
| gauge check | 0 FAIL, 15 WARN (gaps and missed crests in the 15-minute records) |
| raster check | 0 FAIL, 0 WARN |
| model checks | 0 FAIL |
| event, area deeper than 0.1 m | 154 km² (120 km² inside the county), deepest 9.8 m |
| event, peak water level against the USGS gauges | mean error 1.4 m at 9 gauges (default channels, not calibrated) |
| 100-year flood, area deeper than 0.1 m | 159 km² (125 km² inside the county) |

The May 2010 flood was larger than the 100-year flood on many streams here, so the two maps are close.

To look at the results in the window: `floodwright gui davidson_2010.json`, step 8 **Maps**.

To add rain: put `"plan": {"kinds": ["fluvial", "pluvial", "combined"], "return_periods": [100]}` in the
settings file and run `floodwright all davidson_2010.json` again. The NLDAS-2 rain record (1979 to now) takes
about 8 minutes to download the first time.

## 4. The settings file

A case is one JSON file. Paths in it are relative to the file. Only four keys are required; everything
else has a default.

```json
{
  "name": "davidson_2010",
  "study_area": "davidson_county.geojson",
  "workdir": "output",
  "scenario": {"type": "event", "start": "2010-04-25", "end": "2010-05-11"},

  "ee_project": null,
  "resolution_m": 90,
  "bankfull_region": "Interior Low Plateaus",
  "plan": {"kinds": ["fluvial"], "return_periods": [100]}
}
```

| Key | Meaning |
|---|---|
| `name` | case name, used in file names (letters, digits, `_`) |
| `study_area` | the outline: any vector file (GeoJSON, shapefile, GeoPackage, KML), any projection |
| `workdir` | where everything is written |
| `scenario` | the historical flood: first and last day. Choose a flood with gauge records, from a few days before the rain to a few days after the peak. Design floods borrow its flood-wave shapes |
| `ee_project` | Earth Engine Cloud project ID (or the `EE_PROJECT` environment variable) |
| `resolution_m` | model cell size in m, a multiple of 10. Halving it makes a run about 8 times longer |
| `bankfull_region` | region of the Bieger et al. (2015) river-size curves: `USA` (default) or a physiographic region such as `Interior Low Plateaus`, `Coastal Plain`, `Piedmont` (the list is in `floodwright/params.py`) |
| `plan` | what `floodwright all` makes: `kinds` (any of `fluvial`, `pluvial`, `combined`) and `return_periods` (years) |
| `channel_manning_n`, `channel_depth_factor` | river channel roughness and depth; set them from the calibration (section 6) |
| `pluvial.infiltration_factor` | rain losses; set it from the rain calibration |

All other settings (about 30: margins, data years, model output, design storm, calibration values) are
in the reference's [settings table](reference.md#settings-file), and in the window with an explanation each.

**Getting an outline.** Any GIS outline works. For a county, the window's step 2 downloads it (Census
TIGER, optionally grown to the HUC-10 or HUC-12 watersheds around it so rivers are not cut at the
county line) and writes `study_area.geojson`.

## 5. Running a case

### 5.1 One command

```bat
floodwright all case.json
```

Runs everything the `plan` asks for, in order: data (gauges, rasters; rain if a kind needs it; flood
frequency if there are return periods), the event for each kind (model, run, results), a T-year flood
for each return period, then the maps. Add `--refresh` to download again, `--no-animation` to skip the
animations. Calibration is not part of it (section 6).

Files already downloaded are reused, so running again after a change of a model setting only rebuilds
and reruns the models.

### 5.2 Stage by stage

```bat
floodwright prepare case.json
```

| Command | What it does |
|---|---|
| `floodwright prepare case.json` | model grid, USGS gauges, DEM, land cover, rivers; checks (`gauges` and `rasters` do half each) |
| `floodwright rain case.json` | NLDAS-2 hourly rain, rain frequency (needed for `pluvial`, `combined`) |
| `floodwright frequency case.json` | flood frequency at the gauges (needed for river design floods) |
| `floodwright model case.json [--kind K] [--return-period T]` | LISFLOOD-FP input files of one scenario; checks |
| `floodwright run case.json [--kind K] [--return-period T] --results` | runs LISFLOOD-FP, then results. `--hours 6`: a 6-hour test run; `--detach`: runs in the background |
| `floodwright results case.json [--kind K]` | checks a finished run against the gauges; maps, figures, animation |
| `floodwright design case.json --return-period 100 [--kinds fluvial,pluvial]` | a T-year flood: model, run, results and maps of each kind, and the combined map |
| `floodwright calibrate case.json --run` | river calibration (section 6) |
| `floodwright maps case.json` | exports every finished scenario to `maps/` |
| `floodwright gui [case.json]` | the window |

`python -m floodwright ...` does the same as `floodwright ...`. Without activating the environment:
`conda run -n floodwright floodwright all case.json`.

A typical sequence for the river event:

```bat
floodwright prepare case.json
```

```bat
floodwright model case.json
```

```bat
floodwright run case.json --results
```

```bat
floodwright maps case.json
```

### 5.3 From Python

```python
from floodwright import Case

case = Case("examples/davidson_2010/davidson_2010.json")
case.run_all()                                   # = floodwright all

# or step by step
case.prepare()
case.frequency()
case.build(kind="fluvial")                       # returns the number of FAIL checks
case.run(kind="fluvial")                         # runs LISFLOOD-FP, then the results
case.design(25, kinds=("fluvial",))              # a 25-year river flood
case.export()                                    # maps/

# results
case.scenarios()                                 # table: event_fluvial, T25_fluvial, ... with flooded areas
depth, info = case.depth_max("event_fluvial")    # numpy array (m) and the grid (info["grid"])
t, frames = case.frames("event_fluvial")         # depth through time
case.save("T25_fluvial", "out/t25.tif")          # .tif .asc .nc .png .gif .csv
```

Run it in the `floodwright` environment (for example `conda activate floodwright`, then `python`).

### 5.4 The window

```bat
floodwright gui
```

or double-click `floodwright_gui.bat` (it finds the `floodwright` environment by itself).
**New case** makes a case folder; the steps on the left are Earth Engine, Study area, Scenario, Data,
Model, Calibration, Run and Maps. Every setting has its explanation below it and is saved to the
settings file as you change it, so a case made in the window runs with `floodwright all` too, and the
other way round. Screenshots of every step are in [screenshots/](screenshots/).

## 6. Calibration (optional, recommended)

The river channels' depth and roughness are not known from public data. The calibration runs the
event once per combination of values and compares the highest water levels with the USGS peak levels:

```bat
floodwright calibrate case.json --run
```

It tries `calibration.channel_depth_factor` x `calibration.channel_manning_n` (default 3 x 2 = 6 runs;
set `calibration_workers` to run several at once on a many-core computer). The result is in
`checks\calibration_report.txt`, `calibration.png` and `calibration_best.json`; put the best values
into the settings file as `channel_depth_factor` and `channel_manning_n` (the window has a button for
it), then run the scenarios again.

For rain runs, the infiltration factor is calibrated on the combined event:

```bat
floodwright model case.json --kind combined
```

```bat
floodwright calibrate case.json --kind combined --run
```

and the best value goes into `pluvial.infiltration_factor`.

Nashville 2010: the river calibration lowered the mean peak-level error from 1.93 m to 1.18 m.

## 7. The full Nashville case

`examples/nashville_2010/nashville_2010.json` is the case Floodwright was developed on: the Cumberland River
basin around Nashville (3,051 km² outline) with its calibrated channels, and river, rain and combined floods for
the event and the 10-, 50-, 100- and 500-year return periods. `floodwright all` makes all 15 maps from 11 runs; on
the 16-core laptop a river run takes about 2 minutes. Expect up to about 5 GB.

## 8. Troubleshooting

| Message | What to do |
|---|---|
| `Not signed in on this computer yet` / `Earth Engine needs a Cloud project` | section 2.4 |
| `... has not been registered for Earth Engine` / `Earth Engine API has not been used in project` | steps 3 and 4 of section 2.4 |
| `USGS limits the number of requests per hour ...` | wait an hour and run again, or set a USGS key (2.5) |
| `lisflood.exe not found` | install the LISFLOOD-FP package (2.3) in the same environment |
| `Cannot find ... (GDAL_DATA is not defined)`, PROJ errors | run inside the activated environment (`conda activate floodwright`) or with `conda run -n floodwright ...` |
| A stage ends with `FAIL` in its report | read the report in `checks\`: each FAIL line says what is wrong and where |
| Files in a OneDrive folder fail to open | set the project folder to "Always keep on this device" |

## 9. What the maps can and cannot show

Read the [known limits](reference.md#known-limits-of-the-automatic-model-nashville-shows-all-of-them) before using a map. In short: dams are modelled as open river (no
gate operation, lake levels not held); ungauged streams borrow the flow of other gauges; rain runs use
one rain series for the whole grid and no storm drains; at 90 m the maps show rivers, floodplains and
overland flow paths, not streets. Each check report lists where these matter for the case.
