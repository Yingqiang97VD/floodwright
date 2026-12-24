# Floodwright

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616307.svg)](https://doi.org/10.5281/zenodo.25616307)

**Flood maps from public data, powered by LISFLOOD-FP.**

Give Floodwright an area of the United States, a past flood and the return periods you want. It downloads the river
gauges, elevation, land cover, rivers and rain, builds a [LISFLOOD-FP](https://www.seamlesswave.com/LISFLOOD8.0)
model, runs it, checks it against the USGS gauges and writes flood depth maps.

![100-year river flood, Davidson County, Tennessee](docs/images/davidson_T100_map.png)

*100-year river flood in Davidson County (Nashville), Tennessee, from the example below.*

- **River, rain or both**: `fluvial`, `pluvial` and `combined` floods, for a past event or any return period
- **One settings file**: run it with one command, step by step, from Python, or in a guided window
- **Public data only**: USGS, 3DEP, NLCD, MERIT Hydro and NLDAS-2, downloaded for you
- **Maps you can use**: GeoTIFF, NetCDF, PNG and GIF, with a report of checks for every step

## Install

You need Windows 10 or 11 (64-bit), [Miniforge](https://conda-forge.org/download/) or Anaconda, and a free
[Google Earth Engine](https://earthengine.google.com/noncommercial/) project. No GPU is needed.

[Download this repository](https://github.com/Yingqiang97VD/floodwright/archive/refs/heads/main.zip), unpack it, and in
the Miniforge (or Anaconda) Prompt, from its folder:

```
conda env create -f environment.yml
conda activate floodwright
pip install https://github.com/Yingqiang97VD/floodwright/releases/download/v1.0.1/lisflood_fp-8.0.3.post3-py3-none-win_amd64.whl
pip install -e .
earthengine authenticate
```

## Quick start

The example is the May 2010 flood in Davidson County, plus the 100-year flood. It takes about 5 minutes on a 16-core
laptop:

```
set EE_PROJECT=your-earth-engine-project-id
floodwright all examples/davidson_2010/davidson_2010.json
```

The maps are in `examples/davidson_2010/output/maps/`. The settings file is short:

```json
{
  "name": "davidson_2010",
  "study_area": "davidson_county.geojson",
  "workdir": "output",
  "scenario": {"type": "event", "start": "2010-04-25", "end": "2010-05-11"},
  "bankfull_region": "Interior Low Plateaus",
  "plan": {"kinds": ["fluvial"], "return_periods": [100]}
}
```

The same from Python:

```python
from floodwright import Case

case = Case("examples/davidson_2010/davidson_2010.json")
case.run_all()
depth, info = case.depth_max("T100_fluvial")   # numpy array (m) and its grid
```

Or in the window, which also finds the outline of any US county for you: double-click `floodwright_gui.bat`, or
`floodwright gui`.

![The Floodwright window](docs/screenshots/step8_maps.png)

## Documentation

- [Tutorial](docs/tutorial.md): installing, Earth Engine, the example, the settings file, calibration, troubleshooting
- [Reference](docs/reference.md): every command, setting, data source, method and check
- [Changelog](CHANGELOG.md)

## Before you use a map

Floodwright is a research tool. Its maps are not official flood maps, and they are not for insurance, design or
emergency decisions. Dams are modelled as open river, ungauged streams borrow the flow of other gauges, and rain runs
have no storm drains. See the
[known limits](docs/reference.md#known-limits-of-the-automatic-model-nashville-shows-all-of-them).

## Citation

Please cite Floodwright together with LISFLOOD-FP:

- Xu, Y., and Baroud, H. (2026). Floodwright: flood maps from public data, powered by LISFLOOD-FP. *Zenodo*.
  https://doi.org/10.5281/zenodo.25616307
- Shaw, J., Kesserwani, G., Neal, J., Bates, P., and Sharifian, M. K. (2021). LISFLOOD-FP 8.0: the new discontinuous
  Galerkin shallow-water solver for multi-core CPUs and GPUs. *Geoscientific Model Development*, 14, 3577-3602.
  https://doi.org/10.5194/gmd-14-3577-2021
- Neal, J., Schumann, G., and Bates, P. (2012). A subgrid channel model for simulating river hydraulics and floodplain
  inundation over large and data sparse areas. *Water Resources Research*, 48, W11506.
  https://doi.org/10.1029/2012WR012514
- Bates, P. D., Horritt, M. S., and Fewtrell, T. J. (2010). A simple inertial formulation of the shallow water equations
  for efficient two-dimensional flood inundation modelling. *Journal of Hydrology*, 387, 33-45.
  https://doi.org/10.1016/j.jhydrol.2010.03.027

The Floodwright DOI above always leads to the newest version. For a study, also give the version you used, or cite that
version's own DOI from the Zenodo page (version 1.0.1: https://doi.org/10.5281/zenodo.25616308).

Please also credit the [data sources](docs/reference.md#data-sources) your maps use.

## Authors

[Yingqiang Xu](https://orcid.org/0000-0001-9331-0670) and [Hiba Baroud](https://orcid.org/0000-0003-3641-6449),
Vanderbilt University.

## Licence

Floodwright's own code is under the [MIT licence](LICENSE).

LISFLOOD-FP is separate software by its own developers; Floodwright runs it as a separate program. The solver package on
the [Releases page](https://github.com/Yingqiang97VD/floodwright/releases) is a **modified** LISFLOOD-FP 8.0 (two bug
fixes, no GPU solvers) under the GNU GPL v3, with its complete source code and a list of the changes beside it. It is not
an official release: the original is at https://doi.org/10.5281/zenodo.4073011. Floodwright is not affiliated with or
endorsed by the LISFLOOD-FP developers.

Downloaded data keep the terms of their providers (MERIT Hydro: CC BY-NC 4.0 or ODbL 1.0).
