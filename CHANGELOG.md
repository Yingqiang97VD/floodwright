# Changelog

## 1.0.1 (2026-12-24)

First version archived on Zenodo, with a DOI. The code and the solver package are the same as in 1.0.0.

## 1.0.0 (2026-12-24)

First version.

- River (fluvial), rain (pluvial) and combined flood maps for a US area, for a historical event and any return period
- `floodwright all case.json`: a whole case from its settings file with one command; every step also on its own
- The same steps from Python (`floodwright.Case`) and in a guided window
- Downloads: USGS gauges, 3DEP elevation, Annual NLCD land cover, MERIT Hydro rivers, NLDAS-2 rain
- Flood frequency (log-Pearson III) and rain frequency (GEV), channel and infiltration calibration
- Checks of every step against the USGS records
- Solver: a modified LISFLOOD-FP 8.0 for Windows (`lisflood_fp` 8.0.3.post3), with its source, on the Releases page
- Examples: Davidson County and Nashville, Tennessee, May 2010
