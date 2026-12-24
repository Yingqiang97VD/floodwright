"""Command line:  python -m floodwright <stage> <config.json> [--refresh] [--hours H] [--detach]

Stages
  all      everything the config's "plan" asks for, in order: data, the event of each kind, a T-year flood for each
           return period, maps (like one LISFLOOD-FP run of a .par file; calibration is separate)
  gauges   study outline -> model grid; find USGS gauges; download flows, levels, annual peaks; check them
  rasters  DEM (3DEP), land cover (NLCD) and rivers (MERIT Hydro) from Earth Engine onto the model grid; check them
  prepare  both of the above
  model    LISFLOOD-FP input files from the prepared data (inflows, channels, outflows, outputs); check them
  run      run LISFLOOD-FP on the model files (--hours H: a short test of H simulated hours;
           --detach: start the full run in the background and return; --results: make the results afterwards)
  frequency  peak-flow frequency (log-Pearson III) at every gauge with annual peaks; regional relation
  results  check a finished run against the gauges; flood map, figures and the flood animation
           (--results-dir NAME: another results folder in model/; --no-animation)
  calibrate  write one run per channel depth factor x channel n in `calibration` (model/cal/);
           --run: run them here, one after another; --score: score finished runs against the gauge peak levels.
           With --kind combined: one run per infiltration factor (calibration.infiltration_factor) of the built
           combined model (model_combined/cal_inf/), scored on the flows of the gauges fed mostly by rain
  rain     NLDAS-2 hourly rain over the active area (Earth Engine), rain frequency (GEV) and depth-duration table
  maps     export every finished scenario as maps/: <scenario>_<kind>_depth_max.tif (GeoTIFF), _map.png,
           _depth.nc (NetCDF, depth through time) and _animation.gif; T-year combined = larger of fluvial and pluvial
  design   a flood of any return period (--return-period T): model, run, results and maps for each of --kinds
           (default fluvial,pluvial), then the T-year combined map
  gui      open the floodwright window: Earth Engine sign-in, study area (a US county or a file), scenario, data,
           model settings, calibration, runs and maps, step by step

Kinds (model, run, results; --kind): fluvial (river inflows, the default), pluvial (rain on the grid, rivers at
their starting flow) and combined (rain plus the river inflows from outside the active area; events only)
"""
import argparse
import datetime as dt

from . import config, domain


def main():
    ap = argparse.ArgumentParser(prog="floodwright", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["all", "gauges", "rasters", "prepare", "model", "run", "results", "calibrate", "frequency",
                                      "rain", "maps", "design", "gui"])
    ap.add_argument("config", nargs="?", help="case configuration (JSON); optional for gui")
    ap.add_argument("--kinds", default="fluvial,pluvial", help="design: kinds to run, comma-separated")
    ap.add_argument("--refresh", action="store_true", help="download again even if files exist")
    ap.add_argument("--hours", type=float, help="run: simulate only this many hours (test)")
    ap.add_argument("--detach", action="store_true", help="run: start in the background and return")
    ap.add_argument("--results", action="store_true", help="run: make the results (and animation) when the run ends")
    ap.add_argument("--results-dir", default="results", help="results: folder in model/ to read")
    ap.add_argument("--no-animation", action="store_true", help="results: skip the animation")
    ap.add_argument("--run", action="store_true", help="calibrate: run the calibration runs here, one after another")
    ap.add_argument("--score", action="store_true", help="calibrate: only score finished calibration runs")
    ap.add_argument("--return-period", type=float, help="model/run/results: a design flood of this many years "
                    "(the event in the config gives the hydrograph shapes); its model goes to model_T<years>/")
    ap.add_argument("--kind", default="fluvial", choices=list(config.KINDS), help="model/run/results: kind of flooding")
    a = ap.parse_args()
    if a.stage == "gui":
        from . import gui
        raise SystemExit(gui.main(a.config))
    if not a.config:
        ap.error(f"{a.stage} needs a case configuration (JSON)")
    if a.stage == "all":
        from .api import Case
        try:
            made = Case(a.config).run_all(refresh=a.refresh, animation=not a.no_animation)
        except RuntimeError as e:
            raise SystemExit(f"floodwright all: stopped: {e}")
        print("all: made " + ", ".join(made), flush=True)
        raise SystemExit(0)
    if a.stage == "design":
        from .api import Case
        if not a.return_period:
            raise SystemExit("design needs --return-period T")
        made = Case(a.config).design(a.return_period, kinds=tuple(k.strip() for k in a.kinds.split(",") if k.strip()),
                                     animation=not a.no_animation)
        print("design: made " + ", ".join(made), flush=True)
        raise SystemExit(0)
    cfg = config.load(a.config, return_period=a.return_period, kind=a.kind)
    logfile = cfg["workdir"] / "log.txt"

    def log(msg):
        print(msg, flush=True)
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"--- {dt.datetime.now():%Y-%m-%d %H:%M} floodwright {a.stage} {cfg['name']}")
    if a.stage == "run":
        from . import solver
        r = solver.run(cfg, log, hours=a.hours, detach=a.detach)
        if a.results and r.get("ok") and not a.hours and not a.detach:
            from . import results
            results.run(cfg, log)
        raise SystemExit(0 if r.get("ok", True) else 1)
    if a.stage == "frequency":
        from . import frequency
        frequency.run(cfg, log)
        raise SystemExit(0)
    if a.stage == "results":
        from . import results
        results.run(cfg, log, res_name=a.results_dir, animation=not a.no_animation)
        raise SystemExit(0)
    if a.stage == "calibrate" and cfg["kind"] == "combined":     # infiltration factor, on the built combined model
        from . import calibrate
        if not a.score:
            calibrate.prepare_infiltration(cfg, log)
            if a.run:
                calibrate.run_infiltration(cfg, log)
        if a.score or a.run:
            calibrate.score_infiltration(cfg, log)
        raise SystemExit(0)
    if a.stage == "calibrate" and a.score:
        from . import calibrate
        calibrate.score(cfg, log)
        raise SystemExit(0)
    if a.stage == "maps":
        from . import maps
        maps.run(cfg, log)
        raise SystemExit(0)
    dom = domain.build(cfg, log)
    if a.stage == "rain":
        from . import rain
        rain.report(cfg, dom, log, refresh=a.refresh)
        raise SystemExit(0)
    fails = 0
    if a.stage in ("gauges", "prepare"):
        from . import gauge_checks, usgs
        g = usgs.run(cfg, dom, log, refresh=a.refresh)
        fails += gauge_checks.run(cfg, dom, g, log)["FAIL"]
    if a.stage in ("rasters", "prepare"):
        from . import raster_checks, rasters
        out = rasters.run(cfg, dom, log, refresh=a.refresh)
        fails += raster_checks.run(cfg, dom, out, log)["FAIL"]
    if a.stage == "model":
        from . import inflows, lisflood, model_checks, rasters
        if not (cfg["workdir"] / "gauges" / "gauges.csv").exists():
            raise SystemExit("run the gauges stage (or prepare) first")
        out = rasters.run(cfg, dom, log, refresh=False)
        F = inflows.run(cfg, dom, out, log)
        B = lisflood.build(cfg, dom, out, F, log)
        fails += model_checks.run(cfg, dom, out, F, B, log)["FAIL"]
    if a.stage == "calibrate":
        from . import calibrate, inflows, lisflood, rasters
        out = rasters.run(cfg, dom, log, refresh=False)
        F = inflows.run(cfg, dom, out, log)
        B = lisflood.build(cfg, dom, out, F, log)
        calibrate.prepare(cfg, B, log)
        if a.run:
            calibrate.run_all(cfg, log)
            calibrate.score(cfg, log)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
