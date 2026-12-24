"""Python interface to floodwright: the same steps as the command line, as functions.

    from floodwright import Case
    case = Case("examples/davidson_2010/davidson_2010.json")
    case.scenarios()                       # finished runs: event_fluvial, T100_pluvial, ...
    case.design(25)                        # 25-year river flood and 25-year rain: model, run, results, maps
    fd, info = case.depth_max("T25_combined")
    case.save("T25_combined", "out/t25.tif")          # format from the extension: .tif .asc .nc .png .gif .csv

Every step writes into the case's workdir exactly as the command line does, and logs to <workdir>/log.txt.
"""
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SAVE_FORMATS = {".tif": "GeoTIFF of the highest depth", ".asc": "ESRI ASCII grid of the highest depth",
                ".nc": "NetCDF of the depth through time (and the highest depth)", ".png": "map figure",
                ".gif": "animation", ".csv": "summary of the scenario"}


def _parse(scenario):
    """'T100_pluvial' -> (100.0, 'pluvial'); 'event_combined' -> (None, 'combined')."""
    head, kind = scenario.rsplit("_", 1)
    if kind not in config.KINDS:
        raise ValueError(f"unknown scenario {scenario!r}: names look like event_fluvial or T100_pluvial")
    return (None if head == "event" else float(head[1:])), kind


class Case:
    def __init__(self, config_path, log=None):
        self.config_path = Path(config_path).resolve()
        self.cfg = config.load(self.config_path)
        self.workdir, self.name = self.cfg["workdir"], self.cfg["name"]
        self._log = log

    # ------------------------------------------------------------ logging and configs
    def log(self, msg):
        if self._log:
            self._log(msg)
        else:
            print(msg, flush=True)
        with open(self.workdir / "log.txt", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def config(self, return_period=None, kind="fluvial"):
        return config.load(self.config_path, return_period=return_period, kind=kind)

    # ------------------------------------------------------------ steps
    def prepare(self, refresh=False):
        """Gauges, rasters and their checks (the prepare stage)."""
        from . import domain, gauge_checks, raster_checks, rasters, usgs
        cfg = self.cfg
        dom = domain.build(cfg, self.log)
        g = usgs.run(cfg, dom, self.log, refresh=refresh)
        gauge_checks.run(cfg, dom, g, self.log)
        out = rasters.run(cfg, dom, self.log, refresh=refresh)
        return raster_checks.run(cfg, dom, out, self.log)

    def rain(self, refresh=False):
        """NLDAS-2 rain, rain frequency; returns the depth-duration table (mm)."""
        from . import domain, rain
        return rain.report(self.cfg, domain.build(self.cfg, self.log), self.log, refresh=refresh)

    def frequency(self):
        """Peak-flow frequency (LP3) at the gauges."""
        from . import frequency
        return frequency.run(self.cfg, self.log)

    def build(self, return_period=None, kind="fluvial"):
        """LISFLOOD-FP input files of one scenario; returns the number of FAIL checks."""
        from . import domain, inflows, lisflood, model_checks, rasters
        cfg = self.config(return_period, kind)
        self.log(f"--- {dt.datetime.now():%Y-%m-%d %H:%M} floodwright model {cfg['name']} {config.scenario_name(return_period, kind)}")
        dom = domain.build(cfg, self.log)
        out = rasters.run(cfg, dom, self.log, refresh=False)
        F = inflows.run(cfg, dom, out, self.log)
        B = lisflood.build(cfg, dom, out, F, self.log)
        return model_checks.run(cfg, dom, out, F, B, self.log)["FAIL"]

    def run(self, return_period=None, kind="fluvial", results=True, animation=True):
        """Run LISFLOOD-FP on a built scenario (in this process, until it ends), then its results."""
        from . import solver
        cfg = self.config(return_period, kind)
        self.log(f"--- {dt.datetime.now():%Y-%m-%d %H:%M} floodwright run {cfg['name']} {config.scenario_name(return_period, kind)}")
        r = solver.run(cfg, self.log)
        if results and r.get("ok"):
            self.results(return_period, kind, animation=animation)
        return r

    def results(self, return_period=None, kind="fluvial", animation=True):
        from . import results
        return results.run(self.config(return_period, kind), self.log, animation=animation)

    def export(self, scenarios=None):
        """maps/: GeoTIFF, PNG, NetCDF and GIF of every finished scenario (or only those named)."""
        from . import maps
        return maps.run(self.cfg, self.log, only=scenarios)

    def design(self, return_period, kinds=("fluvial", "pluvial"), animation=True):
        """A T-year flood of any return period: model, run and results for each kind, then the maps, including
        the T-year combined map when both kinds exist. Returns the scenario names made."""
        T = float(return_period)
        if T <= 1:
            raise ValueError("the return period must be more than 1 year")
        made = []
        for kind in kinds:
            if kind == "combined":
                continue
            if self.build(T, kind):
                raise RuntimeError(f"{config.scenario_name(T, kind)}: the model checks failed (see checks/)")
            r = self.run(T, kind, results=True, animation=animation)
            if not r.get("ok"):
                raise RuntimeError(f"{config.scenario_name(T, kind)}: LISFLOOD-FP stopped with an error")
            made.append(config.scenario_name(T, kind))
        if {"fluvial", "pluvial"} <= set(kinds) or all((self.workdir / config.folder_and_tag(T, k)[0] / "results").exists()
                                                       for k in ("fluvial", "pluvial")):
            made.append(config.scenario_name(T, "combined"))
        self.export(made)
        return made

    def run_all(self, refresh=False, animation=True):
        """Everything the config's `plan` asks for, in order (the `all` stage, like one LISFLOOD-FP run of a .par):
        data (gauges, rasters; rain if a kind needs it; flood frequency if there are return periods), the event for
        each kind (build, run, results), a T-year flood for each return period, and the maps.
        Calibration is not part of it: run `calibrate` separately and put the best values in the config.
        Returns the scenario names made."""
        plan = self.cfg["plan"]
        kinds = [k for k in config.KINDS if k in plan["kinds"]]
        Ts = [float(T) for T in plan["return_periods"]]
        t0 = dt.datetime.now()
        self.log(f"--- {t0:%Y-%m-%d %H:%M} floodwright all {self.name}: events {', '.join(kinds) or 'none'}; "
                 f"return periods {', '.join(f'{T:g}' for T in Ts) or 'none'}")
        if self.prepare(refresh=refresh)["FAIL"]:
            raise RuntimeError("the raster checks failed (see checks/raster_report.txt)")
        # a T-year combined map is the larger of the T-year river and rain maps, so "combined" asks for both
        design_kinds = ["fluvial", "pluvial"] if "combined" in kinds else [k for k in kinds if k != "combined"]
        if {"pluvial", "combined"} & set(kinds):
            self.rain(refresh=refresh)
        if Ts and "fluvial" in design_kinds:
            self.frequency()
        made = []
        for kind in kinds:
            name = config.scenario_name(None, kind)
            if self.build(None, kind):
                raise RuntimeError(f"{name}: the model checks failed (see checks/)")
            if not self.run(None, kind, results=True, animation=animation).get("ok"):
                raise RuntimeError(f"{name}: LISFLOOD-FP stopped with an error")
            made.append(name)
        for T in Ts:
            made += self.design(T, kinds=tuple(design_kinds), animation=animation)
        self.export()
        self.log(f"--- floodwright all {self.name}: made {', '.join(made)} in "
                 f"{(dt.datetime.now() - t0).total_seconds() / 60:.1f} min; maps in {self.workdir / 'maps'}")
        return made

    # ------------------------------------------------------------ outputs
    def scenarios(self):
        """Finished scenarios with their flooded areas (from maps/index.csv where exported)."""
        from . import maps
        rows = [{"scenario": s, "return_period": T, "kind": k, "folder": str(d)} for s, T, k, d in maps.scenarios(self.cfg)]
        S = pd.DataFrame(rows, columns=["scenario", "return_period", "kind", "folder"])
        Ts = sorted({r["return_period"] for r in rows if r["return_period"]})
        have = set(S.scenario)
        extra = [{"scenario": config.scenario_name(T, "combined"), "return_period": T, "kind": "combined", "folder": ""}
                 for T in Ts if {config.scenario_name(T, "fluvial"), config.scenario_name(T, "pluvial")} <= have]
        S = pd.concat([S, pd.DataFrame(extra)], ignore_index=True) if extra else S
        idx = self.workdir / "maps" / "index.csv"
        if idx.exists():
            I = pd.read_csv(idx).drop(columns=["return_period", "kind"], errors="ignore")
            S = S.merge(I, on="scenario", how="left")
        return S

    def _folder(self, scenario):
        T, kind = _parse(scenario)
        return self.workdir / config.folder_and_tag(T, kind)[0]

    def depth_max(self, scenario):
        """Highest depth (m, NaN outside the active area) and a dict with the grid and the source."""
        from . import maps
        T, kind = _parse(scenario)
        if T is not None and kind == "combined":
            a, ia = self.depth_max(config.scenario_name(T, "fluvial"))
            b, _ = self.depth_max(config.scenario_name(T, "pluvial"))
            fd = np.where(np.isfinite(a), np.fmax(np.nan_to_num(a), np.nan_to_num(b)), np.nan)
            src = np.where(np.nan_to_num(b) > np.nan_to_num(a), 2, 1)
            return fd, {**ia, "scenario": scenario, "source": src}
        d = self._folder(scenario)
        fd, dem, act = maps.depth_max(d, self.name)
        meta = json.loads((d / "model.json").read_text())
        return fd, {"scenario": scenario, "grid": meta["grid"], "t0_utc": meta["t0_utc"], "dem": dem, "folder": d,
                    "meta": meta}

    def frames(self, scenario):
        """Depth snapshots: (seconds from t0, array of shape (n, ny, nx)), or (None, None) without a time series."""
        from . import maps
        T, kind = _parse(scenario)
        if T is not None and kind == "combined":
            return None, None
        t, f = maps._frames(self._folder(scenario))
        return (t, np.asarray(f, dtype="float32")) if t is not None else (None, None)

    def save(self, scenario, path, fmt=None):
        """Save a scenario's output; the format follows the file extension (see SAVE_FORMATS)."""
        from . import maps
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = (fmt or path.suffix).lower()
        if not ext.startswith("."):
            ext = "." + ext
        fd, info = self.depth_max(scenario)
        meta = info.get("meta") or self.depth_max(config.scenario_name(_parse(scenario)[0], "fluvial"))[1]["meta"]
        if ext in (".tif", ".tiff"):
            bands = {"depth_max_m": fd.astype("float32")}
            if "source" in info:
                bands["deeper_source_1river_2rain"] = np.where(np.isfinite(fd), info["source"], 0).astype("float32")
            maps.write_geotiff(path, bands, meta)
        elif ext == ".asc":
            from .lisflood import NODATA, _asc
            g = meta["grid"]
            _asc(path, np.where(np.isfinite(fd), fd, NODATA), "%.3f", g["x_min"], g["y_max"], g["resolution_m"])
        elif ext == ".nc":
            t, fr = self.frames(scenario)
            if t is None:
                raise ValueError(f"{scenario} has no time series (a T-year combined map is the larger of two runs); "
                                 "save it as .tif or .asc")
            maps.write_netcdf(path, t, fr, fd, meta, scenario)
        elif ext == ".png":
            src = self.workdir / "maps" / f"{scenario}_map.png"
            if not src.exists():
                self.export([scenario])
            shutil.copyfile(src, path)
        elif ext == ".gif":
            src = self._folder(scenario) / "results" / "flood_animation.gif"
            if not src.exists():
                raise ValueError(f"{scenario} has no animation")
            shutil.copyfile(src, path)
        elif ext == ".csv":
            S = self.scenarios()
            S[S.scenario == scenario].to_csv(path, index=False)
        else:
            raise ValueError(f"unknown format {ext}: use one of {', '.join(SAVE_FORMATS)}")
        return path
