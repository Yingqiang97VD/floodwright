"""Run LISFLOOD-FP on the files of the model stage."""
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np


def find_exe(cfg):
    if cfg.get("lisflood_exe"):
        p = Path(cfg["lisflood_exe"])
        if not p.exists():
            raise SystemExit(f"lisflood_exe not found: {p}")
        return p
    try:                                                     # the lisflood_fp Python package (the Windows wheel)
        import lisflood_fp
        return Path(lisflood_fp.exe_path())
    except (ImportError, FileNotFoundError, AttributeError):
        pass
    for n in ("lisflood", "lisflood.exe"):
        if shutil.which(n):
            return Path(shutil.which(n))
    raise SystemExit("lisflood.exe not found: install the lisflood_fp wheel (see README.md), put lisflood.exe on PATH, "
                     "or set lisflood_exe in the config")


def _mass(path):
    if not path.exists():
        return None
    try:
        m = np.loadtxt(path, skiprows=1, ndmin=2)
    except ValueError:
        return None
    return m if len(m) else None


def _bdy_total(bdy, t, meta_file):
    """Total inflow (m3/s) in the .bdy file at time t (the file holds m3/s divided by the cell width)."""
    import json
    if not bdy.exists() or not meta_file.exists():
        return None
    dx = json.loads(meta_file.read_text())["grid"]["resolution_m"]
    lines = bdy.read_text().splitlines()[1:]
    i, total = 0, 0.0
    while i < len(lines):
        n = int(lines[i + 1].split()[0])
        a = np.array([[float(x) for x in s.split()] for s in lines[i + 2:i + 2 + n]])
        total += float(np.interp(t, a[:, 1], a[:, 0])) * dx
        i += 2 + n
    return total


def run(cfg, log=print, hours=None, detach=False):
    md = cfg["workdir"] / cfg["model_folder"]
    name = cfg["name"]
    par = md / f"{name}.par"
    if not par.exists():
        raise SystemExit("no model files yet: run the model stage first")
    exe = find_exe(cfg)
    txt = par.read_text()
    full = float(re.search(r"^sim_time\s+(\S+)", txt, re.M).group(1))
    if hours:
        txt = re.sub(r"^sim_time\s+\S+", f"sim_time         {hours * 3600:.0f}", txt, flags=re.M)
        txt = re.sub(r"^dirroot\s+\S+", f"dirroot          test_{hours:g}h", txt, flags=re.M)
        txt = re.sub(r"^saveint\s+\S+", f"saveint          {hours * 3600:.0f}", txt, flags=re.M)
        par = md / f"{name}_test.par"
        par.write_text(txt)
        out = md / f"test_{hours:g}h"
    else:
        out = md / "results"
    env = os.environ.copy()
    env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    logfile = md / f"{par.stem}.log"
    cmd = [str(exe), "-v", par.name]
    if detach:
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        f = open(logfile, "w")
        try:
            p = subprocess.Popen(cmd, cwd=md, stdout=f, stderr=subprocess.STDOUT, env=env,
                                 creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0))
        except OSError:
            p = subprocess.Popen(cmd, cwd=md, stdout=f, stderr=subprocess.STDOUT, env=env, creationflags=flags)
        log(f"run: LISFLOOD-FP started in the background (process {p.pid}); output in {out}, log in {logfile}")
        return {"pid": p.pid}
    log(f"run: {exe} -v {par.name} (in {md}); log in {logfile}")
    t = time.time()
    with open(logfile, "w") as f:
        rc = subprocess.run(cmd, cwd=md, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    wall = time.time() - t
    m = _mass(out / f"{name}.mass")
    if rc != 0 or m is None:
        tail = logfile.read_text(errors="replace").splitlines()[-15:]
        log("run: LISFLOOD-FP stopped with an error; end of the log:\n  " + "\n  ".join(tail))
        return {"ok": False, "wall_s": wall}
    done = float(m[-1, 0])
    res = {"ok": True, "wall_s": wall, "simulated_s": done, "dt_min": float(m[1:, 1].min()) if len(m) > 1 else float(m[0, 1]),
           "dt_max": float(m[:, 1].max()), "steps": float(m[-1, 3]), "volume_m3": float(m[-1, 5]),
           "qin_m3s": float(m[-1, 6]), "qout_m3s": float(m[-1, 8]), "area_wet_km2": float(m[-1, 4]) / 1e6,
           "max_volume_error_m3": float(np.abs(m[:, 10]).max()), "full_s": full}
    log(f"run: {done / 3600:.2f} h simulated in {wall / 60:.1f} min; time step {res['dt_min']:.2f}-{res['dt_max']:.2f} s; "
        f"inflow {res['qin_m3s']:.0f} m3/s, outflow {res['qout_m3s']:.0f} m3/s at the end; wet area {res['area_wet_km2']:.0f} km2")
    want = _bdy_total(md / f"{name}.bdy", done, md / "model.json")
    if want is not None:
        res["qin_bdy_m3s"] = want
        ok = abs(res["qin_m3s"] - want) <= 0.02 * max(want, 1.0)
        log(f"run: inflow in the solver {res['qin_m3s']:.0f} m3/s against {want:.0f} m3/s in the .bdy file at that time: "
            f"{'agree' if ok else 'DO NOT AGREE (units?)'}")
        res["ok"] = ok
    if hours:
        log(f"run: at this speed the full {full / 86400:g}-day run takes about {wall * full / max(done, 1) / 3600:.1f} h "
            f"(more once the floodplains are wet)")
    return res
