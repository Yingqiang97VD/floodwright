"""Calibration of the river channels against the gauge peak levels of an event.

Every combination in cfg["calibration"] (channel depth factor x channel Manning's n) becomes a run in
<workdir>/model/cal/<tag>/ that shares the model files and has its own bed, start and settings. The runs go
one after another (cal/run_all.cmd, or `calibrate --run`). Scoring compares each run's highest water level
with the USGS annual peak level at the gauges whose peak flow the model gets right (results.calibration_gauges),
so that a level error caused by a wrong inflow does not steer the channel. Writes checks/calibration_report.txt,
calibration.png and calibration_best.json.
"""
import itertools
import json
import math
import os
import subprocess

import numpy as np
import pandas as pd

from . import lisflood, results, solver


def variants(cfg):
    g = cfg.get("calibration") or {}
    fs = g.get("channel_depth_factor") or [cfg["channel_depth_factor"]]
    ns = g.get("channel_manning_n") or [cfg["channel_manning_n"]]
    return [(float(f), float(n), f"d{float(f):g}_n{float(n):g}") for f, n in itertools.product(fs, ns)]


def prepare(cfg, B, log=print):
    md = B["dir"]
    cal = md / "cal"
    cal.mkdir(exist_ok=True)
    name, sim = cfg["name"], B["meta"]["sim_time_s"]
    exe = solver.find_exe(cfg)
    rows = []
    for f, n, tag in variants(cfg):
        lisflood.write_variant(cfg, B, cal / tag, f, n, sim, tag)
        rows.append({"tag": tag, "channel_depth_factor": f, "channel_manning_n": n})
    lines = ["@echo off", f"set PATH={exe.parent};%PATH%"]
    for r in rows:
        d = cal / r["tag"]
        lines += [f'cd /d "{d}"', f'if not exist done.txt ("{exe}" -v {name}.par > run.log 2>&1 && echo done> done.txt)']
    (cal / "run_all.cmd").write_text("\r\n".join(lines) + "\r\n")
    (cal / "variants.json").write_text(json.dumps(rows, indent=1))
    log(f"calibrate: {len(rows)} runs written to {cal} (each shares the model files; its own bed.asc, start.asc and .par)")
    log(f"calibrate: run them one after another with {cal / 'run_all.cmd'} (or `calibrate --run`), then `calibrate --score`")
    return rows


def _run_folders(cfg, todo, log=print):
    """Run LISFLOOD-FP in each (label, folder) not yet done, `calibration_workers` at a time; each run gets its share
    of the CPU cores (OMP_NUM_THREADS). A finished run leaves done.txt."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [(lab, d) for lab, d in todo if not (d / "done.txt").exists()]
    if not todo:
        return
    exe = solver.find_exe(cfg)
    workers = max(1, min(int(cfg.get("calibration_workers") or 1), len(todo)))
    env = os.environ.copy()
    env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    if workers > 1:
        env["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or workers) // workers))
        log(f"calibrate: {len(todo)} runs, {workers} at a time ({env['OMP_NUM_THREADS']} threads each)")

    def one(job):
        lab, d = job
        log(f"calibrate: running {lab}")
        with open(d / "run.log", "w") as f:
            rc = subprocess.run([str(exe), "-v", f"{cfg['name']}.par"], cwd=d, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        if rc == 0:
            (d / "done.txt").write_text("done\n")
        status = "finished" if rc == 0 else f"stopped with an error (exit code {rc}, see {d / 'run.log'})"
        log(f"calibrate: {lab} {status}")
        return rc

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))


def run_all(cfg, log=print):
    cal = cfg["workdir"] / cfg["model_folder"] / "cal"
    rows = json.loads((cal / "variants.json").read_text())
    _run_folders(cfg, [(r["tag"], cal / r["tag"]) for r in rows], log)


def score(cfg, log=print):
    cal = cfg["workdir"] / cfg["model_folder"] / "cal"
    rows = json.loads((cal / "variants.json").read_text())
    res = []
    for r in rows:
        d = cal / r["tag"]
        if not (d / "done.txt").exists():
            log(f"calibrate: {r['tag']} has not finished; left out")
            continue
        R = results.Run(cfg, d / "results", d)
        Fl, _ = results.flows(R)
        L, _ = results.levels(R)
        res.append({**r, "L": {x["site"]: x for x in L}, "use": set(results.calibration_gauges(L, Fl)),
                    "flows": {f["site"]: f["model_peak"] / f["gauge_peak"] for f in Fl if f["gauge_peak"]},
                    "wall_min": R.wall_s() / 60})
    if not res:
        raise SystemExit("no finished calibration runs to score")
    # gauges chosen once, in the run with the config's current channel values (or the first run): an extreme run
    # whose routing changes a peak must not drop a gauge from the comparison
    ref = next((x for x in res if math.isclose(x["channel_depth_factor"], float(cfg["channel_depth_factor"]))
                and math.isclose(x["channel_manning_n"], float(cfg["channel_manning_n"]))), res[0])
    use = set(ref["use"])
    if not use:
        use = {s for s, x in ref["L"].items() if x["river"] and np.isfinite(x["diff"])}
        log("calibrate: no gauge had a matching peak flow; scoring on all gauges on model rivers")
    use = {s for s in use if all(s in x["L"] for x in res)}
    use = sorted(use, key=lambda s: -res[0]["L"][s]["area"])
    allg = sorted({s for x in res for s, v in x["L"].items() if v["river"] and np.isfinite(v["diff"])}, key=lambda s: -res[0]["L"][s]["area"])
    table = []
    for x in res:
        e = np.array([x["L"][s]["diff"] for s in use])
        a = np.array([x["L"][s]["diff"] for s in allg if s in x["L"]])
        lowe = np.array([x["L"][s]["low_diff"] for s in use if np.isfinite(x["L"][s]["low_diff"])])
        table.append({"tag": x["tag"], "channel_depth_factor": x["channel_depth_factor"], "channel_manning_n": x["channel_manning_n"],
                      "mae_m": float(np.mean(np.abs(e))), "rmse_m": float(np.sqrt(np.mean(e ** 2))), "mean_m": float(e.mean()),
                      "all_gauges_mae_m": float(np.mean(np.abs(a))), "low_flow_mean_m": float(lowe.mean()) if len(lowe) else np.nan,
                      "run_min": x["wall_min"], **{s: x["L"][s]["diff"] for s in allg if s in x["L"]}})
    T = pd.DataFrame(table).sort_values("mae_m")
    best = T.iloc[0]
    out = cfg["workdir"] / "checks"
    names = {s: res[0]["L"][s]["name"] for s in allg}
    lines = [f"Calibration of the river channels: {cfg['name']}", "",
             f"Parameters: channel depth = factor x Bieger bankfull depth; channel Manning's n. {len(res)} runs.",
             f"Score: mean absolute error of (model - USGS annual peak level) at the {len(use)} gauges on model rivers whose "
             f"peak flow the model gets within 15% (in run {ref['tag']}); the mean absolute error, unlike the RMSE, is not "
             f"dominated by a gauge whose error the channel settings cannot remove:"] + [f"  {s} {names[s][:50].title()}" for s in use] + [
             "", "Runs, best first (level errors in m; low_flow_mean = model minus gauge at low flow, calibration gauges):",
             T[["tag", "mae_m", "rmse_m", "mean_m", "all_gauges_mae_m", "low_flow_mean_m", "run_min"]].round(2).to_string(index=False), "",
             "Peak level error at every gauge on a model river (m), per run:",
             T.set_index("tag")[[s for s in allg if s in T]].round(2).T.rename(index=lambda s: f"{s} {names[s][:28].title()}").to_string(), "",
             f"Best: channel_depth_factor {best.channel_depth_factor:g}, channel_manning_n {best.channel_manning_n:g} "
             f"(mean absolute error {best.mae_m:.2f} m, RMSE {best.rmse_m:.2f} m, mean {best.mean_m:+.2f} m). Put these in the "
             f"config and run the model stage again.",
             "A best value on the edge of the grid means the optimum may lie beyond it: widen the grid in `calibration`."]
    (out / "calibration_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "calibration_best.json").write_text(json.dumps({"channel_depth_factor": float(best.channel_depth_factor),
                                                            "channel_manning_n": float(best.channel_manning_n),
                                                            "mae_m": round(float(best.mae_m), 3), "rmse_m": round(float(best.rmse_m), 3),
                                                            "gauges": use}, indent=1))
    log("\n".join(lines))
    _figure(cfg, T, use, allg, names, out)
    return best


# ---------------------------------------------------------------- infiltration (combined event runs)
def infiltration_factors(cfg):
    return [float(f) for f in (cfg.get("calibration") or {}).get("infiltration_factor", [1.0, 0.5, 0.25, 0.1, 0.0])]


def prepare_infiltration(cfg, log=print):
    """One run per infiltration factor in <model_combined>/cal_inf/f<factor>/, sharing the model files and rain;
    each has its own infiltration.asc (the built grid scaled) and keeps the depth snapshots, so the best run's
    results can become the event's combined results without running it again."""
    md = cfg["workdir"] / cfg["model_folder"]
    meta = json.loads((md / "model.json").read_text())
    f0 = float((meta.get("rain") or {}).get("infiltration_factor", 1.0))
    if float(cfg["pluvial"].get("drain_rate_mm_h", 0.0)):
        log("calibrate: drain_rate_mm_h is not 0; scaling infiltration.asc also scales the drain rate")
    name, sim = cfg["name"], float(meta["sim_time_s"])
    hdr = (md / "infiltration.asc").read_text().splitlines()[:6]
    grid = results.read_asc(md / "infiltration.asc")
    exe = solver.find_exe(cfg)
    rows = []
    for f in infiltration_factors(cfg):
        d = md / "cal_inf" / f"f{f:g}"
        d.mkdir(parents=True, exist_ok=True)
        g = np.where(np.isfinite(grid), grid * f / f0, lisflood.NODATA)
        np.savetxt(d / "infiltration.asc", g, fmt="%.4f", header="\n".join(hdr), comments="")
        txt = lisflood.par_text(name, sim, lisflood.snapshot_interval_s(cfg, sim), float(cfg["channel_manning_n"]),
                                cfg["start_water"], base="../../", bed="../../bed.asc", start="../../start.asc", rain=True,
                                infil="infiltration.asc")
        (d / f"{name}.par").write_text(f"# infiltration calibration: factor {f:g}\n" + txt)
        rows.append({"tag": f"f{f:g}", "infiltration_factor": f})
    (md / "cal_inf" / "variants.json").write_text(json.dumps(rows, indent=1))
    log(f"calibrate: {len(rows)} infiltration runs written to {md / 'cal_inf'} (factors {', '.join(r['tag'] for r in rows)})")
    return rows


def run_infiltration(cfg, log=print):
    cal = cfg["workdir"] / cfg["model_folder"] / "cal_inf"
    rows = json.loads((cal / "variants.json").read_text())
    _run_folders(cfg, [(f"infiltration factor {r['infiltration_factor']:g}", cal / r["tag"]) for r in rows], log)


def score_infiltration(cfg, log=print):
    """Score each run by the discharge at the gauges whose water comes mostly from rain on the grid (drainage area
    below the active area): mean |ln(model/gauge)| of the peak and of the daily-mean volume, averaged."""
    md = cfg["workdir"] / cfg["model_folder"]
    cal = md / "cal_inf"
    act_km2 = float(np.isfinite(results.read_asc(md / "dem.asc")).sum()) * json.loads((md / "model.json").read_text())["grid"]["resolution_m"] ** 2 / 1e6
    rows, per = [], {}
    for r in json.loads((cal / "variants.json").read_text()):
        d = cal / r["tag"]
        if not (d / "done.txt").exists():
            log(f"calibrate: {r['tag']} has not finished; left out")
            continue
        R = results.Run(cfg, d / "results", md)
        Fl, _ = results.flows(R)
        use = [f for f in Fl if np.isfinite(f["gauge_peak"]) and f["gauge_peak"] > 0 and f["area"] < act_km2]
        pk = {f["site"]: f["model_peak"] / f["gauge_peak"] for f in use}
        vol = {f["site"]: f["vol_ratio"] for f in use if np.isfinite(f["vol_ratio"])}
        sp = float(np.mean([abs(math.log(v)) for v in pk.values()])) if pk else np.nan
        sv = float(np.mean([abs(math.log(v)) for v in vol.values()])) if vol else np.nan
        rows.append({**r, "score": np.nanmean([sp, sv]), "peak_mean_abs_log": sp, "volume_mean_abs_log": sv,
                     "peak_ratio_median": float(np.median(list(pk.values()))) if pk else np.nan,
                     "volume_ratio_median": float(np.median(list(vol.values()))) if vol else np.nan, "gauges": len(pk)})
        per[r["tag"]] = {f["site"]: (f["name"], pk.get(f["site"]), vol.get(f["site"])) for f in use}
    if not rows:
        raise SystemExit("no finished infiltration runs to score")
    T = pd.DataFrame(rows).sort_values("score")
    best = T.iloc[0]
    lines = [f"Calibration of the infiltration (combined run of the event): {cfg['name']}", "",
             f"Score: mean |ln(model/gauge)| of the peak flow and of the daily-mean volume (from day 2), averaged, at the "
             f"gauges draining less than the active area ({act_km2:,.0f} km2), whose water comes mostly from the rain on the grid.",
             "", T.round(3).to_string(index=False), "", "Per gauge (peak ratio / volume ratio):"]
    sites = sorted({s for v in per.values() for s in v})
    for s in sites:
        nm = next(v[s][0] for v in per.values() if s in v)
        lines.append(f"  {s:10s} {nm[:40].title():40s} " + "  ".join(
            f"{t}: {per[t][s][1]:.2f}/{per[t][s][2] if per[t][s][2] is not None else float('nan'):.2f}" if s in per[t] else f"{t}: -"
            for t in T.tag))
    lines += ["", f"Best: infiltration_factor {best.infiltration_factor:g} (score {best.score:.3f}; median peak x{best.peak_ratio_median:.2f}, "
              f"median volume x{best.volume_ratio_median:.2f}). A best value on the edge of the factors tried may lie beyond them."]
    out = cfg["workdir"] / "checks"
    (out / "calibration_infiltration_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "calibration_infiltration_best.json").write_text(json.dumps({"infiltration_factor": float(best.infiltration_factor),
                                                                        "score": round(float(best.score), 4)}, indent=1))
    log("\n".join(lines))
    return best


def _figure(cfg, T, use, allg, names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    results._style(plt)
    fs = sorted(T.channel_depth_factor.unique())
    ns = sorted(T.channel_manning_n.unique())
    M = np.full((len(fs), len(ns)), np.nan)
    for r in T.itertuples():
        M[fs.index(r.channel_depth_factor), ns.index(r.channel_manning_n)] = r.mae_m
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=results.SURF, gridspec_kw=dict(width_ratios=[1, 1.6]))
    im = a1.imshow(M, cmap="Blues_r", aspect="auto")
    for i in range(len(fs)):
        for j in range(len(ns)):
            if np.isfinite(M[i, j]):
                a1.text(j, i, f"{M[i, j]:.2f} m", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] < np.nanmean(M) else results.INK)
    a1.set_xticks(range(len(ns)), [f"{n:g}" for n in ns]); a1.set_yticks(range(len(fs)), [f"{f:g}" for f in fs])
    a1.set_xlabel("Channel Manning's n"); a1.set_ylabel("Channel depth factor (x Bieger depth)")
    a1.set_title(f"Mean absolute peak-level error, {len(use)} calibration gauges", loc="left", fontweight="bold")
    best = T.iloc[0]
    y = np.arange(len(allg))
    for r in T.to_dict("records"):
        v = [r.get(s, np.nan) for s in allg]
        style = dict(color=results.C_MODEL, s=34, zorder=5) if r["tag"] == best.tag else dict(color="#c9c8c2", s=14, zorder=3)
        a2.scatter(v, y, label=f"best: {r['tag']}" if r["tag"] == best.tag else None, **style)
    a2.axvline(0, color=results.INK, lw=0.8)
    a2.set_yticks(range(len(allg)), [f"{'* ' if s in use else ''}{names[s][:30].title()}" for s in allg], fontsize=7.5)
    a2.invert_yaxis()
    a2.set_xlabel("Model minus USGS peak level (m)")
    a2.set_title("Peak level error per gauge (grey: other runs; * calibration gauge)", loc="left", fontweight="bold")
    a2.grid(color=results.RULE, lw=0.5, axis="x"); a2.spines[["top", "right"]].set_visible(False); a2.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{cfg['name']}: calibration of the river channels", x=0.03, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "calibration.png", dpi=110, facecolor=results.SURF)
    plt.close(fig)
