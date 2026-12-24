"""floodwright window: a case from start to finish, one step at a time (PySide6 + matplotlib).

    python -m floodwright gui [config.json]        (or floodwright_gui.bat)

Steps (left column; each shows its own settings, explained, and what is done):
  1 Earth Engine   sign-in guide with links, the Cloud project ID, sign in with Google, test
  2 Study area     a US county (optionally grown to its watersheds) or an outline file; cell size; run-time estimate
  3 Scenario       the historical event, the return periods, river and/or rain
  4 Data           download and check gauges, elevation, land cover, rivers, rain, flood frequency
  5 Model          settings of the model (channels, rain losses, output)
  6 Calibration    river channels (and rain infiltration) against the gauges; use the best values
  7 Run            build and run the scenarios, with progress
  8 Maps           the flood maps: highest depth, depth through time, saving
Every step that downloads or runs works in a separate process, so the window stays usable; its output shows at
the bottom with a progress bar. Settings are saved in the case's config file as they are changed.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

KIND_LABEL = {"fluvial": "River flood", "pluvial": "Rain only (pluvial)", "combined": "Rain and rivers (combined)"}
FORMATS = [("GeoTIFF, highest depth (*.tif)", ".tif"), ("ESRI ASCII grid, highest depth (*.asc)", ".asc"),
           ("NetCDF, depth through time (*.nc)", ".nc"), ("PNG map (*.png)", ".png"), ("GIF animation (*.gif)", ".gif"),
           ("CSV summary (*.csv)", ".csv")]
STEPS = [("ee", "Earth Engine"), ("area", "Study area"), ("scenario", "Scenario"), ("data", "Data"),
         ("model", "Model"), ("calibration", "Calibration"), ("runs", "Run"), ("maps", "Maps")]
RETURN_PERIODS = [2, 5, 10, 25, 50, 100, 200, 500]
# Run-time estimate: the Nashville 2010 river run (3,740 km2 active, 90 m, 16 days) took 2.3 min on a 16-core laptop.
# Time grows with the area and as the cube of 1/cell size (4x the cells, 2x the time steps).
SPEED_REF = {"minutes": 2.33, "km2": 3740.0, "res": 90.0, "days": 16.0}
INK, INK2, ACCENT, OK, WARN, BAD = "#1f1e1c", "#52514e", "#1f6feb", "#1a7f37", "#9a6700", "#cf222e"


def estimate_min(area_km2, res, days):
    return SPEED_REF["minutes"] * area_km2 / SPEED_REF["km2"] * (SPEED_REF["res"] / res) ** 3 * days / SPEED_REF["days"]


def fmt_minutes(m):
    if m < 1:
        return "under a minute"
    if m < 90:
        return f"about {m:.0f} min"
    return f"about {m / 60:.1f} h"


def report_result(path):
    """('0 FAIL, 6 WARN, 13 INFO', fails, warns) from the Result line of a check report, or None."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("Result:"):
            txt = line.split(":", 1)[1].strip()
            nums = {w: int(n) for n, w in (p.split() for p in txt.split(",") if len(p.split()) == 2)}
            return txt, nums.get("FAIL", 0), nums.get("WARN", 0)
    return None


def report_warnings(path, n=8):
    """The WARN/FAIL headlines of a check report."""
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.startswith(("WARN ", "FAIL "))][:n]


def main(config_path=None, screenshots=None):
    import matplotlib
    matplotlib.use("QtAgg")
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure
    from PySide6 import QtCore, QtGui, QtWidgets

    from . import config as cfgmod
    from . import earthengine, params
    from .results import DEPTH_BOUNDS, DEPTH_COLORS, SURF, _hillshade, _zoom_box

    def python_exe():
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
            exe = exe.parent / "python.exe"              # a console interpreter, so the output reaches the window
        return str(exe)

    def hint(text):
        w = QtWidgets.QLabel(text)
        w.setWordWrap(True)
        w.setStyleSheet(f"color: {INK2}")
        w.setTextInteractionFlags(QtCore.Qt.TextBrowserInteraction)
        w.setOpenExternalLinks(True)
        return w

    def title(text, sub=None):
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 6)
        t = QtWidgets.QLabel(text)
        t.setStyleSheet(f"font-size: 17pt; font-weight: 600; color: {INK}")
        v.addWidget(t)
        if sub:
            v.addWidget(hint(sub))
        return box

    def badge(state, text):
        color = {"done": OK, "warn": WARN, "fail": BAD, "todo": INK2, "run": ACCENT}[state]
        mark = {"done": "✓", "warn": "!", "fail": "✗", "todo": "○", "run": "●"}[state]
        return f'<span style="color:{color}; font-weight:600">{mark}</span> {text}'

    # ================================================================ settings form built from params.P
    class ParamForm(QtWidgets.QWidget):
        changed = QtCore.Signal(str)

        def __init__(self, keys, win):
            super().__init__()
            self.win, self.keys, self.w = win, keys, {}
            outer = QtWidgets.QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            main = QtWidgets.QFormLayout()
            main.setLabelAlignment(QtCore.Qt.AlignRight)
            outer.addLayout(main)
            adv_keys = [k for k in keys if params.BY_KEY[k].get("advanced")]
            more = None
            if adv_keys:
                more = QtWidgets.QToolButton()
                more.setText("More settings")
                more.setCheckable(True)
                more.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
                more.setArrowType(QtCore.Qt.RightArrow)
                more.setStyleSheet("QToolButton { border: none; color: %s; font-weight: 600 }" % ACCENT)
                outer.addWidget(more)
                advw = QtWidgets.QWidget()
                adv = QtWidgets.QFormLayout(advw)
                adv.setLabelAlignment(QtCore.Qt.AlignRight)
                advw.setVisible(False)
                outer.addWidget(advw)
                more.toggled.connect(lambda on: (advw.setVisible(on), more.setArrowType(
                    QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)))
            for k in keys:
                p = params.BY_KEY[k]
                widget = self._widget(p)
                self.w[k] = widget
                lab = QtWidgets.QLabel(p["label"] + (f" ({p['unit']})" if p.get("unit") else ""))
                lab.setToolTip(p["help"])
                cell = QtWidgets.QWidget()
                cv = QtWidgets.QVBoxLayout(cell)
                cv.setContentsMargins(0, 0, 0, 4)
                cv.setSpacing(1)
                cv.addWidget(widget)
                h = QtWidgets.QLabel(p["help"])
                h.setWordWrap(True)
                h.setStyleSheet(f"color: {INK2}; font-size: 8.5pt")
                cv.addWidget(h)
                (adv if p.get("advanced") else main).addRow(lab, cell)

        def _widget(self, p):
            t = p["type"]
            if t == "int":
                w = QtWidgets.QSpinBox()
                w.setRange(int(p.get("min", 0)), int(p.get("max", 10 ** 6)))
                w.setSingleStep(int(p.get("step", 1)))
                w.editingFinished.connect(lambda k=p["key"]: self.changed.emit(k))
            elif t == "float":
                w = QtWidgets.QDoubleSpinBox()
                w.setDecimals(int(p.get("decimals", 2)))
                w.setRange(float(p.get("min", 0)), float(p.get("max", 10 ** 6)))
                w.setSingleStep(float(p.get("step", 10 ** -int(p.get("decimals", 2)))))
                w.editingFinished.connect(lambda k=p["key"]: self.changed.emit(k))
            elif t == "bool":
                w = QtWidgets.QCheckBox()
                w.toggled.connect(lambda _=None, k=p["key"]: self.changed.emit(k))
            elif t == "choice":
                w = QtWidgets.QComboBox()
                for c in p["choices"]:
                    w.addItem(str(c), c)
                w.activated.connect(lambda _=None, k=p["key"]: self.changed.emit(k))
            elif t in ("path", "dir"):
                w = QtWidgets.QWidget()
                hl = QtWidgets.QHBoxLayout(w)
                hl.setContentsMargins(0, 0, 0, 0)
                w.edit = QtWidgets.QLineEdit()
                w.edit.setPlaceholderText("empty: not used" if p["key"] != "lisflood_exe" else "empty: found on PATH")
                w.edit.editingFinished.connect(lambda k=p["key"]: self.changed.emit(k))
                b = QtWidgets.QPushButton("Browse…")
                b.clicked.connect(lambda _=None, k=p["key"], kind=t: self._browse(k, kind))
                hl.addWidget(w.edit, 1)
                hl.addWidget(b)
            else:                                            # optint, optfloat, list: text
                w = QtWidgets.QLineEdit()
                if t.startswith("opt"):
                    w.setPlaceholderText("empty: default")
                if t == "list":
                    w.setPlaceholderText("values separated by commas")
                w.editingFinished.connect(lambda k=p["key"]: self.changed.emit(k))
            w.setToolTip(p["help"])
            w.setMaximumWidth(420)
            return w

        def _browse(self, key, kind):
            if kind == "dir":
                p = QtWidgets.QFileDialog.getExistingDirectory(self, params.BY_KEY[key]["label"])
            else:
                p, _ = QtWidgets.QFileDialog.getOpenFileName(self, params.BY_KEY[key]["label"])
            if p:
                self.w[key].edit.setText(p)
                self.changed.emit(key)

        def load(self, user):
            for k, w in self.w.items():
                p, v = params.BY_KEY[k], params.value(user, k)
                w.blockSignals(True)
                t = p["type"]
                if t in ("int", "float"):
                    w.setValue(v if v is not None else 0)
                elif t == "bool":
                    w.setChecked(bool(v))
                elif t == "choice":
                    i = w.findData(v)
                    w.setCurrentIndex(i if i >= 0 else 0)
                elif t in ("path", "dir"):
                    w.edit.setText("" if v is None else str(v))
                elif t == "list":
                    w.setText(", ".join(f"{x:g}" for x in (v or [])))
                else:
                    w.setText("" if v is None else f"{v:g}")
                w.blockSignals(False)

        def read(self, key):
            """The widget's value, or raises ValueError with a message."""
            p, w = params.BY_KEY[key], self.w[key]
            t = p["type"]
            if t == "int":
                return int(w.value())
            if t == "float":
                return float(w.value())
            if t == "bool":
                return bool(w.isChecked())
            if t == "choice":
                return w.currentData()
            if t in ("path", "dir"):
                s = w.edit.text().strip()
                return s or None
            s = w.text().strip()
            if t == "list":
                vals = [float(x) for x in s.replace(";", ",").split(",") if x.strip()]
                if not vals:
                    raise ValueError(f"{p['label']}: give at least one value")
                return vals
            if not s:
                return None
            x = float(s)
            if not (p.get("min", -1e18) <= x <= p.get("max", 1e18)):
                raise ValueError(f"{p['label']}: {s} is outside {p['min']:g} to {p['max']:g}")
            return int(x) if t == "optint" else x

    # ================================================================ pages
    class Page(QtWidgets.QScrollArea):
        def __init__(self, win):
            super().__init__()
            self.win = win
            self.setWidgetResizable(True)
            self.setFrameShape(QtWidgets.QFrame.NoFrame)
            inner = QtWidgets.QWidget()
            self.v = QtWidgets.QVBoxLayout(inner)
            self.v.setContentsMargins(24, 18, 24, 18)
            self.v.setSpacing(10)
            self.setWidget(inner)

        def form(self, step):
            f = ParamForm(params.STEP_KEYS.get(step, []), self.win)
            f.changed.connect(lambda k, f=f: self.win.set_param(f, k))
            return f

        def group(self, text):
            g = QtWidgets.QGroupBox(text)
            g.setStyleSheet("QGroupBox { font-weight: 600 }")
            return g

        def refresh(self):
            pass

    # ---------------------------------------------------------------- 1 Earth Engine
    class EEPage(Page):
        def __init__(self, win):
            super().__init__(win)
            self.v.addWidget(title("Earth Engine access",
                                   "The elevation, land cover, river and rain data come from Google Earth Engine. Earth Engine "
                                   "is free for research and teaching, but each user needs their own access, once."))
            steps = self.group("First time: get access (about 10 minutes)")
            sl = QtWidgets.QVBoxLayout(steps)
            L = earthengine.LINKS
            a = lambda i: f'<a href="{L[i][1]}">{L[i][0]}</a>'  # noqa: E731
            txt = (
                "<ol style='margin-left:-20px'>"
                f"<li>Use a Google account (your university account works). Check that your use qualifies as non-commercial: {a(1)}.</li>"
                f"<li>Create a Google Cloud project, or pick one you already have: {a(2)}. Note its <b>project ID</b> "
                "(lower-case letters, digits and dashes, shown under the project name), not its display name.</li>"
                f"<li>Register the project for Earth Engine, choosing non-commercial use: {a(3)}. No billing is needed for "
                "non-commercial projects.</li>"
                f"<li>Turn on the Earth Engine API for the project: {a(4)}.</li>"
                "<li>Type the project ID below and press <b>Sign in with Google</b>. A browser page opens; sign in and allow "
                "access. The login is saved on this computer (not in Floodwright and not in the case files).</li>"
                "<li>Press <b>Test connection</b>.</li></ol>"
                f"More detail: {a(0)}; {a(5)}.")
            sl.addWidget(hint(txt))
            self.v.addWidget(steps)

            box = self.group("This computer")
            fl = QtWidgets.QFormLayout(box)
            self.project = QtWidgets.QLineEdit()
            self.project.setPlaceholderText("e.g. my-project-123456")
            self.project.setMaximumWidth(360)
            self.project.editingFinished.connect(self.save_project)
            fl.addRow("Cloud project ID", self.project)
            self.signed = QtWidgets.QLabel()
            fl.addRow("Google sign-in", self.signed)
            row = QtWidgets.QHBoxLayout()
            self.b_sign = QtWidgets.QPushButton("Sign in with Google")
            self.b_sign.clicked.connect(self.sign_in)
            self.b_test = QtWidgets.QPushButton("Test connection")
            self.b_test.clicked.connect(self.test)
            row.addWidget(self.b_sign)
            row.addWidget(self.b_test)
            row.addStretch(1)
            fl.addRow("", row)
            self.result = QtWidgets.QLabel()
            self.result.setWordWrap(True)
            self.result.setTextFormat(QtCore.Qt.RichText)
            fl.addRow("Status", self.result)
            self.v.addWidget(box)
            self.v.addWidget(hint("Nothing here asks for or stores a password or key: the sign-in happens on Google's own "
                                  "page. Organisations that use a service account can instead point the environment "
                                  "variable GOOGLE_APPLICATION_CREDENTIALS to its key file."))
            self.v.addStretch(1)

        def refresh(self):
            self.project.setText(self.win.user.get("ee_project") or self.win.settings.value("ee_project", "") or "")
            p = earthengine.credentials_path()
            self.signed.setText(badge("done", f"saved on this computer ({p})") if p.exists()
                                else badge("todo", "not signed in on this computer yet"))
            ok = self.win.ee_ok
            if ok is None:
                self.result.setText(badge("todo", "not tested in this session"))

        def save_project(self):
            pid = self.project.text().strip()
            self.win.settings.setValue("ee_project", pid)
            if self.win.cfg_path and pid != (self.win.user.get("ee_project") or ""):
                self.win.user["ee_project"] = pid or None
                self.win.save_user()

        def sign_in(self):
            self.save_project()
            code = ("import ee; ee.Authenticate(auth_mode='localhost', force=True); "
                    "print('Google sign-in saved on this computer.')")
            self.win.run_jobs([("Sign in with Google (a browser page opens)", ["-c", code])],
                              done=lambda ok: (self.refresh(), self.test() if ok else None), raw=True)

        def test(self):
            self.save_project()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                ok, msg = earthengine.test(self.project.text().strip())
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self.win.ee_ok = ok
            self.result.setText(badge("done" if ok else "fail", msg))
            self.win.say(("earth engine: " + msg))
            self.win.update_steps()

    # ---------------------------------------------------------------- 2 Study area
    class AreaPage(Page):
        def __init__(self, win):
            super().__init__(win)
            self.v.addWidget(title("Study area", "Choose the area to map: a US county (Census boundary), optionally grown "
                                                 "to the whole watersheds around it so rivers are not cut at the county line, "
                                                 "or your own outline file."))
            body = QtWidgets.QHBoxLayout()
            left = QtWidgets.QVBoxLayout()
            g = self.group("Area")
            gl = QtWidgets.QFormLayout(g)
            self.r_county = QtWidgets.QRadioButton("A US county")
            self.r_file = QtWidgets.QRadioButton("An outline file (shapefile, GeoPackage, GeoJSON)")
            gl.addRow(self.r_county)
            self.state = QtWidgets.QComboBox()
            self.state.addItems(list(earthengine.STATES))
            self.state.setCurrentText("Tennessee")
            self.state.currentTextChanged.connect(lambda _: self.county.clear())
            gl.addRow("State", self.state)
            crow = QtWidgets.QHBoxLayout()
            self.county = QtWidgets.QComboBox()
            self.county.setMinimumWidth(220)
            b_list = QtWidgets.QPushButton("List counties")
            b_list.clicked.connect(self.list_counties)
            crow.addWidget(self.county, 1)
            crow.addWidget(b_list)
            gl.addRow("County", crow)
            self.extend = QtWidgets.QComboBox()
            self.extend.addItem("County only", None)
            for k in earthengine.WATERSHEDS:
                self.extend.addItem(f"County plus the {k} that overlap it", k)
            gl.addRow("Extend to", self.extend)
            b_get = QtWidgets.QPushButton("Get the outline")
            b_get.clicked.connect(self.get_county)
            gl.addRow("", b_get)
            gl.addRow(self.r_file)
            frow = QtWidgets.QHBoxLayout()
            self.file = QtWidgets.QLineEdit()
            self.file.setReadOnly(True)
            b_file = QtWidgets.QPushButton("Choose file…")
            b_file.clicked.connect(self.choose_file)
            frow.addWidget(self.file, 1)
            frow.addWidget(b_file)
            gl.addRow("File", frow)
            left.addWidget(g)
            g2 = self.group("Model grid")
            g2l = QtWidgets.QVBoxLayout(g2)
            self.f = self.form("area")
            g2l.addWidget(self.f)
            self.est = QtWidgets.QLabel()
            self.est.setWordWrap(True)
            g2l.addWidget(self.est)
            left.addWidget(g2)
            left.addStretch(1)
            body.addLayout(left, 3)
            self.fig = Figure(figsize=(5, 5), facecolor="white")
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.canvas.setMinimumSize(380, 380)
            body.addWidget(self.canvas, 2)
            self.v.addLayout(body)
            self.f.changed.connect(lambda _: self.draw())

        def refresh(self):
            u = self.win.user
            self.f.load(u)
            area = u.get("area") or {}
            if area.get("county"):
                self.r_county.setChecked(True)
                self.state.setCurrentText(area.get("state", "Tennessee"))
                self.county.clear()
                self.county.addItem(area["county"])
                i = self.extend.findData(area.get("extend"))
                self.extend.setCurrentIndex(max(i, 0))
            else:
                self.r_file.setChecked(True)
            self.file.setText(str(self.win.path_of("study_area") or ""))
            self.draw()

        def list_counties(self):
            pid = self.win.project_id()
            if not pid:
                return
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                names = earthengine.county_names(pid, self.state.currentText())
            except BaseException as e:  # noqa: BLE001  (init raises SystemExit)
                QtWidgets.QApplication.restoreOverrideCursor()
                QtWidgets.QMessageBox.warning(self, "Earth Engine", earthengine.explain(e))
                return
            QtWidgets.QApplication.restoreOverrideCursor()
            self.county.clear()
            self.county.addItems(names)

        def get_county(self):
            pid = self.win.project_id()
            if not pid or not self.county.currentText():
                if pid:
                    QtWidgets.QMessageBox.information(self, "County", "Press 'List counties' and pick one first.")
                return
            st, co, ext = self.state.currentText(), self.county.currentText(), self.extend.currentData()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                geom = earthengine.county_outline(pid, st, co, ext)
            except BaseException as e:  # noqa: BLE001
                QtWidgets.QApplication.restoreOverrideCursor()
                QtWidgets.QMessageBox.warning(self, "Earth Engine", earthengine.explain(e))
                return
            QtWidgets.QApplication.restoreOverrideCursor()
            out = self.win.workdir() / "study_area.geojson"
            out.parent.mkdir(parents=True, exist_ok=True)
            fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geom,
                  "properties": {"state": st, "county": co, "extended_to": ext or ""}}]}
            out.write_text(json.dumps(fc))
            self.win.user["area"] = {"state": st, "county": co, "extend": ext}
            self.win.user["study_area"] = self.win.rel(out)
            self.win.save_user()
            self.win.say(f"study area: {co}, {st}{' + ' + ext if ext else ''} -> {out}")
            self.refresh()

        def choose_file(self):
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Study outline", "",
                                                         "Vector files (*.shp *.gpkg *.geojson *.json *.kml);;All files (*)")
            if p:
                self.win.user["study_area"] = self.win.rel(Path(p))
                self.win.user.pop("area", None)
                self.win.save_user()
                self.refresh()

        def outline(self):
            p = self.win.path_of("study_area")
            if not p or not p.exists():
                return None
            try:
                import geopandas as gpd
                g = gpd.read_file(p)
                return g if g.crs is not None else None
            except Exception:  # noqa: BLE001
                return None

        def draw(self):
            self.fig.clear()
            ax = self.fig.add_axes([0.02, 0.02, 0.96, 0.9])
            ax.set_axis_off()
            g = self.outline()
            if g is None:
                ax.text(0.5, 0.5, "No study area yet", ha="center", va="center", color=INK2, transform=ax.transAxes)
                self.est.setText("")
                self.canvas.draw_idle()
                return
            utm = g.to_crs(4326).estimate_utm_crs()
            o = g.to_crs(utm)
            try:
                res, buf = self.f.read("resolution_m"), self.f.read("grid_buffer_m")
            except ValueError:
                res, buf = 90, 2000
            area = float(o.area.sum()) / 1e6
            act = float(o.buffer(buf).area.sum()) / 1e6
            o.buffer(buf).plot(ax=ax, color="#dbe9ff", edgecolor="none")
            o.plot(ax=ax, facecolor="none", edgecolor=ACCENT, linewidth=1.4)
            x0, y0, x1, y1 = o.buffer(buf).total_bounds
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=INK2, lw=0.6, ls="--")
            ax.set_aspect("equal")
            nx, ny = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
            ax.set_title(f"{area:,.0f} km² outline; model {nx} x {ny} cells of {res:g} m", fontsize=9, color=INK, loc="left")
            days = self.win.event_days()
            self.est.setText(badge("todo", f"About {act * 1e6 / res ** 2:,.0f} active cells. One river run of the "
                                            f"{days:g}-day event takes {fmt_minutes(estimate_min(act, res, days))} on a "
                                            f"16-core laptop (measured: Nashville at 90 m, 2.3 min)."))
            self.canvas.draw_idle()

    # ---------------------------------------------------------------- 3 Scenario
    class ScenarioPage(Page):
        def __init__(self, win):
            super().__init__(win)
            self.v.addWidget(title("Scenario", "A historical event is needed even for design floods: its gauge records "
                                               "give the shape of the flood waves, and the model is calibrated on it."))
            g = self.group("Historical event (for calibration)")
            gl = QtWidgets.QFormLayout(g)
            self.start = QtWidgets.QDateEdit()
            self.end = QtWidgets.QDateEdit()
            for w in (self.start, self.end):
                w.setCalendarPopup(True)
                w.setDisplayFormat("yyyy-MM-dd")
                w.setMaximumWidth(180)
                w.dateChanged.connect(self.save)
            gl.addRow("First day", self.start)
            gl.addRow("Last day", self.end)
            gl.addRow("", hint("Choose a flood with gauge records: a few days before the rain to a few days after the peak."))
            self.v.addWidget(g)
            k = self.group("Kinds of flooding")
            kl = QtWidgets.QVBoxLayout(k)
            self.k = {"fluvial": QtWidgets.QCheckBox("River flood: USGS gauge flows enter the rivers"),
                      "pluvial": QtWidgets.QCheckBox("Rain on the grid: NLDAS-2 rain falls on every cell"),
                      "combined": QtWidgets.QCheckBox("Both together for the event (rain plus the river inflow from outside)")}
            for c in self.k.values():
                c.toggled.connect(self.save)
                kl.addWidget(c)
            kl.addWidget(hint("For a T-year flood, the combined map is the larger depth of the T-year river and rain maps."))
            self.v.addWidget(k)
            t = self.group("Design floods (return periods)")
            tl = QtWidgets.QHBoxLayout(t)
            self.T = {}
            for T in RETURN_PERIODS:
                c = QtWidgets.QCheckBox(f"{T}-year")
                c.toggled.connect(self.save)
                self.T[T] = c
                tl.addWidget(c)
            self.T_other = QtWidgets.QLineEdit()
            self.T_other.setPlaceholderText("other, e.g. 20, 1000")
            self.T_other.setMaximumWidth(160)
            self.T_other.editingFinished.connect(self.save)
            tl.addWidget(self.T_other)
            tl.addStretch(1)
            self.v.addWidget(t)
            r = self.group("Design rain storm")
            rl = QtWidgets.QVBoxLayout(r)
            self.f = self.form("scenario")
            rl.addWidget(self.f)
            self.v.addWidget(r)
            self.v.addStretch(1)

        def refresh(self):
            u = self.win.user
            sc = u.get("scenario") or {}
            plan = self.win.plan()
            for w in (self.start, self.end, *self.k.values(), *self.T.values(), self.T_other):
                w.blockSignals(True)
            self.start.setDate(QtCore.QDate.fromString(sc.get("start", "2010-04-25"), "yyyy-MM-dd"))
            self.end.setDate(QtCore.QDate.fromString(sc.get("end", "2010-05-11"), "yyyy-MM-dd"))
            kinds = plan.get("kinds", [])
            for kk, c in self.k.items():
                c.setChecked(kk in kinds)
            Ts = plan.get("return_periods", [])
            for T, c in self.T.items():
                c.setChecked(T in Ts)
            self.T_other.setText(", ".join(f"{x:g}" for x in Ts if x not in self.T))
            for w in (self.start, self.end, *self.k.values(), *self.T.values(), self.T_other):
                w.blockSignals(False)
            self.f.load(u)

        def save(self, *_):
            u = self.win.user
            s, e = self.start.date().toString("yyyy-MM-dd"), self.end.date().toString("yyyy-MM-dd")
            if e <= s:
                self.win.say("scenario: the last day must come after the first day")
                return
            u["scenario"] = {"type": "event", "start": s, "end": e}
            try:
                other = [float(x) for x in self.T_other.text().replace(";", ",").split(",") if x.strip()]
            except ValueError:
                other = []
                self.win.say("scenario: other return periods must be numbers, e.g. 20, 1000")
            Ts = sorted({float(T) for T, c in self.T.items() if c.isChecked()} | {x for x in other if x > 1})
            u["plan"] = {"kinds": [k for k, c in self.k.items() if c.isChecked()],
                         "return_periods": [int(T) if T == int(T) else T for T in Ts]}
            self.win.save_user()

    # ---------------------------------------------------------------- 4 Data
    class DataPage(Page):
        ROWS = [("Study area and grid", "domain/grid.json", None, None),
                ("USGS gauges: flows, levels, annual peaks", "checks/gauge_report.txt", "checks/gauge_report.txt",
                 "checks/gauge_overview.png"),
                ("Elevation, land cover, rivers (Earth Engine)", "checks/raster_report.txt", "checks/raster_report.txt",
                 "checks/raster_overview.png"),
                ("Rain: NLDAS-2 hourly, rain frequency (Earth Engine)", "raw/rain_frequency.json", None, None),
                ("Flood frequency at the gauges (design floods)", "checks/frequency_report.txt",
                 "checks/frequency_report.txt", "checks/frequency.png")]

        def __init__(self, win):
            super().__init__(win)
            self.v.addWidget(title("Data", "Everything is downloaded from public sources (USGS Water Data, 3DEP, Annual "
                                           "NLCD, MERIT Hydro, NLDAS-2) and checked. Nothing has to be downloaded by hand."))
            row = QtWidgets.QHBoxLayout()
            self.b_go = QtWidgets.QPushButton("Download and check the data")
            self.b_go.setStyleSheet(f"QPushButton {{ background: {ACCENT}; color: white; padding: 6px 14px; font-weight: 600 }}")
            self.b_go.clicked.connect(self.go)
            self.refresh_box = QtWidgets.QCheckBox("Download again even if files exist")
            row.addWidget(self.b_go)
            row.addWidget(self.refresh_box)
            row.addStretch(1)
            self.v.addLayout(row)
            self.table = QtWidgets.QTableWidget(0, 4)
            self.table.setHorizontalHeaderLabels(["Data", "Check", "", ""])
            self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
            self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
            self.table.verticalHeader().setVisible(False)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
            self.v.addWidget(self.table)
            self.warn = QtWidgets.QLabel()
            self.warn.setWordWrap(True)
            self.warn.setTextFormat(QtCore.Qt.RichText)
            self.v.addWidget(self.warn)
            g = self.group("Data settings")
            gl = QtWidgets.QVBoxLayout(g)
            self.f = self.form("data")
            gl.addWidget(self.f)
            self.v.addWidget(g)
            self.v.addStretch(1)

        def refresh(self):
            self.f.load(self.win.user)
            wd = self.win.workdir()
            self.table.setRowCount(0)
            warns = []
            for label, marker, rep, fig in self.ROWS:
                r = self.table.rowCount()
                self.table.insertRow(r)
                self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(label))
                st = QtWidgets.QLabel()
                st.setTextFormat(QtCore.Qt.RichText)
                if wd is None or not (wd / marker).exists():
                    st.setText(badge("todo", "not downloaded yet"))
                else:
                    res = report_result(wd / rep) if rep else None
                    if res:
                        txt, nf, nw = res
                        st.setText(badge("fail" if nf else "warn" if nw else "done", txt))
                        warns += [(label, w) for w in report_warnings(wd / rep, 6)]
                    elif marker.endswith("grid.json"):
                        gj = json.loads((wd / marker).read_text())
                        st.setText(badge("done", f"{gj['nx']} x {gj['ny']} cells of {gj['resolution_m']:g} m, "
                                                 f"outline {gj['outline_area_km2']:,.0f} km² ({gj['crs']})"))
                    else:
                        st.setText(badge("done", "downloaded"))
                self.table.setCellWidget(r, 1, st)
                for col, rel, txt in ((2, rep, "Report"), (3, fig, "Figure")):
                    if rel and wd is not None and (wd / rel).exists():
                        b = QtWidgets.QPushButton(txt)
                        b.clicked.connect(lambda _=None, p=wd / rel: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p))))
                        self.table.setCellWidget(r, col, b)
            self.table.resizeRowsToContents()
            self.table.setFixedHeight(self.table.horizontalHeader().height() + 4 +
                                      sum(self.table.rowHeight(i) for i in range(self.table.rowCount())))
            if warns:
                self.warn.setText("<b>Points to look at</b> (from the check reports):<ul style='margin-left:-20px'>" +
                                  "".join(f"<li><i>{lab}</i>: {w[5:]}</li>" for lab, w in warns[:12]) + "</ul>")
            else:
                self.warn.setText("")

        def go(self):
            if not self.win.ready_for("data"):
                return
            cfg, plan = str(self.win.cfg_path), self.win.plan()
            extra = ["--refresh"] if self.refresh_box.isChecked() else []
            jobs = [("Gauges, elevation, land cover and rivers", ["prepare", cfg] + extra)]
            if set(plan.get("kinds", [])) & {"pluvial", "combined"}:
                jobs.append(("Rain (NLDAS-2) and rain frequency", ["rain", cfg] + extra))
            if plan.get("return_periods") and "fluvial" in plan.get("kinds", []):
                jobs.append(("Flood frequency at the gauges", ["frequency", cfg]))
            self.win.run_jobs(jobs)

    # ---------------------------------------------------------------- 5 Model
    class ModelPage(Page):
        def __init__(self, win):
            super().__init__(win)
            self.v.addWidget(title("Model", "LISFLOOD-FP with subgrid river channels. These settings apply when a scenario "
                                            "is built (Run step). The channel roughness and depth come from the calibration."))
            g = self.group("Settings")
            gl = QtWidgets.QVBoxLayout(g)
            self.f = self.form("model")
            gl.addWidget(self.f)
            self.v.addWidget(g)
            b = self.group("Models built so far (input checks)")
            bl = QtWidgets.QVBoxLayout(b)
            self.built = QtWidgets.QLabel()
            self.built.setTextFormat(QtCore.Qt.RichText)
            self.built.setWordWrap(True)
            bl.addWidget(self.built)
            self.v.addWidget(b)
            self.v.addStretch(1)

        def refresh(self):
            self.f.load(self.win.user)
            wd = self.win.workdir()
            rows = []
            if wd is not None:
                found = []
                for rep in (wd / "checks").glob("model_report*.txt"):
                    tag = rep.stem.replace("model_report", "").strip("_") or "event"
                    T, kind = (tag.split("_") + ["fluvial"])[:2] if tag.startswith("T") else ("event", tag if tag != "event" else "fluvial")
                    years = float(T[1:]) if T.startswith("T") else 0.0
                    found.append((years, cfgmod.KINDS.index(kind) if kind in cfgmod.KINDS else 9, T, kind, rep))
                for years, _, T, kind, rep in sorted(found):
                    res = report_result(rep)
                    if res:
                        name = "Event" if T == "event" else f"{years:g}-year"
                        rows.append(badge("fail" if res[1] else "warn" if res[2] else "done",
                                          f"<b>{name}, {KIND_LABEL.get(kind, kind).lower()}</b>: {res[0]}"))
            self.built.setText("<br>".join(rows) if rows else "None yet.")

    # ---------------------------------------------------------------- 6 Calibration
    class CalibrationPage(Page):
        def __init__(self, win):
            super().__init__(win)
            self.v.addWidget(title("Calibration", "The river channels are tuned so the event's highest water levels match "
                                                  "the USGS peak levels; the rain losses so the rain-fed creeks carry the "
                                                  "gauged flows. Each value tried is one model run."))
            g = self.group("Values to try")
            gl = QtWidgets.QVBoxLayout(g)
            self.f = self.form("calibration")
            gl.addWidget(self.f)
            self.est = QtWidgets.QLabel()
            self.est.setWordWrap(True)
            gl.addWidget(self.est)
            self.v.addWidget(g)
            self.f.changed.connect(lambda _: self.estimate())

            c = self.group("River channels")
            cl = QtWidgets.QVBoxLayout(c)
            row = QtWidgets.QHBoxLayout()
            self.b_riv = QtWidgets.QPushButton("Run the river calibration")
            self.b_riv.clicked.connect(self.run_river)
            self.b_use = QtWidgets.QPushButton("Use the best values")
            self.b_use.clicked.connect(self.use_river)
            row.addWidget(self.b_riv)
            row.addWidget(self.b_use)
            row.addStretch(1)
            cl.addLayout(row)
            self.riv = QtWidgets.QLabel()
            self.riv.setWordWrap(True)
            self.riv.setTextFormat(QtCore.Qt.RichText)
            cl.addWidget(self.riv)
            self.img = QtWidgets.QLabel()
            self.img.setAlignment(QtCore.Qt.AlignLeft)
            cl.addWidget(self.img)
            self.v.addWidget(c)

            r = self.group("Rain infiltration (needs the rain and combined kinds)")
            rl = QtWidgets.QVBoxLayout(r)
            row2 = QtWidgets.QHBoxLayout()
            self.b_inf = QtWidgets.QPushButton("Run the rain calibration")
            self.b_inf.clicked.connect(self.run_rain)
            self.b_use2 = QtWidgets.QPushButton("Use the best value")
            self.b_use2.clicked.connect(self.use_rain)
            row2.addWidget(self.b_inf)
            row2.addWidget(self.b_use2)
            row2.addStretch(1)
            rl.addLayout(row2)
            self.inf = QtWidgets.QLabel()
            self.inf.setWordWrap(True)
            self.inf.setTextFormat(QtCore.Qt.RichText)
            rl.addWidget(self.inf)
            self.v.addWidget(r)
            self.v.addStretch(1)

        def best(self, name):
            wd = self.win.workdir()
            p = wd / "checks" / name if wd else None
            return json.loads(p.read_text()) if p and p.exists() else None

        def estimate(self):
            try:
                nd = len(self.f.read("calibration.channel_depth_factor")) * len(self.f.read("calibration.channel_manning_n"))
                ni = len(self.f.read("calibration.infiltration_factor"))
                w = self.f.read("calibration_workers")
            except ValueError as e:
                self.est.setText(badge("fail", str(e)))
                return
            one = self.win.run_minutes()
            txt = f"River calibration: {nd} runs; rain calibration: {ni} runs."
            if one:
                txt += (f" At {fmt_minutes(one)} per run, {w} at a time: river {fmt_minutes(one * nd / w)}, "
                        f"rain {fmt_minutes(one * ni / w)} (several runs at once share the cores, so somewhat longer).")
            self.est.setText(badge("todo", txt))

        def refresh(self):
            u = self.win.user
            self.f.load(u)
            self.estimate()
            b = self.best("calibration_best.json")
            cur_d, cur_n = params.value(u, "channel_depth_factor"), params.value(u, "channel_manning_n")
            if b:
                used = abs(b["channel_depth_factor"] - cur_d) < 1e-9 and abs(b["channel_manning_n"] - cur_n) < 1e-9
                self.riv.setText(badge("done" if used else "warn",
                                       f"Best: depth factor <b>{b['channel_depth_factor']:g}</b>, Manning's n "
                                       f"<b>{b['channel_manning_n']:g}</b>: mean peak-level error {b['mae_m']:.2f} m at "
                                       f"{len(b.get('gauges', []))} gauges. " +
                                       ("In use." if used else f"The model now uses {cur_d:g} and {cur_n:g}.")))
                self.b_use.setEnabled(not used)
                png = self.win.workdir() / "checks" / "calibration.png"
                if png.exists():
                    pm = QtGui.QPixmap(str(png))
                    dpr = self.devicePixelRatioF()                   # sharp on scaled (high-DPI) screens
                    pm = pm.scaledToWidth(int(min(900 * dpr, pm.width())), QtCore.Qt.SmoothTransformation)
                    pm.setDevicePixelRatio(dpr)
                    self.img.setPixmap(pm)
            else:
                self.riv.setText(badge("todo", "Not run yet. Needs the data step."))
                self.b_use.setEnabled(False)
                self.img.clear()
            bi = self.best("calibration_infiltration_best.json")
            cur_i = params.value(u, "pluvial.infiltration_factor")
            if bi:
                used = abs(bi["infiltration_factor"] - cur_i) < 1e-9
                self.inf.setText(badge("done" if used else "warn", f"Best infiltration factor <b>{bi['infiltration_factor']:g}</b> "
                                                                   f"(score {bi['score']:.3f}). " +
                                       ("In use." if used else f"The model now uses {cur_i:g}.")))
                self.b_use2.setEnabled(not used)
            else:
                self.inf.setText(badge("todo", "Not run yet."))
                self.b_use2.setEnabled(False)

        def run_river(self):
            if self.win.ready_for("calibration"):
                self.win.run_jobs([("River calibration: build the runs, run them, score them",
                                    ["calibrate", str(self.win.cfg_path), "--run"])])

        def run_rain(self):
            if self.win.ready_for("calibration"):
                cfg = str(self.win.cfg_path)
                self.win.run_jobs([("Build the combined event model", ["model", cfg, "--kind", "combined"]),
                                   ("Rain calibration: run and score", ["calibrate", cfg, "--kind", "combined", "--run"])])

        def use_river(self):
            b = self.best("calibration_best.json")
            if b:
                self.win.user["channel_depth_factor"] = b["channel_depth_factor"]
                self.win.user["channel_manning_n"] = b["channel_manning_n"]
                self.win.save_user()
                self.win.say("calibration: best channel values in use; scenarios built before now need running again")
                self.win.update_steps()
                self.refresh()

        def use_rain(self):
            b = self.best("calibration_infiltration_best.json")
            if b:
                params.put(self.win.user, "pluvial.infiltration_factor", b["infiltration_factor"])
                self.win.save_user()
                self.win.update_steps()
                self.refresh()

    # ---------------------------------------------------------------- 7 Run
    class RunsPage(Page):
        def __init__(self, win):
            super().__init__(win)
            self.v.addWidget(title("Run", "Tick the scenarios to make and press Run. Each one is built (input files and "
                                          "checks), run with LISFLOOD-FP, checked against the gauges and exported as maps."))
            row = QtWidgets.QHBoxLayout()
            self.b_run = QtWidgets.QPushButton("Run the ticked scenarios")
            self.b_run.setStyleSheet(f"QPushButton {{ background: {ACCENT}; color: white; padding: 6px 14px; font-weight: 600 }}")
            self.b_run.clicked.connect(self.go)
            b_none = QtWidgets.QPushButton("Tick the missing ones")
            b_none.clicked.connect(self.tick_missing)
            row.addWidget(self.b_run)
            row.addWidget(b_none)
            row.addStretch(1)
            self.v.addLayout(row)
            self.table = QtWidgets.QTableWidget(0, 4)
            self.table.setHorizontalHeaderLabels(["Scenario", "Kind", "State", "Estimated run time"])
            self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
            self.table.verticalHeader().setVisible(False)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.setMinimumHeight(360)
            self.v.addWidget(self.table)
            self.v.addWidget(hint("A T-year combined map is made from the T-year river and rain runs once both exist. "
                                  "Scenarios made before the last change of the settings or calibration are not re-run "
                                  "unless ticked."))
            self.v.addStretch(1)

        def wanted(self):
            plan = self.win.plan()
            kinds = plan.get("kinds", [])
            rows = [(None, k) for k in ("fluvial", "pluvial", "combined") if k in kinds]
            for T in plan.get("return_periods", []):
                rows += [(float(T), k) for k in ("fluvial", "pluvial") if k in kinds]
            return rows

        def refresh(self):
            done = self.win.finished()
            self.table.setRowCount(0)
            ev_days = self.win.event_days()
            one = self.win.run_minutes()
            pl = params.value(self.win.user, "pluvial.storm_duration_h") + params.value(self.win.user, "pluvial.recession_h")
            for T, k in self.wanted():
                name = cfgmod.scenario_name(T, k)
                r = self.table.rowCount()
                self.table.insertRow(r)
                it = QtWidgets.QTableWidgetItem(f"{T:g}-year flood" if T else "Event " + "{start} to {end}".format(
                    **(self.win.user.get("scenario") or {"start": "?", "end": "?"})))
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Unchecked)
                it.setData(QtCore.Qt.UserRole, (T, k))
                self.table.setItem(r, 0, it)
                self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(KIND_LABEL[k]))
                st = QtWidgets.QLabel()
                st.setTextFormat(QtCore.Qt.RichText)
                if name in done:
                    a = done[name]
                    st.setText(badge("done", f"finished{'' if a != a else f': {a:,.0f} km² deeper than 0.1 m'}"))
                else:
                    st.setText(badge("todo", "not run"))
                self.table.setCellWidget(r, 2, st)
                m = one * ((pl / 24) / ev_days if (k == "pluvial" and T) else 1) if one else None
                self.table.setItem(r, 3, QtWidgets.QTableWidgetItem(fmt_minutes(m) if m else "?"))
            self.table.resizeColumnsToContents()

        def tick_missing(self):
            done = self.win.finished()
            for r in range(self.table.rowCount()):
                it = self.table.item(r, 0)
                T, k = it.data(QtCore.Qt.UserRole)
                it.setCheckState(QtCore.Qt.Unchecked if cfgmod.scenario_name(T, k) in done else QtCore.Qt.Checked)

        def go(self):
            if not self.win.ready_for("runs"):
                return
            cfg = str(self.win.cfg_path)
            ticked = [self.table.item(r, 0).data(QtCore.Qt.UserRole) for r in range(self.table.rowCount())
                      if self.table.item(r, 0).checkState() == QtCore.Qt.Checked]
            if not ticked:
                QtWidgets.QMessageBox.information(self, "Run", "Tick at least one scenario.")
                return
            jobs, design = [], {}
            for T, k in ticked:
                if T is None:
                    lab = f"event, {KIND_LABEL[k].lower()}"
                    jobs += [(f"Build the {lab}", ["model", cfg, "--kind", k]),
                             (f"Run the {lab}", ["run", cfg, "--kind", k, "--results"])]
                else:
                    design.setdefault(T, []).append(k)
            for T, kinds in sorted(design.items()):
                jobs.append((f"{T:g}-year flood: {', '.join(KIND_LABEL[k].lower() for k in kinds)}",
                             ["design", cfg, "--return-period", f"{T:g}", "--kinds", ",".join(kinds)]))
            jobs.append(("Export the maps", ["maps", cfg]))
            self.win.run_jobs(jobs)

    # ---------------------------------------------------------------- 8 Maps (the viewer)
    class MapsPage(QtWidgets.QWidget):
        def __init__(self, win):
            super().__init__()
            self.win = win
            self.case = None
            self.cache = {}
            self.frames = (None, None)
            self.hill = None
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.step)
            body = QtWidgets.QHBoxLayout(self)
            body.setContentsMargins(12, 12, 12, 12)
            left = QtWidgets.QVBoxLayout()
            left.addWidget(QtWidgets.QLabel("<b>Finished scenarios</b>"))
            self.tree = QtWidgets.QTreeWidget()
            self.tree.setHeaderLabels(["Scenario", "Flooded km²"])
            self.tree.setColumnWidth(0, 235)
            self.tree.setToolTip("Flooded: area deeper than 0.1 m at the highest water")
            self.tree.itemSelectionChanged.connect(self.select)
            left.addWidget(self.tree, 1)
            s = QtWidgets.QGroupBox("Save the selected scenario")
            sl = QtWidgets.QVBoxLayout(s)
            self.fmt = QtWidgets.QComboBox()
            for label, _ in FORMATS:
                self.fmt.addItem(label)
            sl.addWidget(self.fmt)
            b_save = QtWidgets.QPushButton("Save as…")
            b_save.clicked.connect(self.save)
            sl.addWidget(b_save)
            b_all = QtWidgets.QPushButton("Export all scenarios to maps/")
            b_all.clicked.connect(self.export_all)
            sl.addWidget(b_all)
            left.addWidget(s)
            lw = QtWidgets.QWidget()
            lw.setLayout(left)
            lw.setMinimumWidth(345)
            lw.setMaximumWidth(400)
            body.addWidget(lw)
            right = QtWidgets.QVBoxLayout()
            self.fig = Figure(figsize=(9, 8), facecolor=SURF)
            self.canvas = FigureCanvasQTAgg(self.fig)
            right.addWidget(self.canvas, 1)
            ctl = QtWidgets.QHBoxLayout()
            self.r_max = QtWidgets.QRadioButton("Highest depth")
            self.r_time = QtWidgets.QRadioButton("Through time")
            self.r_max.setChecked(True)
            self.r_max.toggled.connect(self.redraw)
            self.zoom = QtWidgets.QCheckBox("Zoom to the most flooded square")
            self.zoom.toggled.connect(self.redraw)
            self.play = QtWidgets.QPushButton("Play")
            self.play.clicked.connect(self.toggle_play)
            self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.slider.valueChanged.connect(self.show_frame)
            self.when = QtWidgets.QLabel("")
            self.when.setMinimumWidth(190)
            for w in (self.r_max, self.r_time, self.zoom, self.play):
                ctl.addWidget(w)
            ctl.addWidget(self.slider, 1)
            ctl.addWidget(self.when)
            right.addLayout(ctl)
            self.info = QtWidgets.QLabel("")
            self.info.setWordWrap(True)
            right.addWidget(self.info)
            body.addLayout(right, 1)
            self.set_time_controls(False)

        def refresh(self):
            from .api import Case
            try:
                self.case = Case(self.win.cfg_path, log=self.win.say) if self.win.cfg_path else None
            except BaseException as e:  # noqa: BLE001
                self.case = None
                self.info.setText(f"Cannot read the case yet: {e}")
            self.cache.clear()
            self.hill = None
            self.tree.clear()
            if not self.case:
                return
            S = self.case.scenarios()
            groups = {}
            sc = self.case.cfg["scenario"]
            for r in S.sort_values(["return_period", "kind"], na_position="first").itertuples():
                T = r.return_period if r.return_period == r.return_period else None
                key = "Event " + f"{sc['start']} to {sc['end']}" if T is None else f"{T:g}-year"
                if key not in groups:
                    groups[key] = QtWidgets.QTreeWidgetItem(self.tree, [key, ""])
                    groups[key].setExpanded(True)
                area = getattr(r, "flooded_km2", np.nan)
                it = QtWidgets.QTreeWidgetItem(groups[key], [KIND_LABEL[r.kind], "" if area != area else f"{area:,.0f}"])
                it.setData(0, QtCore.Qt.UserRole, r.scenario)
            if not len(S):
                self.info.setText("No finished scenario yet: see the Run step.")

        def current(self):
            it = self.tree.currentItem()
            return it.data(0, QtCore.Qt.UserRole) if it else None

        def select_scenario(self, scen):
            it = self.tree.findItems(KIND_LABEL[scen.rsplit("_", 1)[1]], QtCore.Qt.MatchExactly | QtCore.Qt.MatchRecursive)
            for i in it:
                if i.data(0, QtCore.Qt.UserRole) == scen:
                    self.tree.setCurrentItem(i)
                    return

        def select(self):
            scen = self.current()
            if not scen:
                return
            self.timer.stop()
            self.play.setText("Play")
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                if scen not in self.cache:
                    fd, info = self.case.depth_max(scen)
                    t, fr = self.case.frames(scen)
                    self.cache = {k: v for k, v in list(self.cache.items())[-3:]}
                    self.cache[scen] = (fd, info, t, fr)
                fd, info, t, fr = self.cache[scen]
                if self.hill is None:
                    dem = info.get("dem")
                    if dem is None:
                        dem = self.case.depth_max(cfgmod.scenario_name(None, "fluvial"))[1]["dem"]
                    self.hill = _hillshade(dem, np.isfinite(dem), info["grid"]["resolution_m"])
                    self.zoom_box = _zoom_box(np.nan_to_num(fd), np.isfinite(fd), info["grid"]["resolution_m"],
                                              info["grid"]["x_min"], info["grid"]["y_max"],
                                              max(15.0, round(min(fd.shape) * info["grid"]["resolution_m"] / 3000)))
                self.frames = (t, fr)
                has_t = t is not None and len(t) > 1
                self.set_time_controls(has_t)
                if has_t:
                    self.slider.setRange(0, len(t) - 1)
                    self.slider.setValue(int(np.argmax([np.nansum(f > 0.1) for f in fr])))
                g = info["grid"]
                cell = g["resolution_m"] ** 2 / 1e6
                w = np.nan_to_num(fd) > 0.1
                txt = (f"{scen}: {w.sum() * cell:,.1f} km² deeper than 0.1 m, deepest {np.nanmax(fd):.1f} m; "
                       f"grid {g['nx']} x {g['ny']} cells of {g['resolution_m']:g} m ({g['crs']}).")
                if "source" in info:
                    s = info["source"]
                    txt += (f" Larger of the river flood and the rain-only depth: rain deeper on {(w & (s == 2)).sum() * cell:,.0f} km², "
                            f"river on {(w & (s == 1)).sum() * cell:,.0f} km² (not a joint probability; no time series).")
                rm = (info.get("meta") or {}).get("rain") or {}
                if rm:
                    txt += f" Rain {rm.get('total_mm', 0):.0f} mm, largest hour {rm.get('max_mm_h', 0):.0f} mm."
                self.info.setText(txt)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self.redraw()

        def set_time_controls(self, on):
            for w in (self.r_time, self.play, self.slider):
                w.setEnabled(on)
            if not on:
                self.r_max.setChecked(True)
                self.when.setText("")

        def redraw(self):
            scen = self.current()
            if not scen or scen not in self.cache:
                return
            fd, info, t, fr = self.cache[scen]
            g = info["grid"]
            dx, x0, y0 = g["resolution_m"], g["x_min"], g["y_max"]
            ny, nx = fd.shape
            ext = [x0 / 1000, (x0 + nx * dx) / 1000, (y0 - ny * dx) / 1000, y0 / 1000]
            self.fig.clear()
            ax = self.fig.add_axes([0.08, 0.17, 0.9, 0.77])
            ax.set_facecolor(SURF)
            ax.imshow(self.hill, extent=ext, interpolation="nearest")
            cmap, norm = ListedColormap(DEPTH_COLORS), BoundaryNorm(DEPTH_BOUNDS, len(DEPTH_COLORS))
            d = self.frame_data() if self.r_time.isChecked() else fd
            self.im = ax.imshow(np.where(np.nan_to_num(d) > 0.1, d, np.nan), extent=ext, interpolation="nearest",
                                cmap=cmap, norm=norm)
            if self.zoom.isChecked():
                b = self.zoom_box
                ax.set_xlim(b[0], b[1]); ax.set_ylim(b[2], b[3])
            ax.set_aspect("equal")
            ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
            ax.tick_params(labelsize=8)
            what = "depth now" if self.r_time.isChecked() else "highest depth"
            ax.set_title(f"{scen}: {what}", loc="left", fontweight="bold", fontsize=10, color=INK)
            cax = self.fig.add_axes([0.08, 0.05, 0.45, 0.018])
            cb = self.fig.colorbar(self.im, cax=cax, orientation="horizontal", ticks=DEPTH_BOUNDS[:-1])
            cb.set_label("Depth above the ground (above the bank on river cells), m", fontsize=8)
            cb.ax.xaxis.set_label_position("top")
            cb.outline.set_visible(False)
            self.canvas.draw_idle()

        def frame_data(self):
            t, fr = self.frames
            return fr[self.slider.value()].astype(float)

        def show_frame(self, i):
            t, fr = self.frames
            if t is None:
                return
            info = self.cache[self.current()][1]
            import pandas as pd
            t0 = pd.Timestamp(info["t0_utc"])
            design = self.current().startswith("T")
            self.when.setText(f"hour {t[i] / 3600:.1f}" if design else f"{(t0 + pd.Timedelta(seconds=float(t[i]))):%d %b %Y %H:%M} UTC")
            if self.r_time.isChecked():
                d = fr[i].astype(float)
                self.im.set_data(np.where(d > 0.1, d, np.nan))
                self.canvas.draw_idle()

        def toggle_play(self):
            if self.timer.isActive():
                self.timer.stop()
                self.play.setText("Play")
            else:
                self.r_time.setChecked(True)
                self.timer.start(150)
                self.play.setText("Pause")

        def step(self):
            n = self.slider.maximum()
            self.slider.setValue(0 if self.slider.value() >= n else self.slider.value() + 1)

        def save(self):
            scen = self.current()
            if not scen:
                QtWidgets.QMessageBox.information(self, "Save", "Select a scenario first.")
                return
            label, ext = FORMATS[self.fmt.currentIndex()]
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save", str(Path.home() / f"{scen}{ext}"), label)
            if not p:
                return
            try:
                out = self.case.save(scen, p, ext)
                self.win.say(f"saved {scen} -> {out}")
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Cannot save", str(e))

        def export_all(self):
            if self.win.cfg_path:
                self.win.run_jobs([("Export the maps", ["maps", str(self.win.cfg_path)])])

    # ================================================================ main window
    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Floodwright")
            self.resize(1440, 940)
            self.settings = QtCore.QSettings("floodwright", "floodwright")
            self.cfg_path, self.user, self.ee_ok = None, {}, None
            self.proc, self.jobs, self.job_i, self.job_t0, self.job_done, self.raw = None, [], 0, 0, None, False
            self._finished = None

            root = QtWidgets.QWidget()
            self.setCentralWidget(root)
            outer = QtWidgets.QVBoxLayout(root)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.setSpacing(0)
            top = QtWidgets.QWidget()
            top.setStyleSheet("background: #f6f5f2; border-bottom: 1px solid #e3e1dc")
            tl = QtWidgets.QHBoxLayout(top)
            tl.setContentsMargins(16, 8, 16, 8)
            logo = QtWidgets.QLabel("Floodwright")
            logo.setStyleSheet(f"font-size: 15pt; font-weight: 700; color: {ACCENT}; border: none")
            self.case_label = QtWidgets.QLabel("No case open")
            self.case_label.setStyleSheet(f"color: {INK}; border: none; font-weight: 600")
            b_new = QtWidgets.QPushButton("New case…")
            b_new.clicked.connect(self.new_case)
            b_open = QtWidgets.QPushButton("Open case…")
            b_open.clicked.connect(self.open_dialog)
            tl.addWidget(logo)
            tl.addSpacing(18)
            tl.addWidget(self.case_label, 1)
            tl.addWidget(b_new)
            tl.addWidget(b_open)
            outer.addWidget(top)

            split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            outer.addWidget(split, 1)
            mid = QtWidgets.QWidget()
            ml = QtWidgets.QHBoxLayout(mid)
            ml.setContentsMargins(0, 0, 0, 0)
            ml.setSpacing(0)
            self.nav = QtWidgets.QListWidget()
            self.nav.setFixedWidth(230)
            self.nav.setStyleSheet(
                "QListWidget { background: #f6f5f2; border: none; border-right: 1px solid #e3e1dc; font-size: 10.5pt; "
                "padding-top: 8px } QListWidget::item { padding: 9px 12px } "
                f"QListWidget::item:selected {{ background: #e7efff; color: {INK}; border-left: 3px solid {ACCENT} }}")
            ml.addWidget(self.nav)
            self.stack = QtWidgets.QStackedWidget()
            ml.addWidget(self.stack, 1)
            self.pages = {"ee": EEPage(self), "area": AreaPage(self), "scenario": ScenarioPage(self),
                          "data": DataPage(self), "model": ModelPage(self), "calibration": CalibrationPage(self),
                          "runs": RunsPage(self), "maps": MapsPage(self)}
            for i, (key, label) in enumerate(STEPS):
                self.nav.addItem(QtWidgets.QListWidgetItem(f"{i + 1}  {label}"))
                self.stack.addWidget(self.pages[key])
            self.nav.currentRowChanged.connect(self.go)
            split.addWidget(mid)

            bottom = QtWidgets.QWidget()
            bl = QtWidgets.QVBoxLayout(bottom)
            bl.setContentsMargins(12, 6, 12, 6)
            pr = QtWidgets.QHBoxLayout()
            self.job_label = QtWidgets.QLabel("Ready.")
            self.job_label.setStyleSheet(f"color: {INK}; font-weight: 600")
            self.bar = QtWidgets.QProgressBar()
            self.bar.setFixedWidth(380)
            self.bar.setTextVisible(True)
            self.bar.setAlignment(QtCore.Qt.AlignCenter)
            self.bar.setVisible(False)
            self.b_cancel = QtWidgets.QPushButton("Stop")
            self.b_cancel.setVisible(False)
            self.b_cancel.clicked.connect(self.cancel)
            pr.addWidget(self.job_label, 1)
            pr.addWidget(self.bar)
            pr.addWidget(self.b_cancel)
            bl.addLayout(pr)
            self.logbox = QtWidgets.QPlainTextEdit()
            self.logbox.setReadOnly(True)
            self.logbox.setMaximumBlockCount(5000)
            self.logbox.setStyleSheet("font-family: Consolas, monospace; font-size: 8.5pt")
            bl.addWidget(self.logbox)
            split.addWidget(bottom)
            split.setSizes([760, 170])
            self.poll = QtCore.QTimer(self)
            self.poll.timeout.connect(self.progress)
            self.nav.setCurrentRow(0)

        # ------------------------------------------------------------ case files
        def workdir(self):
            if not self.cfg_path:
                return None
            return (self.cfg_path.parent / self.user.get("workdir", ".")).resolve()

        def path_of(self, key):
            v = self.user.get(key)
            return (self.cfg_path.parent / v).resolve() if (v and self.cfg_path) else None

        def rel(self, p):
            p = Path(p).resolve()
            try:
                return os.path.relpath(p, self.cfg_path.parent).replace("\\", "/")
            except ValueError:
                return str(p)

        def save_user(self):
            if self.cfg_path:
                params.write_user(self.cfg_path, self.user)
                self._finished = None
                self.update_steps()

        def set_param(self, form, key):
            try:
                v = form.read(key)
            except ValueError as e:
                self.say(f"setting not saved: {e}")
                return
            if key in ("lisflood_exe", "reference_dem", "reference_daily_dir") and v:
                v = self.rel(v)
            if v is None:
                params.drop(self.user, key)
            else:
                params.put(self.user, key, v)
            self.save_user()
            self.statusBar().showMessage(f"Saved: {params.BY_KEY[key]['label']} = {v}", 4000)
            if key in ("calibration_workers",) or key.startswith("calibration."):
                self.pages["calibration"].estimate()

        def open_dialog(self):
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a case", "", "Case configuration (*.json)")
            if p:
                self.open_case(p)

        def open_case(self, path):
            self.cfg_path = Path(path).resolve()
            try:
                self.user = params.read_user(self.cfg_path)
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Cannot open the case", str(e))
                self.cfg_path, self.user = None, {}
                return
            if not self.user.get("ee_project") and self.settings.value("ee_project"):
                self.user["ee_project"] = self.settings.value("ee_project")
            elif self.user.get("ee_project"):
                self.settings.setValue("ee_project", self.user["ee_project"])
            self.settings.setValue("last_case", str(self.cfg_path))
            self.case_label.setText(f"{self.user.get('name', self.cfg_path.stem)}    —    {self.cfg_path}")
            self._finished = None
            self.say(f"opened {self.cfg_path}")
            self.update_steps()
            self.go(self.nav.currentRow())

        def new_case(self):
            d = QtWidgets.QDialog(self)
            d.setWindowTitle("New case")
            fl = QtWidgets.QFormLayout(d)
            name = QtWidgets.QLineEdit()
            name.setPlaceholderText("e.g. memphis_2011 (letters, digits, _)")
            folder = QtWidgets.QLineEdit(self.settings.value("cases_dir", str(Path.home() / "floodwright_cases")))
            b = QtWidgets.QPushButton("Choose…")
            b.clicked.connect(lambda: folder.setText(QtWidgets.QFileDialog.getExistingDirectory(d, "Cases folder") or folder.text()))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(folder, 1)
            row.addWidget(b)
            fl.addRow("Name", name)
            fl.addRow("Folder for cases", row)
            fl.addRow(hint("The case gets its own folder there, holding its settings (name.json) and everything it downloads "
                           "and makes. Expect a few GB per case."))
            bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
            bb.accepted.connect(d.accept)
            bb.rejected.connect(d.reject)
            fl.addRow(bb)
            if d.exec() != QtWidgets.QDialog.Accepted:
                return
            n = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name.text().strip()).strip("_")
            if not n:
                return
            base = Path(folder.text()) / n
            cfgp = base / f"{n}.json"
            if cfgp.exists():
                QtWidgets.QMessageBox.information(self, "New case", f"{cfgp} exists already; it is opened instead.")
            else:
                base.mkdir(parents=True, exist_ok=True)
                user = {"name": n, "study_area": "study_area.geojson", "workdir": ".",
                        "scenario": {"type": "event", "start": "2010-05-01", "end": "2010-05-10"},
                        "plan": {"kinds": ["fluvial"], "return_periods": [100]}}
                if self.settings.value("ee_project"):
                    user["ee_project"] = self.settings.value("ee_project")
                params.write_user(cfgp, user)
            self.settings.setValue("cases_dir", folder.text())
            self.open_case(cfgp)
            self.nav.setCurrentRow(1 if self.ee_ok else 0)

        # ------------------------------------------------------------ state of the steps
        def project_id(self):
            pid = (self.user.get("ee_project") or self.settings.value("ee_project") or "").strip()
            if not pid:
                QtWidgets.QMessageBox.information(self, "Earth Engine", "Enter the Cloud project ID in step 1 first.")
                self.nav.setCurrentRow(0)
            return pid

        def event_days(self):
            sc = self.user.get("scenario") or {}
            try:
                import datetime as dt
                a, b = dt.date.fromisoformat(sc["start"]), dt.date.fromisoformat(sc["end"])
                return max(1.0, float((b - a).days))
            except Exception:  # noqa: BLE001
                return 10.0

        def run_minutes(self):
            """Estimated minutes of one river run of the event, from the active area once the grid is made."""
            wd = self.workdir()
            res = params.value(self.user, "resolution_m")
            area = None
            if wd and (wd / "checks" / "raster_report.txt").exists():
                import re
                m = re.search(r"= ([\d,]+) km2", (wd / "checks" / "raster_report.txt").read_text(errors="replace"))
                area = float(m.group(1).replace(",", "")) if m else None
            if area is None and wd and (wd / "domain" / "grid.json").exists():
                area = json.loads((wd / "domain" / "grid.json").read_text())["outline_area_km2"] * 1.15
            return estimate_min(area, res, self.event_days()) if area else None

        def plan(self):
            """{"kinds": [...], "return_periods": [...]}: the case's plan, or what it has made so far, or a start."""
            if self.user.get("plan"):
                return self.user["plan"]
            kinds, Ts = set(), set()
            for name in self.finished():
                tag, kind = name.rsplit("_", 1)
                kinds.add(kind)
                if tag.startswith("T"):
                    Ts.add(float(tag[1:]))
            if not kinds:
                return {"kinds": ["fluvial"], "return_periods": [100]}
            return {"kinds": [k for k in cfgmod.KINDS if k in kinds],
                    "return_periods": [int(T) if T == int(T) else T for T in sorted(Ts)]}

        def finished(self):
            """{scenario: flooded km2 (or NaN)} of the finished scenarios."""
            if self._finished is None:
                self._finished = {}
                wd = self.workdir()
                if wd is not None and self.user.get("scenario"):
                    for folder in wd.glob("model*"):
                        if (folder / "results" / f"{self.user.get('name')}.mxe").exists():
                            mf = folder.name[len("model"):].strip("_")
                            T = next((float(p[1:]) for p in mf.split("_") if p.startswith("T")), None)
                            kind = next((p for p in mf.split("_") if p in cfgmod.KINDS), "fluvial")
                            self._finished[cfgmod.scenario_name(T, kind)] = np.nan
                    idx = wd / "maps" / "index.csv"
                    if idx.exists():
                        import pandas as pd
                        I = pd.read_csv(idx)
                        col = next((c for c in ("flooded_km2", "flooded_km2_all") if c in I), None)
                        for r in I.itertuples():
                            if col and r.scenario in self._finished:
                                self._finished[r.scenario] = float(getattr(r, col))
            return self._finished

        def step_state(self, key):
            wd = self.workdir()
            if key == "ee":
                if self.ee_ok:
                    return "done"
                if self.ee_ok is False:
                    return "fail"
                return "warn" if earthengine.credentials_path().exists() else "todo"
            if not self.cfg_path:
                return "todo"
            if key == "area":
                p = self.path_of("study_area")
                return "done" if p and p.exists() else "todo"
            if key == "scenario":
                return "done" if self.user.get("scenario") and (self.user.get("plan") or {}).get("kinds", True) else "todo"
            if key == "data":
                reps = [report_result(wd / "checks" / f) for f in ("gauge_report.txt", "raster_report.txt")]
                if any(r is None for r in reps):
                    return "todo"
                return "fail" if any(r[1] for r in reps) else "done"
            if key == "model":
                reps = [report_result(p) for p in (wd / "checks").glob("model_report*.txt")]
                reps = [r for r in reps if r]
                if not reps:
                    return "todo"
                return "fail" if any(r[1] for r in reps) else "done"
            if key == "calibration":
                p = wd / "checks" / "calibration_best.json"
                if not p.exists():
                    return "todo"
                b = json.loads(p.read_text())
                same = abs(b["channel_depth_factor"] - params.value(self.user, "channel_depth_factor")) < 1e-9 and \
                    abs(b["channel_manning_n"] - params.value(self.user, "channel_manning_n")) < 1e-9
                return "done" if same else "warn"
            if key in ("runs", "maps"):
                want = {cfgmod.scenario_name(T, k) for T, k in self.pages["runs"].wanted()}
                have = set(self.finished())
                if not have:
                    return "todo"
                return "done" if want <= have else "warn"
            return "todo"

        def update_steps(self):
            for i, (key, label) in enumerate(STEPS):
                st = self.step_state(key)
                mark = {"done": "✓", "warn": "!", "fail": "✗", "todo": "○"}[st]
                it = self.nav.item(i)
                it.setText(f"{mark}   {i + 1}  {label}")
                it.setForeground(QtGui.QColor({"done": OK, "warn": WARN, "fail": BAD, "todo": INK}[st]))

        def go(self, row):
            if row < 0:
                return
            if self.nav.currentRow() != row:
                self.nav.setCurrentRow(row)
                return
            key = STEPS[row][0]
            self.stack.setCurrentIndex(row)
            if self.cfg_path or key == "ee":
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
                try:
                    self.pages[key].refresh()
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()

        def ready_for(self, step):
            if not self.cfg_path:
                QtWidgets.QMessageBox.information(self, "No case", "Make a new case or open one first.")
                return False
            if self.proc is not None:
                QtWidgets.QMessageBox.information(self, "Busy", "Another step is running; wait for it or press Stop.")
                return False
            if step == "data" and not (self.path_of("study_area") and self.path_of("study_area").exists()):
                QtWidgets.QMessageBox.information(self, "Study area", "Choose the study area first (step 2).")
                self.nav.setCurrentRow(1)
                return False
            if step == "data" and not self.ee_ok:
                pid = self.user.get("ee_project")
                ok, msg = earthengine.test(pid) if pid else (False, "No Cloud project ID yet.")
                self.ee_ok = ok
                if not ok:
                    QtWidgets.QMessageBox.information(self, "Earth Engine", f"{msg}\n\nSee step 1.")
                    self.nav.setCurrentRow(0)
                    return False
            if step in ("calibration", "runs") and self.step_state("data") == "todo":
                QtWidgets.QMessageBox.information(self, "Data", "Download the data first (step 4).")
                self.nav.setCurrentRow(3)
                return False
            return True

        # ------------------------------------------------------------ jobs in a separate process
        def run_jobs(self, jobs, done=None, raw=False):
            """jobs: [(label, args)], run one after another as `python -m floodwright <args>` (raw: `python <args>`)."""
            if self.proc is not None:
                QtWidgets.QMessageBox.information(self, "Busy", "Another step is running; wait for it or press Stop.")
                return
            self.jobs, self.job_i, self.job_done, self.raw, self.job_ok = jobs, 0, done, raw, True
            self.bar.setVisible(True)
            self.b_cancel.setVisible(True)
            self.poll.start(2000)
            self.next_job()

        def next_job(self):
            if self.job_i >= len(self.jobs) or not self.job_ok:
                self.end_jobs()
                return
            label, args = self.jobs[self.job_i]
            self.job_t0 = time.time()
            self.job_label.setText(f"Step {self.job_i + 1} of {len(self.jobs)}: {label}")
            self.bar.setRange(0, 0)
            self.say(f"=== {label}")
            self.proc = QtCore.QProcess(self)
            env = QtCore.QProcessEnvironment.systemEnvironment()
            pkg = str(Path(__file__).resolve().parent.parent)
            env.insert("PYTHONPATH", pkg + os.pathsep + env.value("PYTHONPATH", ""))
            env.insert("PYTHONUNBUFFERED", "1")
            self.proc.setProcessEnvironment(env)
            self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            self.proc.readyReadStandardOutput.connect(
                lambda: self.say(bytes(self.proc.readAllStandardOutput()).decode(errors="replace").rstrip()))
            self.proc.finished.connect(self.job_finished)
            if os.name == "nt" and hasattr(self.proc, "setCreateProcessArgumentsModifier"):
                def no_window(a):
                    try:
                        a.flags |= 0x08000000                    # CREATE_NO_WINDOW
                    except Exception:  # noqa: BLE001
                        pass
                self.proc.setCreateProcessArgumentsModifier(no_window)
            full = (["-W", "ignore"] + args) if self.raw else (["-W", "ignore", "-m", "floodwright"] + args)
            self.proc.start(python_exe(), full)

        def job_finished(self, code, status):
            label = self.jobs[self.job_i][0]
            mins = (time.time() - self.job_t0) / 60
            ok = code == 0 and status == QtCore.QProcess.NormalExit
            self.say(f"=== {label}: {'done' if ok else f'stopped (exit code {code})'} after {mins:.1f} min")
            self.proc = None
            self.job_ok = ok
            self.job_i += 1
            self._finished = None
            self.next_job()

        def end_jobs(self):
            ok = self.job_ok
            self.poll.stop()
            self.bar.setVisible(False)
            self.b_cancel.setVisible(False)
            self.job_label.setText("Finished." if ok else "Stopped: see the messages below.")
            self._finished = None
            self.update_steps()
            self.go(self.nav.currentRow())
            if self.job_done:
                self.job_done(ok)

        def cancel(self):
            if self.proc is not None:
                self.job_ok = False
                self.proc.kill()

        def progress(self):
            """Progress of the LISFLOOD-FP run going on: the newest .mass file written since the step started."""
            wd = self.workdir()
            if wd is None or self.proc is None:
                return
            best, newest = None, 0
            for m in wd.glob("model*/**/*.mass"):
                try:
                    mt = m.stat().st_mtime
                except OSError:
                    continue
                if mt >= self.job_t0 - 5 and mt > newest:
                    best, newest = m, mt
            if best is None:
                return
            try:
                last = best.read_text(errors="replace").strip().splitlines()[-1].split()
                t = float(last[0])
                par = next(best.parent.parent.glob("*.par"), None)
                import re
                sim = float(re.search(r"^sim_time\s+(\S+)", par.read_text(), re.M).group(1)) if par else None
            except Exception:  # noqa: BLE001
                return
            if sim:
                self.bar.setRange(0, 1000)
                self.bar.setValue(int(1000 * min(1.0, t / sim)))
                where = best.parent.parent.relative_to(wd)
                self.bar.setFormat(f"{where.as_posix()}: day {t / 86400:.1f} of {sim / 86400:.1f}")

        def say(self, msg):
            if msg:
                self.logbox.appendPlainText(msg)

        def closeEvent(self, e):
            if self.proc is not None:
                r = QtWidgets.QMessageBox.question(self, "A step is running", "Close anyway? The running step stops.")
                if r != QtWidgets.QMessageBox.Yes:
                    e.ignore()
                    return
                self.proc.kill()
            e.accept()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#ffffff"))
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor("#ffffff"))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(ACCENT))
    app.setPalette(pal)
    f = app.font()
    f.setPointSizeF(9.5)
    app.setFont(f)
    w = Window()
    if config_path:
        w.open_case(config_path)
    elif w.settings.value("last_case") and Path(w.settings.value("last_case")).exists():
        w.open_case(w.settings.value("last_case"))
    if screenshots:                                          # for the README: one PNG per step, then quit
        return _screenshots(w, app, Path(screenshots))
    w.show()
    return app.exec()


def _screenshots(w, app, out):
    from PySide6 import QtCore
    out.mkdir(parents=True, exist_ok=True)
    w.setAttribute(QtCore.Qt.WA_DontShowOnScreen)          # rendered, never shown
    w.resize(1440, 940)
    w.show()
    for i, (key, label) in enumerate(STEPS):
        w.nav.setCurrentRow(i)
        if key == "ee":
            w.pages["ee"].test()                             # shows the real state of this computer
        if key == "maps":
            p = w.pages["maps"]
            if p.tree.topLevelItemCount():
                for j in range(p.tree.topLevelItemCount()):
                    top = p.tree.topLevelItem(j)
                    if top.childCount():
                        p.tree.setCurrentItem(top.child(top.childCount() - 1))
                        break
        for _ in range(20):
            app.processEvents()
            time.sleep(0.05)
        w.grab().save(str(out / f"step{i + 1}_{key}.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None))
