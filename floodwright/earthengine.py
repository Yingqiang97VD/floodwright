"""Earth Engine access: sign-in check and tiled downloads onto a fixed grid.

Uses the login saved by `earthengine authenticate` (in ~/.config/earthengine/credentials).
Nothing here asks for or stores a password or key. Downloads use ee.data.computePixels,
so no Google Drive export and no geemap are needed; Earth Engine resamples onto the grid we ask for.
"""
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_READY = False


def init(project, log=print):
    """Start Earth Engine with the saved login and the given Cloud project."""
    global _READY
    if _READY:
        return
    import ee
    project = project or os.environ.get("EE_PROJECT")
    if not project:
        raise SystemExit('Earth Engine needs a Cloud project: add "ee_project" to the config or set EE_PROJECT')
    try:
        ee.Initialize(project=project)
        ee.Number(1).getInfo()
    except Exception as e:  # noqa: BLE001
        msg = " ".join(str(e).split())[:300]
        raise SystemExit(f"Earth Engine sign-in failed ({msg}).\n"
                         "Renew the login with:  earthengine authenticate --force") from e
    _READY = True
    log(f"earth engine: signed in, project {project}")


# ---------------------------------------------------------------- sign-in help for the window
# Official pages (checked 2026-12-14).
LINKS = [
    ("How to get access (overview)", "https://developers.google.com/earth-engine/guides/access"),
    ("Free use for research and teaching: who qualifies", "https://earthengine.google.com/noncommercial/"),
    ("Create a Google Cloud project", "https://console.cloud.google.com/projectcreate"),
    ("Register the project for Earth Engine", "https://console.cloud.google.com/earth-engine/configuration"),
    ("Turn on the Earth Engine API for the project",
     "https://console.cloud.google.com/apis/library/earthengine.googleapis.com"),
    ("Signing in from Python (details)", "https://developers.google.com/earth-engine/guides/auth"),
]


def credentials_path():
    """Where `earthengine authenticate` (ee.Authenticate) saves the login."""
    return Path.home() / ".config" / "earthengine" / "credentials"


def explain(err):
    """A plain-language reason for an Earth Engine error, with what to do."""
    m = " ".join(str(err).split())
    low = m.lower()
    if "not been used in project" in low or "is disabled" in low or "service_disabled" in low:
        return "The Earth Engine API is not turned on for this Cloud project: turn it on (link 5), wait a minute, test again."
    if "not registered" in low or "register" in low and "earth engine" in low:
        return "This Cloud project is not registered for Earth Engine: register it (link 4), then test again."
    if "permission" in low or "403" in low or "caller does not have" in low:
        return ("Your Google account has no access to this Cloud project, or the project ID is mistyped. "
                "Check the ID in the Cloud console (top bar) and that your account is a member of the project.")
    if "invalid_grant" in low or "credentials" in low or "reauth" in low or "refresh" in low or "authenticate" in low:
        return "The saved Google sign-in is missing or has expired: press 'Sign in with Google' again."
    if "project" in low and ("not found" in low or "does not exist" in low or "invalid" in low):
        return "No Cloud project with this ID: copy the project ID (not its name) from the Cloud console."
    if "timed out" in low or "connection" in low or "network" in low or "resolve" in low:
        return "Earth Engine could not be reached: check the internet connection and try again."
    return m[:300]


def test(project):
    """Sign in with the saved login and make one tiny request. Returns (ok, message)."""
    global _READY
    if not project:
        return False, "Enter the Cloud project ID first."
    if not credentials_path().exists():
        return False, "Not signed in on this computer yet: press 'Sign in with Google'."
    try:
        import ee
        ee.Initialize(project=project)
        ee.Number(1).getInfo()
    except Exception as e:  # noqa: BLE001
        _READY = False
        return False, explain(e)
    _READY = True
    return True, f"Connected to Earth Engine with project {project}."


STATES = {"Alabama": "01", "Alaska": "02", "Arizona": "04", "Arkansas": "05", "California": "06", "Colorado": "08",
          "Connecticut": "09", "Delaware": "10", "District of Columbia": "11", "Florida": "12", "Georgia": "13",
          "Hawaii": "15", "Idaho": "16", "Illinois": "17", "Indiana": "18", "Iowa": "19", "Kansas": "20",
          "Kentucky": "21", "Louisiana": "22", "Maine": "23", "Maryland": "24", "Massachusetts": "25",
          "Michigan": "26", "Minnesota": "27", "Mississippi": "28", "Missouri": "29", "Montana": "30",
          "Nebraska": "31", "Nevada": "32", "New Hampshire": "33", "New Jersey": "34", "New Mexico": "35",
          "New York": "36", "North Carolina": "37", "North Dakota": "38", "Ohio": "39", "Oklahoma": "40",
          "Oregon": "41", "Pennsylvania": "42", "Rhode Island": "44", "South Carolina": "45", "South Dakota": "46",
          "Tennessee": "47", "Texas": "48", "Utah": "49", "Vermont": "50", "Virginia": "51", "Washington": "53",
          "West Virginia": "54", "Wisconsin": "55", "Wyoming": "56", "Puerto Rico": "72"}
COUNTIES = "TIGER/2026/Counties"                          # Census TIGER county lines (2018 is deprecated)
WATERSHEDS = {"HUC-10 watersheds": "USGS/WBD/2017/HUC10", "HUC-12 watersheds": "USGS/WBD/2017/HUC12"}


def county_names(project, state):
    """Names of the counties of a state (Census TIGER 2018 in Earth Engine)."""
    import ee
    init(project)
    fc = ee.FeatureCollection(COUNTIES).filter(ee.Filter.eq("STATEFP", STATES[state]))
    return sorted(fc.aggregate_array("NAMELSAD").getInfo())


def county_outline(project, state, county, extend=None):
    """GeoJSON geometry (lon/lat) of a county; extend: a key of WATERSHEDS to grow it to the whole watersheds
    (USGS Watershed Boundary Dataset) that overlap it by more than a sliver."""
    import ee
    init(project)
    c = ee.FeatureCollection(COUNTIES).filter(ee.Filter.And(ee.Filter.eq("STATEFP", STATES[state]),
                                                            ee.Filter.eq("NAMELSAD", county)))
    geom = c.geometry()
    if extend:
        w = ee.FeatureCollection(WATERSHEDS[extend]).filterBounds(geom)

        def share(f):
            return f.set("share", f.geometry().intersection(geom, 30).area(30).divide(f.geometry().area(30)))
        w = w.map(share).filter(ee.Filter.gt("share", 0.05))
        geom = geom.union(w.geometry(), 30)
    return geom.getInfo()


def _request(image, crs, x0, y0, res_x, res_y, w, h, tries=5):
    import ee
    req = {"expression": image, "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": int(w), "height": int(h)},
                    "affineTransform": {"scaleX": res_x, "shearX": 0, "translateX": x0,
                                        "shearY": 0, "scaleY": -res_y, "translateY": y0},
                    "crsCode": crs}}
    for k in range(tries):
        try:
            return ee.data.computePixels(req)
        except Exception as e:  # noqa: BLE001
            msg = " ".join(str(e).split())[:300]
            if k == tries - 1:
                raise RuntimeError(f"Earth Engine download failed: {msg}") from e
            time.sleep(10 * (k + 1) if ("429" in msg or "quota" in msg.lower() or "rate" in msg.lower()) else 3 * (k + 1))


def download(image, bands, crs, x0, y0, res, w, h, dtype="float32", fill=np.nan, tile=2048, workers=4,
             res_y=None, log=print, label=""):
    """Fetch `bands` of an ee.Image on the grid (top-left x0, y0; cell res; w x h cells).

    Returns {band: 2-D array}. Masked pixels get `fill`. Tiles are requested in parallel.
    """
    res_y = res if res_y is None else res_y
    image = image.select(bands)
    jobs = [(r, c, min(tile, h - r), min(tile, w - c)) for r in range(0, h, tile) for c in range(0, w, tile)]
    out = {b: np.full((h, w), fill, dtype=dtype) for b in bands}
    t0 = time.time()

    def one(job):
        r, c, th, tw = job
        a = _request(image, crs, x0 + c * res, y0 - r * res_y, res, res_y, tw, th)
        for b in bands:
            v = a[b]
            if np.ma.isMaskedArray(v):
                v = v.filled(fill)
            out[b][r:r + th, c:c + tw] = v.astype(dtype)
        return job

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, _ in enumerate(ex.map(one, jobs), 1):
            if len(jobs) > 4 and (k % max(1, len(jobs) // 4) == 0 or k == len(jobs)):
                log(f"  {label}: {k}/{len(jobs)} tiles ({time.time() - t0:.0f} s)")
    return out
