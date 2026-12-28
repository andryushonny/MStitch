"""Calibrations per objective, and the gate that refuses a scan when any of them is missing or stale.

Kept in <data_dir>/calib/<obj>/: calib.json (all numbers, when and how each item was made), dark@<ambient>.npz,
flat@<ambient>.npz.

The room's light ("ambient": dark, white, yellow -- asked by mc-operator at every opening of a project) changes
what reaches the sensor besides the lamp: stray light adds to the dark frame, the colour of the room light changes
the flat per Bayer channel and the right exposure. So dark, flat (with its vignetting check) and exposure are kept
per ambient, and a session uses only those of its own ambient; the geometry (orientation, distortion, scale) and
the focus do not depend on it.
On first use an objective gets the calibrations measured in the experiments (10x, 20x, 100x; mstitch/defaults);
the scale by crosses is not among them (experiment04 was not run yet) -- it must be calibrated before a scan.

Items and what "ready" means:
  orientation   stage -> pixel matrix M                                    measured once per objective
  distortion    polynomial (degree 5), significant against its bootstrap   measured once per objective
  dark          lamp off, at the scan's exposure                           per exposure
  flat          lamp on, at the scan's exposure and lamp level; vignetting left < 2 %
  scale         drawing um -> pixel matrix A from a set of crosses         once per objective
  exposure      no saturated pixel at the scan's exposure                  this session (2 h)
  focus         z at a local maximum of sharpness                          this session (30 min)
  focus_plane   z(x, y) fitted on >= 3 points around the region            this session (2 h), covers the region
  lattice       the substrate's lattice chosen (e-beam / optical)          every scan
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import data_dir, objective_key
from .optics import Distortion

DEFAULTS = Path(__file__).parent / "defaults"
SESSION_ITEMS = {"exposure": 2 * 3600, "focus": 30 * 60, "focus_plane": 2 * 3600}
AMBIENTS = {"dark": "room dark", "white": "white room light", "yellow": "yellow room light (clean zone)"}
PER_AMBIENT = ("dark", "flat", "exposure")
def M_sane(cal) -> tuple[bool, str]:
    """(ok, why): the orientation matrix's scale within 0.7..1.4 of the objective's nominal"""
    if cal.M is None:
        return False, "missing: mstitch calibrate orientation"
    try:
        mag = float(cal.obj.rstrip("x"))
    except ValueError:
        return True, ""
    s = float(np.sqrt(abs(np.linalg.det(np.asarray(cal.M, float)))))
    nom = 0.463 * mag
    if not 0.7 <= s / nom <= 1.4:
        return False, (f"orientation of {cal.obj} gives {s:.2f} px/um, expected about {nom:.2f}: it belongs to another "
                       f"objective or failed -- calibrate the orientation again with {cal.obj} on the microscope")
    return True, f"{s:.3f} px/um"


DOF_UM = {"4x": 30.0, "10x": 8.0, "20x": 3.0, "50x": 1.5, "100x": 0.8}       # depth of field (approx.)


@dataclass
class Check:
    item: str
    ok: bool
    msg: str
    warn: bool = False

    def __str__(self):
        return f"{'OK  ' if self.ok and not self.warn else ('WARN' if self.ok else 'FAIL')} {self.item:12s} {self.msg}"


class Calibration:
    def __init__(self, objective, ambient: str | None = None, root=None):
        """root: a folder of its own (a scan session's copy of the calibrations) instead of this PC's"""
        self.obj = objective_key(objective)
        if ambient is not None and ambient not in AMBIENTS:
            raise ValueError(f"ambient must be one of {list(AMBIENTS)}")
        self.ambient = ambient
        self.dir = Path(root) if root else data_dir() / "calib" / self.obj
        if root is None and not (self.dir / "calib.json").exists() and (DEFAULTS / self.obj).exists():
            shutil.copytree(DEFAULTS / self.obj, self.dir, dirs_exist_ok=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        f = self.dir / "calib.json"
        self.js = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"objective": self.obj, "items": {}}
        self._dark = self._flat = None

    # ---- storage
    @property
    def items(self) -> dict:
        return self.js["items"]

    def key(self, item: str) -> str:
        """dark, flat, exposure are kept per ambient: 'flat@white'"""
        if item in PER_AMBIENT:
            if self.ambient is None:
                raise ValueError(f"{item} depends on the room light: give the ambient (dark / white / yellow)")
            return f"{item}@{self.ambient}"
        return item

    def item(self, name: str) -> dict | None:
        try:
            return self.items.get(self.key(name))
        except ValueError:
            return None

    def set(self, item: str, value: dict, confirmed_by: str):
        value = dict(value, time=time.time(), time_str=time.strftime("%Y-%m-%d %H:%M"), confirmed_by=confirmed_by)
        if item in PER_AMBIENT:
            value["ambient"] = self.ambient
        self.items[self.key(item)] = value
        self.save()

    def save(self):
        (self.dir / "calib.json").write_text(json.dumps(self.js, indent=1, default=float), encoding="utf-8")

    @property
    def frame_size(self):
        return tuple(self.js.get("frame_size", (2592, 1944)))

    # ---- values
    @property
    def M(self):
        return np.array(self.items["orientation"]["M"]) if "orientation" in self.items else None

    @property
    def M_half(self):
        return None if self.M is None else self.M / 2

    @property
    def distortion(self) -> Distortion | None:
        d = self.items.get("distortion")
        return Distortion.from_json(d) if d else None

    @property
    def A_half(self):
        """drawing um -> half px"""
        return np.array(self.items["scale"]["A_half"]) if "scale" in self.items else None

    @property
    def dark(self):
        f = self.dir / f"dark@{self.ambient}.npz"
        if self._dark is None and self.item("dark") and f.exists():
            z = np.load(f)
            self._dark = z["dark"].astype(np.float32) / float(z["scale"])
        return self._dark

    @property
    def flat(self):
        f = self.dir / f"flat@{self.ambient}.npz"
        if self._flat is None and self.item("flat") and f.exists():
            z = np.load(f)
            self._flat = expand_flat(z["small"], tuple(z["shape"]))
        return self._flat

    def save_dark(self, dark: np.ndarray, **meta):
        scale = 16.0
        self.key("dark")
        np.savez_compressed(self.dir / f"dark@{self.ambient}.npz", dark=np.clip(np.round(dark * scale), 0, 65535).astype(np.uint16), scale=scale)
        self._dark = None
        self.set("dark", meta, meta.pop("confirmed_by", "mstitch"))

    def save_flat(self, flat: np.ndarray, **meta):
        self.key("flat")
        np.savez_compressed(self.dir / f"flat@{self.ambient}.npz", small=shrink_flat(flat), shape=np.array(flat.shape))
        self._flat = None
        self.set("flat", meta, meta.pop("confirmed_by", "mstitch"))

    # ---- the gate
    def check(self, exposure_ms=None, light_level=None, region=None, lattice=None, now=None) -> list[Check]:
        now = now or time.time()
        it = self.items
        out = []

        out.append(Check("ambient", self.ambient in AMBIENTS,
                         AMBIENTS.get(self.ambient, "say what the room light is now: dark, white or yellow")))
        out.append(Check("lattice", lattice in ("el56", "opt30"),
                         f"{lattice}" if lattice else "choose the substrate's lattice: e-beam (el56) or optical (opt30)"))
        okM, whyM = M_sane(self) if "orientation" in it else (False, "")
        out.append(Check("orientation", "orientation" in it and okM,
                         ((whyM + "; " if okM else whyM + " | ") + _src(it.get("orientation"))) if "orientation" in it
                         else "missing: mstitch calibrate orientation"))
        if "distortion" in it:
            d = it["distortion"]
            sig = d.get("field_max", 0) / max(d.get("boot_max", 1e9), 1e-9)
            deg_ok = d.get("degree") == 5
            m = d.get("metrics") or {}
            # small but useful: the held-out pairs fit better with it (a lens nearly free of distortion)
            helps = "med_hold" in m and m["med_hold"] < m.get("med_hold_none", 0)
            note = "" if sig >= 3 else (", small but the held-out pairs fit better with it" if helps else
                                        ", not shown to help: calibrate again on a textured spot")
            out.append(Check("distortion", deg_ok, f"poly{d.get('degree')}, field {2*d.get('field_max',0):.2f} px, "
                             f"significance {sig:.1f}{note}; {_src(d)}" + ("" if deg_ok else " -- degree 5 required"),
                             warn=sig < 3 and not helps))
        else:
            out.append(Check("distortion", False, "missing: mstitch calibrate distortion"))
        for name in ("dark", "flat"):
            d = self.item(name)
            if not d:
                out.append(Check(name, False, f"missing for '{self.ambient}' room light: mstitch calibrate {name}"))
                continue
            ok, why = True, []
            if exposure_ms is not None and abs(d.get("exposure_ms", -1) - exposure_ms) > 0.01 * exposure_ms:
                ok = False; why.append(f"made at {d.get('exposure_ms', 0):.2f} ms, camera at {exposure_ms:.2f} ms")
            if name == "dark" and d.get("light_level", 0) != 0:
                ok = False; why.append("lamp was not off")
            if name == "flat":
                if light_level is not None and d.get("light_level") != light_level:
                    ok = False; why.append(f"lamp {d.get('light_level')} then, {light_level} now")
                v = d.get("vignetting")
                if v is None:
                    ok = False; why.append("vignetting after the flat not verified: mstitch calibrate vignetting")
                elif v > 0.02:
                    ok = False; why.append(f"vignetting left {100*v:.1f} % > 2 %")
            out.append(Check(name, ok, "; ".join(why) or _src(d)))
        if "scale" in it:
            s = it["scale"]
            out.append(Check("scale", True, f"{s.get('lattice')}, {s.get('n_crosses')} crosses, +-{1e6*s.get('sigma_rel',0):.0f} ppm; {_src(s)}"))
        else:
            out.append(Check("scale", False, "missing: mstitch calibrate scale (a few frames over the crosses)"))
        # once per objective, kept on this PC for every project: the stage and the correlation filter
        for name, how in (("stage", "repeatability, backlash, settling on a textured spot"),
                          ("filter", "band of the phase correlation from the signal's coherence")):
            d = it.get(name)
            out.append(Check(name, bool(d), _src(d) if d else f"missing: mstitch calibrate {name} ({how})"))
        d = self.item("exposure")
        if not d:
            out.append(Check("exposure", False, "missing: mstitch calibrate exposure"))
        else:
            ok, why = bool(d.get("ok")), [] if d.get("ok") else ["saturated"]
            if exposure_ms is not None and abs(d.get("exposure_ms", -1) - exposure_ms) > 0.01 * exposure_ms:
                ok = False; why.append(f"calibrated at {d.get('exposure_ms'):.2f} ms, camera at {exposure_ms:.2f} ms")
            out.append(Check("exposure", ok, "; ".join(why) or _src(d)))
        # per sample: measured by the scan itself at its start when missing or stale
        for name, ttl in (("focus", SESSION_ITEMS["focus"]), ("focus_plane", SESSION_ITEMS["focus_plane"])):
            d = self.item(name)
            fresh = bool(d) and now - d.get("time", 0) < ttl and d.get("ok", True)
            if name == "focus_plane" and fresh and region is not None:
                fresh = plane_covers(d, region) and d.get("rms", 1e9) <= DOF_UM.get(self.obj, 3) / 4
            out.append(Check(name, True, _src(d) if fresh else
                             "from the focus points of this objective (>= 3 around the region), else measured at the scan's start"))
        return out

    def ready(self, **kw) -> tuple[bool, list[Check]]:
        cs = self.check(**kw)
        return all(c.ok for c in cs), cs

    def require(self, **kw):
        ok, cs = self.ready(**kw)
        if not ok:
            raise NotReady(cs)
        return cs

    # ---- focus plane
    def plane_z(self, x, y):
        c = self.items["focus_plane"]["coef"]
        return c[0] + c[1] * x + c[2] * y


class NotReady(RuntimeError):
    def __init__(self, checks):
        self.checks = checks
        super().__init__("scan refused, calibration missing or stale:\n" + "\n".join(str(c) for c in checks if not c.ok))


def _src(d):
    if not d:
        return ""
    return f"{d.get('time_str', '?')}, {d.get('confirmed_by', '?')}"


def plane_covers(d, region, margin=0.2) -> bool:
    pts = np.array(d.get("points", []))[:, :2] if d.get("points") else np.zeros((0, 2))
    if len(pts) < 3:
        return False
    x0, y0, x1, y1 = region
    lo, hi = pts.min(0), pts.max(0)
    span = hi - lo
    return bool(x0 >= lo[0] - margin * span[0] and x1 <= hi[0] + margin * span[0]
                and y0 >= lo[1] - margin * span[1] and y1 <= hi[1] + margin * span[1])


def fit_plane(points) -> dict:
    P = np.asarray(points, float)
    A = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1]])
    coef = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    rms = float(np.sqrt(np.mean((A @ coef - P[:, 2]) ** 2))) if len(P) > 3 else 0.0
    return dict(coef=coef.tolist(), points=P.tolist(), rms=rms,
                tilt_um_per_mm=float(1000 * np.hypot(coef[1], coef[2])))


# ----------------------------------------------------------------------------- flat storage
def shrink_flat(flat: np.ndarray, k: int = 8) -> np.ndarray:
    """per Bayer channel, block mean k x k (the flat is smooth: sigma 10 px)"""
    H, W = flat.shape
    out = []
    for i in (0, 1):
        for j in (0, 1):
            c = flat[i::2, j::2]
            h, w = c.shape[0] // k * k, c.shape[1] // k * k
            out.append(c[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3)))
    return np.stack(out).astype(np.float32)


def expand_flat(small: np.ndarray, shape) -> np.ndarray:
    from scipy.ndimage import zoom
    H, W = shape
    out = np.empty((H, W), np.float32)
    for n, (i, j) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        h, w = H // 2, W // 2
        z = zoom(small[n], (h / small.shape[1], w / small.shape[2]), order=1, mode="nearest", grid_mode=True)
        out[i::2, j::2] = z[:h, :w]
    return out
