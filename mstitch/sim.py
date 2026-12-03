"""A simulated microscope with the parts of the mcontrol API MStitch uses, and a known truth: stage with backlash
and repeatability noise, stage axes not exactly the drawing's, camera rotated and with a polynomial distortion,
vignetting, dark offset with a fixed pattern, noise, defocus blur off a tilted focal plane, and a sample with
the e-beam lattice of crosses (labels next to them), crystals and dust.

    m = SimMicroscope()
    f = m.snap(x=100, y=50)        # f.raw(), f.xyz_um, f.meta
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np
from scipy import ndimage as nd

from .crosses import LATTICES
from .optics import Distortion, frame_geom, poly_terms


class _Frame:
    def __init__(self, raw, xyz, meta):
        self._raw, self.meta = raw, meta
        self.xyz_um = tuple(xyz)

    def raw(self):
        return self._raw


class _Stage:
    def __init__(self, m):
        self.m = m

    @property
    def position(self):
        return tuple(self.m._cmd)

    def goto(self, x=None, y=None, z=None):
        return self.m.goto(x, y, z)


class _Camera:
    def __init__(self):
        self.exposure_ms, self.gain = 13.34, 1

    def auto_exposure(self, on):
        pass


class _Light:
    def __init__(self):
        self.level = 3


class SimMicroscope:
    def __init__(self, W=1296, H=972, um_per_px_full=1 / 4.63, rot_deg=89.4, stage_scale=(1.004, 0.998),
                 stage_rot_deg=0.15, backlash=(2.5, 1.5), repeat_um=0.3, distortion_px=2.0, lattice="el56",
                 focus_tilt=(0.004, -0.003), seed=0, extent=(-200, -200, 1400, 1100)):
        self.W, self.H = W, H
        self.rng = np.random.default_rng(seed)
        r = np.radians(rot_deg)
        s = 1 / um_per_px_full
        self.A_full = s * np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])   # world um -> full px
        rs = np.radians(stage_rot_deg)
        self.S = np.array([[np.cos(rs), -np.sin(rs)], [np.sin(rs), np.cos(rs)]]) @ np.diag(stage_scale)
        self.t = np.array([0.37, -0.81])
        self.backlash = np.array(backlash)
        self.repeat = repeat_um
        Wh, Hh = W // 2, H // 2
        n = len(poly_terms(5))
        th = np.zeros(2 * n)
        T = poly_terms(5)
        th[T.index((2, 0))] = 0.3e-2 * distortion_px; th[T.index((0, 2))] = -0.2e-2 * distortion_px
        th[n + T.index((1, 1))] = 0.4e-2 * distortion_px
        th[T.index((3, 0))] = 1.5e-2 * distortion_px; th[T.index((1, 2))] = 1.5e-2 * distortion_px
        th[n + T.index((2, 1))] = 1.5e-2 * distortion_px; th[n + T.index((0, 3))] = 1.5e-2 * distortion_px
        self.D = Distortion(Wh, Hh, 5, th)
        self.lattice = LATTICES[lattice]
        self.focus = (5.0, focus_tilt[0], focus_tilt[1])
        self._cmd = np.array([0.0, 0.0, 5.0])
        self._act = np.array([0.0, 0.0])
        self._last_dir = np.array([1.0, 1.0])
        self.camera, self.light = _Camera(), _Light()
        self.stage = _Stage(self)
        yy, xx = np.mgrid[0:H, 0:W]
        self.V = (1 - 0.18 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4 - 0.03 * (xx / W)).astype(np.float32)
        self.dark_fp = (14 + self.rng.normal(0, 2.0, (H, W))).astype(np.float32)
        # scene texture: 0.5 um per pixel
        x0, y0, x1, y1 = extent
        self.tex_org, self.tex_res = np.array([x0, y0], float), 0.5
        tw, th_ = int((x1 - x0) / 0.5), int((y1 - y0) / 0.5)
        t = nd.gaussian_filter(self.rng.normal(0, 1, (th_, tw)), 1.5) * 6
        # crystals: bright blobs; dust: dark specks
        for _ in range(int(tw * th_ / 4000)):
            cy, cx = self.rng.integers(0, th_), self.rng.integers(0, tw)
            r = self.rng.uniform(1.5, 6)
            yy, xx = np.ogrid[-12:13, -12:13]
            blob = np.exp(-(xx ** 2 + yy ** 2) / (2 * r ** 2)) * self.rng.choice([30, -40])
            sl = (slice(max(cy - 12, 0), min(cy + 13, th_)), slice(max(cx - 12, 0), min(cx + 13, tw)))
            t[sl] += blob[:t[sl].shape[0], :t[sl].shape[1]]
        self.tex = t.astype(np.float32)
        self.t_snap = 0.0

    # --- stage
    def goto(self, x=None, y=None, z=None):
        new = self._cmd.copy()
        for i, v in enumerate((x, y, z)):
            if v is not None:
                new[i] = v
        d = new[:2] - self._cmd[:2]
        for i in range(2):
            if abs(d[i]) > 1e-9:
                self._last_dir[i] = np.sign(d[i])
        self._cmd = new
        # actual: lags by the backlash opposite to the last move, plus repeatability noise
        self._act = new[:2] - 0.5 * self.backlash * self._last_dir + self.rng.normal(0, self.repeat, 2)
        return tuple(self._cmd)

    def move(self, dx=None, dy=None, dz=None):
        c = self._cmd
        return self.goto(c[0] + (dx or 0), c[1] + (dy or 0), c[2] + (dz or 0))

    @contextmanager
    def block(self):
        yield self

    def sleep(self, s):
        pass

    # --- camera
    def world_of_frame(self):
        return self.S @ self._act + self.t

    def snap(self, x=None, y=None, z=None, settle_ms=None, **kw):
        if any(v is not None for v in (x, y, z)):
            self.goto(x, y, z)
        H, W = self.H, self.W
        Wh, Hh = W // 2, H // 2
        c, _ = frame_geom(Wh, Hh)
        A_half = self.A_full / 2
        wc = self.world_of_frame()
        img = np.zeros((Hh, Wh), np.float32)
        for oy in (-0.25, 0.25):                   # 2 x 2 samples per pixel: a pixel integrates, no aliasing
            for ox in (-0.25, 0.25):
                yy, xx = np.mgrid[0:Hh, 0:Wh].astype(np.float64)
                q = np.stack([xx.ravel() + ox, yy.ravel() + oy], 1)
                u = self.D.u(q)
                world = wc + (u - c) @ np.linalg.inv(A_half).T
                img += 0.25 * self._scene(world).reshape(Hh, Wh)
        zf = self.focus[0] + self.focus[1] * self._cmd[0] + self.focus[2] * self._cmd[1]
        blur = 0.5 + 1.2 * abs(self._cmd[2] - zf) / 8.0
        img = nd.gaussian_filter(img, blur)
        full = np.repeat(np.repeat(img, 2, 0), 2, 1)
        sig = full * self.V * (self.camera.exposure_ms / 13.34) * (self.light.level / 3)
        raw = sig + self.dark_fp * (self.camera.exposure_ms / 13.34) ** 0 + self.rng.normal(0, 1.2, sig.shape) \
            + self.rng.normal(0, 1, sig.shape) * np.sqrt(np.maximum(sig, 0) / 8)
        raw = np.clip(np.round(raw), 0, 255).astype(np.uint8)
        self.t_snap += 1
        return _Frame(raw, (*self._cmd,), dict(w=W, h=H, xyz_um=list(self._cmd), t=self.t_snap))

    def _scene(self, world):
        g = (world - self.tex_org) / self.tex_res
        val = 150 + nd.map_coordinates(self.tex, [g[:, 1], g[:, 0]], order=1, mode="constant", cval=0)
        L = self.lattice
        p = L["pitch"]
        rel = world - np.array(L["first"])
        idx = np.round(rel / p)
        d = rel - idx * p - np.array(L["offset"])
        arm = 0.6                                   # what the optics show of the 0.2 um line (blur comes after)
        h = (np.abs(d[:, 1]) < arm) & (np.abs(d[:, 0]) < L["size"] / 2)
        v = (np.abs(d[:, 0]) < arm) & (np.abs(d[:, 1]) < L["size"] / 2)
        lab = (np.abs(d[:, 0] - 0.5) < 1.8) & (np.abs(d[:, 1] + 8.5) < 1.2)        # a label above the cross
        sq = (np.abs(d[:, 0] + 7.5) < 0.8) & (np.abs(d[:, 1] - 0.5) < 0.8)         # a mark left of it
        val = val - 70 * (h | v) - 55 * lab - 55 * sq
        return val.astype(np.float32)
