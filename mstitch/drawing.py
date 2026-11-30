"""The lithography drawing, and its crosses found in frames by themselves.

Each cross of the drawing is two arms 2 x arm_um long and width_um wide; its lower-left corner sits on the node
`origin + (i - 1, j - 1) * pitch` of the drawing, so its centre is half a width up and right of it. Next to it
two numbers name it (i below, j at the left, turned) and a small square marks one quadrant: the numbers tell
every cross from every other, the square tells the drawing from its mirror image.

find_crosses(): two long thin lines of one shade through a point (each of the four arms must stand out of the
background on its own: numbers, specks and crystals do not make four straight arms), then the centre sub-pixel
from the arms' profiles. read_labels(): the patch round each cross compared with the drawing round every cross
of it (in the 8 ways the sample can lie: turned by quarter turns, mirrored), the numbers decide.

numpy only."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .reference import blur, sample


class Drawing:
    """outlines: closed polygons in drawing um (y up). origin, pitch, n: the crosses' lattice (cross (1, 1) at
    origin). cross_offset: the cross's centre from its node (half the arm width, up and right)."""

    def __init__(self, outlines, origin, pitch, n, cross_offset=(0.1, 0.1), arm_um: float = 5.0,
                 width_um: float = 0.2, name: str = ""):
        self.outlines = [np.asarray(p, float).reshape(-1, 2) for p in outlines if len(p) >= 6]
        self.bb = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in self.outlines]) \
            if self.outlines else np.zeros((0, 4))
        self.origin = np.asarray(origin, float)
        self.pitch = np.asarray(pitch, float)
        self.n = tuple(int(v) for v in n)
        self.cross_offset = np.asarray(cross_offset, float)
        self.arm_um, self.width_um, self.name = float(arm_um), float(width_um), name

    @classmethod
    def load(cls, path) -> "Drawing":
        """drawing.json: {"name", "origin": [x, y], "pitch": [px, py], "n": [nx, ny], "cross_offset", "arm_um",
        "width_um", "outlines": [[x0, y0, x1, y1, ...], ...]} (MControl writes it beside the frames)."""
        j = json.loads(Path(path).read_text())
        return cls(j["outlines"], j["origin"], j["pitch"], j["n"], j.get("cross_offset", (0.1, 0.1)),
                   j.get("arm_um", 5.0), j.get("width_um", 0.2), j.get("name", ""))

    def node(self, i, j) -> np.ndarray:
        """centre of cross (i, j), drawing um (i, j scalars or arrays)"""
        return self.origin + (np.stack([np.asarray(i, float), np.asarray(j, float)], -1) - 1.0) * self.pitch + self.cross_offset

    def nearest(self, p) -> tuple[np.ndarray, np.ndarray]:
        """nearest cross (i, j) to drawing points p (Nx2), and how far (um)"""
        p = np.atleast_2d(p)
        ij = np.rint((p - self.cross_offset - self.origin) / self.pitch + 1.0).astype(int)
        return ij, np.hypot(*(p - self.node(ij[:, 0], ij[:, 1])).T)

    def render(self, ax: np.ndarray, ay: np.ndarray) -> np.ndarray:
        """1 where the drawing has metal at drawing points (ax, ay) (any shape), else 0 (even-odd: holes open)."""
        out = np.zeros(ax.shape, bool)
        if not len(self.bb):
            return out.astype(np.float32)
        lo = np.array([ax.min(), ay.min()])
        hi = np.array([ax.max(), ay.max()])
        hit = np.flatnonzero((self.bb[:, 2] >= lo[0]) & (self.bb[:, 0] <= hi[0]) & (self.bb[:, 3] >= lo[1])
                             & (self.bb[:, 1] <= hi[1]))
        for k in hit:
            p = self.outlines[k]
            b = self.bb[k]
            m = (ax >= b[0]) & (ax <= b[2]) & (ay >= b[1]) & (ay <= b[3])
            if not m.any():
                continue
            X, Y = ax[m], ay[m]
            c = np.zeros(X.shape, bool)
            for a, e in zip(p, np.roll(p, -1, 0)):
                if a[1] == e[1]:
                    continue
                c ^= ((a[1] > Y) != (e[1] > Y)) & (X < a[0] + (Y - a[1]) / (e[1] - a[1]) * (e[0] - a[0]))
            out[m] ^= c
        return out.astype(np.float32)


    def raster(self, px_from_drawing, w: int, h: int, supersample: int = 1) -> np.ndarray:
        """The drawing on a w x h pixel grid: 1 metal, 0 substrate (fraction with supersampling). px_from_drawing:
        2x3, drawing um -> pixel (centre of pixel (c, r) at (c, r))."""
        A = np.asarray(px_from_drawing, float).reshape(2, 3)
        ss = max(1, int(supersample))
        out = np.zeros((h * ss, w * ss), np.uint8)
        for p in self.outlines:
            q = p @ A[:, :2].T + A[:, 2]
            q = (q + 0.5) * ss - 0.5                              # supersampled pixel centres
            x0, x1 = int(np.floor(q[:, 0].min())), int(np.ceil(q[:, 0].max())) + 1
            y0, y1 = int(np.floor(q[:, 1].min())), int(np.ceil(q[:, 1].max())) + 1
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w * ss), min(y1, h * ss)
            if x1 <= x0 or y1 <= y0:
                continue
            Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            c = np.zeros(X.shape, bool)
            for a, e in zip(q, np.roll(q, -1, 0)):
                if a[1] == e[1]:
                    continue
                c ^= ((a[1] > Y) != (e[1] > Y)) & (X < a[0] + (Y - a[1]) / (e[1] - a[1]) * (e[0] - a[0]))
            out[y0:y1, x0:x1] ^= c.astype(np.uint8)
        if ss == 1:
            return out.astype(np.float32)
        return out.reshape(h, ss, w, ss).mean(axis=(1, 3)).astype(np.float32)


# --- crosses in a frame -------------------------------------------------------------------------------------

def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    """img turned by deg about its centre (sampled; NaN outside)."""
    h, w = img.shape
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    # output pixel (x, y) shows input at R(deg) (x - c) + c
    sx = c * (xx - cx) - s * (yy - cy) + cx
    sy = s * (xx - cx) + c * (yy - cy) + cy
    return sample(img, sx, sy)


def _arm_means(d: np.ndarray, L: int, c0: int):
    """mean of d along the four arms (right, left, down, up) from each pixel, c0..L pixels out."""
    h, w = d.shape
    n = L - c0
    C = np.zeros((h, w + 1), np.float64)
    C[:, 1:] = np.cumsum(d, axis=1)
    R = np.full((h, w), np.nan)
    Lf = np.full((h, w), np.nan)
    xs = np.arange(w)
    ok = xs + L < w
    R[:, ok] = (C[:, xs[ok] + L + 1] - C[:, xs[ok] + c0]) / (n + 1)
    ok = xs - L >= 0
    Lf[:, ok] = (C[:, xs[ok] - c0 + 1] - C[:, xs[ok] - L]) / (n + 1)
    Cy = np.zeros((h + 1, w), np.float64)
    Cy[1:] = np.cumsum(d, axis=0)
    D = np.full((h, w), np.nan)
    U = np.full((h, w), np.nan)
    ys = np.arange(h)
    ok = ys + L < h
    D[ok] = (Cy[ys[ok] + L + 1] - Cy[ys[ok] + c0]) / (n + 1)
    ok = ys - L >= 0
    U[ok] = (Cy[ys[ok] - c0 + 1] - Cy[ys[ok] - L]) / (n + 1)
    return R, Lf, D, U


def _peak_1d(p: np.ndarray, sign: float):
    """sub-pixel position of the arm in a profile across it (centroid of the part above half the peak)."""
    q = sign * (p - np.median(p))
    k = int(np.argmax(q))
    if k == 0 or k == len(q) - 1 or q[k] <= 0:
        return None
    a = b = k
    while a > 0 and q[a - 1] > 0.5 * q[k]:
        a -= 1
    while b < len(q) - 1 and q[b + 1] > 0.5 * q[k]:
        b += 1
    w = q[a:b + 1]
    return float((w * np.arange(a, b + 1)).sum() / w.sum())


@dataclass
class Cross:
    u: float            # frame px (x right)
    v: float            # frame px (y down)
    angle: float        # deg: arms along the frame's axes turned by this
    sign: float         # +1 brighter than the background, -1 darker
    z: float            # how far the weakest arm stands out (its noise sigmas)


def find_crosses(g: np.ndarray, um_per_px: float, arm_um: float = 5.0, width_um: float = 0.2,
                 angles=np.arange(-4.0, 4.01, 1.0), z_min: float = 8.0, edge: int = 2) -> list[Cross]:
    """Crosses in grey frame g (px of um_per_px): four arms, each standing out on its own."""
    g = np.asarray(g, np.float32)
    wpx = max(1.0, width_um / um_per_px)
    d = blur(g, max(0.6, 0.35 * wpx)) - blur(g, max(3.0, 4 * wpx))
    L = int(0.8 * arm_um / um_per_px)
    c0 = int(max(2, 2 * wpx))
    if L < c0 + 4:
        return []
    best = None
    for ang in angles:
        dr = _rotate(d, float(ang)) if ang else d
        dr = np.nan_to_num(dr, nan=0.0)
        R, Lf, D, U = _arm_means(dr, L, c0)
        arms = np.stack([R, Lf, D, U])
        sig = 1.4826 * np.nanmedian(np.abs(arms - np.nanmedian(arms)))
        for sign in (1.0, -1.0):
            sc = np.nanmin(sign * arms, axis=0) / max(sig, 1e-9)
            sc = np.nan_to_num(sc, nan=-np.inf)
            if best is None:
                best = (sc.copy(), np.full(sc.shape, ang), np.full(sc.shape, sign))
            else:
                b = sc > best[0]
                best[0][b], best[1][b], best[2][b] = sc[b], ang, sign
    sc, angs, signs = best
    h, w = g.shape
    out = []
    # strongest first; one per arm's length round it
    cand = np.argwhere(sc >= z_min)
    order = np.argsort(-sc[cand[:, 0], cand[:, 1]])
    taken = []
    for k in order:
        y, x = cand[k]
        if any(abs(x - tx) < L and abs(y - ty) < L for tx, ty in taken):
            continue
        taken.append((x, y))
        # back to the frame: the score map is in the turned image; its pixel (x, y) is frame point R (p - c) + c
        ang = float(angs[y, x])
        t = np.radians(ang)
        cx, cy = (w - 1) / 2, (h - 1) / 2
        u = np.cos(t) * (x - cx) - np.sin(t) * (y - cy) + cx
        v = np.sin(t) * (x - cx) + np.cos(t) * (y - cy) + cy
        r = refine(d, u, v, ang, float(signs[y, x]), L, c0, wpx)
        if r is None:
            continue
        u, v = r
        if not (edge + L <= u <= w - 1 - edge - L and edge + L <= v <= h - 1 - edge - L):
            continue
        out.append(Cross(u, v, ang, float(signs[y, x]), float(sc[y, x])))
    return out


def refine(d: np.ndarray, u: float, v: float, ang: float, sign: float, L: int, c0: int, wpx: float):
    """Centre sub-pixel: profiles across the arms (the image sampled along the cross's own axes), each arm's
    position by the centroid of its peak; the two vertical arms give x, the two horizontal ones y. Repeated
    until it stays put."""
    t = np.radians(ang)
    ex, ey = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])   # cross axes in frame px
    r = int(max(4, 3 * wpx))
    along = np.r_[-np.arange(c0, L + 1)[::-1], np.arange(c0, L + 1)].astype(np.float32)
    across = np.arange(-r, r + 1, dtype=np.float32)
    c = np.array([u, v], float)
    for _ in range(4):
        # vertical arms: points c + a ey + s ex; profile over s (median over a)
        P = c[None, None, :] + along[:, None, None] * ey + across[None, :, None] * ex
        pv = sample(d, P[..., 0], P[..., 1])
        P = c[None, None, :] + along[:, None, None] * ex + across[None, :, None] * ey
        ph = sample(d, P[..., 0], P[..., 1])
        if np.isnan(pv).any() or np.isnan(ph).any():
            return None
        sx = _peak_1d(np.median(pv, axis=0), sign)
        sy = _peak_1d(np.median(ph, axis=0), sign)
        if sx is None or sy is None:
            return None
        step = (sx - r) * ex + (sy - r) * ey
        c = c + step
        if np.hypot(*step) < 0.005:
            break
    return float(c[0]), float(c[1])


# --- which cross is it --------------------------------------------------------------------------------------

# the 8 ways the sample can lie on the stage: quarter turns, mirrored or not (drawing um -> image-aligned um)
DIHEDRAL = [np.array(m, float) for m in (
    [[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
    [[-1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [0, -1]], [[0, -1], [-1, 0]])]


class Reader:
    """Reads which cross of the drawing a cross in a frame is: its two numbers, each compared with how the
    drawing writes every value there (i below the cross, j at its left, turned), allowing the frame to be
    tol_um off; in each of the 8 ways the sample can lie. The numbers stand out of the background as blobs
    (brighter or darker: both signs count)."""

    # where the numbers are, round the cross's centre (drawing um: a right, b up), with room for any value
    BOXES = {"i": (-4.4, -9.4, 3.2, -4.8), "j": (-11.6, -2.6, -4.9, 2.9)}

    def __init__(self, drawing: Drawing, step_um: float = 0.25, tol_um: float = 1.5):
        self.dw = drawing
        self.step, self.tol = step_um, tol_um
        self.sig = max(0.8, 0.3 / step_um)
        self.t = int(round(tol_um / step_um))
        self.grids, self.tmpl = {}, {}
        for key, (a0, b0, a1, b1) in self.BOXES.items():
            a = np.arange(a0, a1 + 1e-9, step_um)
            b = np.arange(b1, b0 - 1e-9, -step_um)            # rows going down
            self.grids[key] = np.meshgrid(a, b)
            n = drawing.n[0] if key == "i" else drawing.n[1]
            rows = []
            for v in range(1, n + 1):
                c = drawing.node(v, 1) if key == "i" else drawing.node(1, v)
                ga, gb = self.grids[key]
                rows.append(_unit(blur(drawing.render(c[0] + ga, c[1] + gb), self.sig).ravel()))
            self.tmpl[key] = np.array(rows, np.float32)       # values x pixels

    def _frame_box(self, d, cr, um_per_px, R, D, key):
        """the frame over a number's box, tol wider each way, on the box's grid"""
        ga, gb = self.grids[key]
        h, w = ga.shape
        t, st = self.t, self.step
        a = np.arange(-t, w + t) * st + ga[0, 0]
        b = gb[0, 0] - np.arange(-t, h + t) * st
        A, B = np.meshgrid(a, b)
        q = np.einsum("ij,j...->i...", D, np.stack([A, B]))
        px = np.einsum("ij,j...->i...", R, np.stack([q[0], -q[1]])) / um_per_px
        s = sample(d, cr.u + px[0], cr.v + px[1])
        if np.isnan(s).mean() > 0.1:
            return None
        return blur(np.nan_to_num(s, nan=float(np.nanmedian(s))), self.sig)

    def read(self, g: np.ndarray, crosses: list[Cross], um_per_px: float, ways=range(8)):
        """for each cross: dict(way, i, j, score (the weaker number's), margin (its lead over the next value))
        in the best way, or None (numbers not in the frame)"""
        d = g - blur(g, max(2.0, 1.5 / um_per_px))
        out = []
        for cr in crosses:
            th = np.radians(cr.angle)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            best = None
            for way in ways:
                D = DIHEDRAL[way]
                res = {}
                for key in ("i", "j"):
                    f = self._frame_box(d, cr, um_per_px, R, D, key)
                    if f is None:
                        break
                    h, w = self.grids[key][0].shape
                    win = np.lib.stride_tricks.sliding_window_view(f, (h, w)).reshape(-1, h * w)
                    win = win - win.mean(axis=1, keepdims=True)
                    win /= np.linalg.norm(win, axis=1, keepdims=True) + 1e-9
                    S = np.abs(win @ self.tmpl[key].T).max(axis=0)          # best shift per value
                    o = np.argsort(-S)
                    res[key] = (int(o[0]) + 1, float(S[o[0]]), float(S[o[0]] - S[o[1]]))
                if len(res) < 2:
                    continue
                sc = min(res["i"][1], res["j"][1])
                if best is None or sc > best["score"]:
                    best = {"way": way, "i": res["i"][0], "j": res["j"][0], "score": sc,
                            "margin": min(res["i"][2], res["j"][2])}
            out.append(best)
        return out


def _unit(v):
    v = np.asarray(v, np.float32)
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-9)
