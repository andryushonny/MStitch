"""Frame geometry and the distortion model.

Coordinates: half-size grey frame (2x2 Bayer cell mean), pixel centres at integers, size W x H (1296 x 972 for
the 2592 x 1944 sensor).  Distortion: the corrected point u(p) = p + R * (Delta(q) - affine part of Delta),
q = (p - c) / R, Delta a 2-D polynomial of degrees 2..n in q (n = 5 by default).  The affine part (scale,
rotation, shear, shift) is not determined by overlapping frames and belongs to the scale matrix A, so it is
taken out of Delta on a fixed grid -- otherwise the model could "shrink" the frame and fake small residuals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backend import GPU, asnp, ndi, xp


def frame_geom(W: int, H: int):
    c = np.array([(W - 1) / 2, (H - 1) / 2])
    return c, float(np.hypot(W / 2, H / 2))


def poly_terms(n: int):
    return [(i, s - i) for s in range(2, n + 1) for i in range(s + 1)]


def _basis(q: np.ndarray, terms) -> np.ndarray:
    x, y = q[:, 0], q[:, 1]
    return np.stack([x ** i * y ** j for i, j in terms], 1)


@dataclass
class Distortion:
    W: int
    H: int
    degree: int = 5
    params: np.ndarray = None           # 2 * n_terms: x coefficients, then y
    boot_rms: float = float("nan")      # bootstrap sigma of the field (half px), rms over the frame
    boot_max: float = float("nan")
    source: str = ""
    _A: np.ndarray = field(default=None, repr=False)      # affine projector on the grid

    def __post_init__(self):
        n = len(poly_terms(self.degree))
        self.params = np.zeros(2 * n) if self.params is None else np.asarray(self.params, float)
        c, R = frame_geom(self.W, self.H)
        gx, gy = np.meshgrid(np.linspace(0, self.W - 1, 9), np.linspace(0, self.H - 1, 7))
        Q = (np.stack([gx.ravel(), gy.ravel()], 1) - c) / R
        self._Q, self._Qa = Q, np.column_stack([Q, np.ones(len(Q))])

    @property
    def n_terms(self) -> int:
        return len(poly_terms(self.degree))

    def delta(self, p: np.ndarray, params=None) -> np.ndarray:
        """R * (Delta(q) - affine part): the correction added to p (half px)"""
        th = self.params if params is None else params
        T = poly_terms(self.degree); n = len(T)
        c, R = frame_geom(self.W, self.H)
        q = (np.asarray(p, float) - c) / R
        d = np.column_stack([_basis(q, T) @ th[:n], _basis(q, T) @ th[n:]])
        G = np.column_stack([_basis(self._Q, T) @ th[:n], _basis(self._Q, T) @ th[n:]])
        coef = np.linalg.lstsq(self._Qa, G, rcond=None)[0]
        return R * (d - np.column_stack([q, np.ones(len(q))]) @ coef)

    def u(self, p, params=None):
        return np.asarray(p, float) + self.delta(p, params)

    def field(self, nx=17, ny=13):
        gx, gy = np.meshgrid(np.linspace(0, self.W - 1, nx), np.linspace(0, self.H - 1, ny))
        p = np.stack([gx.ravel(), gy.ravel()], 1)
        return p, self.delta(p)

    def field_max(self) -> float:
        return float(np.hypot(*self.field()[1].T).max())

    def inverse_map(self):
        """(my, mx) float32: for every corrected pixel, where it is in the observed frame"""
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float64)
        q = np.stack([xx.ravel(), yy.ravel()], 1); p = q.copy()
        for _ in range(8):
            p = q - self.delta(p)
        return p[:, 1].reshape(self.H, self.W).astype(np.float32), p[:, 0].reshape(self.H, self.W).astype(np.float32)

    def to_json(self) -> dict:
        return dict(W=self.W, H=self.H, degree=self.degree, params=self.params.tolist(), boot_rms=self.boot_rms,
                    boot_max=self.boot_max, source=self.source, field_max=self.field_max())

    @classmethod
    def from_json(cls, d: dict) -> "Distortion":
        return cls(W=d["W"], H=d["H"], degree=d["degree"], params=np.array(d["params"]), boot_rms=d.get("boot_rms", np.nan),
                   boot_max=d.get("boot_max", np.nan), source=d.get("source", ""))


class Undistorter:
    """Applies a Distortion to frames on the device (bilinear remap, the map built once)."""

    def __init__(self, D: Distortion | None, W: int, H: int):
        if D is None or not np.any(D.params):
            self.coords = None
        else:
            my, mx = D.inverse_map()
            self.coords = xp.asarray(np.stack([my, mx]))

    def __call__(self, g):
        if self.coords is None:
            return g
        return ndi.map_coordinates(g, self.coords, order=1, mode="nearest").astype(g.dtype)


# ----------------------------------------------------------------------------- self-calibration
def fit_distortion(C: dict, nframes: int, W: int, H: int, degree: int = 5, boot: int = 20, seed: int = 1,
                   source: str = "") -> tuple[Distortion, dict]:
    """Joint fit of the polynomial and the frame offsets from correspondences between overlapping frames.
    C: a, b (frame numbers), pA, pB (points, half px, observed), w (weights).  Frame 0 fixed.
    Returns the Distortion (with bootstrap sigma) and metrics on 20 % of pairs kept out."""
    from scipy.optimize import least_squares

    D = Distortion(W, H, degree)
    n = 2 * D.n_terms
    rng = np.random.default_rng(seed)
    pairs = np.unique(np.stack([C["a"], C["b"]], 1), axis=0)
    hold = set(map(tuple, pairs[rng.random(len(pairs)) < 0.2]))
    is_hold = np.array([(a, b) in hold for a, b in zip(C["a"], C["b"])])

    def solve(sel, th0=None):
        Cs = {k: v[sel] for k, v in C.items()}
        sw = np.sqrt(Cs["w"])[:, None]
        X0 = _init_offsets(Cs, nframes)

        def fun(z):
            th, X = z[:n], np.vstack([[0, 0], z[n:].reshape(-1, 2)])
            r = D.u(Cs["pA"], th) + X[Cs["a"]] - D.u(Cs["pB"], th) - X[Cs["b"]]
            return (r * sw).ravel()

        z0 = np.concatenate([np.zeros(n) if th0 is None else th0, X0[1:].ravel()])
        res = least_squares(fun, z0, loss="soft_l1", f_scale=0.3, x_scale="jac", max_nfev=200)
        return res.x[:n], np.vstack([[0, 0], res.x[n:].reshape(-1, 2)])

    th, X = solve(~is_hold)
    Ch = {k: v[is_hold] for k, v in C.items()}
    r_hold = D.u(Ch["pA"], th) + X[Ch["a"]] - D.u(Ch["pB"], th) - X[Ch["b"]]
    r0 = Ch["pA"] - Ch["pB"] + X[Ch["a"]] - X[Ch["b"]]          # (approx.) without distortion, same offsets
    fields = []
    for _ in range(boot):
        pk = pairs[rng.integers(0, len(pairs), len(pairs))]
        s = set(map(tuple, pk))
        sel = np.array([(a, b) in s for a, b in zip(C["a"], C["b"])])
        tb, _ = solve(sel, th)
        fields.append(D.delta(D.field()[0], tb))
    D.params = th
    sd = np.std(np.array(fields), 0) if fields else np.full((17 * 13, 2), np.nan)
    D.boot_rms, D.boot_max = float(np.sqrt((sd ** 2).sum(1).mean())), float(np.hypot(*sd.T).max())
    D.source = source
    met = dict(rms_hold=float(np.sqrt((r_hold ** 2).sum(1).mean())), med_hold=float(np.median(np.hypot(*r_hold.T))),
               med_hold_none=float(np.median(np.hypot(*r0.T))), field_max=D.field_max(), boot_max=D.boot_max,
               boot_rms=D.boot_rms, significance=D.field_max() / max(D.boot_max, 1e-9), n=len(C["a"]))
    return D, met


def _init_offsets(C, nframes):
    m = len(C["a"])
    A = np.zeros((m, nframes)); A[np.arange(m), C["b"]] = 1; A[np.arange(m), C["a"]] -= 1
    sw = np.sqrt(C["w"])[:, None]
    X = np.linalg.lstsq(A[:, 1:] * sw, (C["pA"] - C["pB"]) * sw, rcond=None)[0]
    return np.vstack([[0, 0], X])
