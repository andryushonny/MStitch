"""Frame preparation on the device: dark, flat (vignetting), half-size grey, distortion; plus the checks a frame
must pass (saturation, focus).

    pre = Prep(cal)                 # cal: Calibration of the objective (dark, flat, distortion)
    g = pre(raw)                    # xp float32, H/2 x W/2, corrected
"""
from __future__ import annotations

import numpy as np

from .backend import asnp, asxp, ndi, xp
from .optics import Undistorter


def half_grey(a):
    a = a.astype(xp.float32) if hasattr(a, "astype") else asxp(a, xp.float32)
    return 0.25 * (a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2])


def half_rgb(a):
    """GR/BG Bayer (MindVision GR8) -> half-size RGB, the 2x2 cell as one pixel (no interpolation)"""
    a = asxp(a, xp.float32)
    g = 0.5 * (a[0::2, 0::2] + a[1::2, 1::2])
    return xp.stack([a[0::2, 1::2], g, a[1::2, 0::2]], -1)


class Prep:
    def __init__(self, cal):
        self.dark = asxp(cal.dark, xp.float32) if cal.dark is not None else None
        self.flat = asxp(np.maximum(cal.flat, 1e-3), xp.float32) if cal.flat is not None else None
        W, H = cal.frame_size
        self.und = Undistorter(cal.distortion, W // 2, H // 2)

    def corrected(self, raw):
        a = asxp(raw, xp.float32)
        if self.dark is not None:
            a = a - self.dark
        if self.flat is not None:
            a = a / self.flat
        return a

    def __call__(self, raw):
        return self.und(half_grey(self.corrected(raw)))

    def rgb(self, raw):
        """half-size RGB, corrected and undistorted (for the map), uint8"""
        c = half_rgb(self.corrected(raw))
        out = xp.stack([self.und(c[..., k]) for k in range(3)], -1)
        return xp.clip(out, 0, 255).astype(xp.uint8)


# ----------------------------------------------------------------------------- checks
def saturation(raw, bits: int | None = None) -> dict:
    """fraction of saturated pixels and the 99.9th percentile of the brightest Bayer channel vs full scale"""
    a = asxp(raw)
    bits = bits or (8 if a.dtype == xp.uint8 else 12)
    full = 2 ** bits - 1
    ch = [a[i::2, j::2] for i in (0, 1) for j in (0, 1)]
    p999 = max(float(xp.percentile(c[::4, ::4].astype(xp.float32), 99.9)) for c in ch)
    sat = float((a >= full).mean())
    return dict(p999=p999, p999_frac=p999 / full, saturated=sat, ok=sat < 1e-5 and p999 / full < 0.92)


# what "sharp" means for focusing (set from the command line: --focus-metric, --hifrac-k)
FOCUS = {"metric": "hifrac", "k": 0.15}
METRICS = ("hifrac", "sobel", "laplace")
Z_MOTOR_UM = 1 / 0.18                                  # the z motor's step: focus sweeps go in whole steps


def hifrac(g, k=None) -> float:
    """part of the spectrum's power above k (cycles per pixel of the half-size frame) in all of it above 0.005:
    defocus takes the high k first; a gain on the frame cancels (experiment 05: the one clear peak)"""
    k = FOCUS["k"] if k is None else k
    a = asxp(g, xp.float32)
    F = xp.abs(xp.fft.rfft2(a - a.mean())) ** 2
    ky = xp.fft.fftfreq(a.shape[0])[:, None]
    kx = xp.fft.rfftfreq(a.shape[1])[None, :]
    r = xp.hypot(kx, ky)
    return float(F[r > k].sum() / max(float(F[r > 0.005].sum()), 1e-30))


def sobel(g) -> float:
    a = asxp(g, xp.float32)
    gx, gy = ndi.sobel(a, 1), ndi.sobel(a, 0)
    return float((gx * gx + gy * gy).mean() / max(float(a.mean()) ** 2, 1e-12))


def laplace(g) -> float:
    a = asxp(g, xp.float32)
    return float(ndi.laplace(ndi.gaussian_filter(a, 1.0)).var() / max(float(a.mean()) ** 2, 1e-12))


def sharpness(g, metric=None) -> float:
    """focus value of a frame by the chosen metric (hifrac by default; sobel, laplace to compare)"""
    m = metric or FOCUS["metric"]
    return hifrac(g) if m == "hifrac" else sobel(g) if m == "sobel" else laplace(g)


def vignetting_residual(g, sigma: float = 40.0) -> float:
    """large-scale brightness variation left after the flat: (p95 - p5) / median of a heavily smoothed frame"""
    s = ndi.gaussian_filter(asxp(g, xp.float32), sigma)
    m = s[int(2 * sigma):-int(2 * sigma), int(2 * sigma):-int(2 * sigma)]
    v = m[::4, ::4].ravel()
    return float((xp.percentile(v, 95) - xp.percentile(v, 5)) / xp.median(v))
