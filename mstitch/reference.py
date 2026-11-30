"""Frames pinned to a reference map: a map of the same place made with a weaker objective and already true to
the lithography lattice (each of its frames holds crosses, so it is placed to a fraction of its pixel). A frame
taken at high magnification over bare substrate has nothing to match with its neighbours, and sits where the
stage put it (0.5 - 1 um off at 100x); the objects and crosses in it are in the reference too. Each frame is
looked for in the reference and, where found surely, pinned there like a cross: the distances between objects
are then the reference's, not the stage's.

numpy only (the package needs nothing else)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Reference:
    """image: HxW (or HxWx3) map; to_stage: 2x3, reference px (col, row, 1) -> stage um in the frames' stage
    coordinates; um_per_px (default from to_stage). min_z / min_ncc: how sure a match must be (the peak in
    sigmas of the rest of the correlation; the two after the shift)."""

    def __init__(self, image, to_stage, um_per_px: float | None = None, min_z: float = 10.0,
                 min_ncc: float | None = None, kind: str = "map", weight: float = 1.0, name: str = ""):
        img = np.asarray(image, np.float32)
        self.image = img.mean(axis=2) if img.ndim == 3 else img
        self.to_stage = np.asarray(to_stage, float).reshape(2, 3)
        self.um_per_px = float(um_per_px) if um_per_px else float(np.sqrt(abs(np.linalg.det(self.to_stage[:, :2]))))
        # kind "design": the lithography drawing rendered (metal bright, substrate dark): only the marks are in
        # it, so a frame is compared by where it differs from its background (marks, but crystals too: a lower
        # NCC is enough)
        self.kind = kind
        self.min_z = min_z
        self.min_ncc = min_ncc if min_ncc is not None else (0.2 if kind == "design" else 0.3)
        self.weight = weight
        self.name = name or kind

    @classmethod
    def load(cls, png, meta=None) -> "Reference":
        """map.png and map.json beside it ({"to_stage": [[a, b, c], [d, e, f]], "um_per_px": ...})."""
        from PIL import Image
        png = Path(png)
        j = json.loads(Path(meta or png.with_suffix(".json")).read_text())
        img = np.asarray(Image.open(png).convert("L"), np.float32)
        img[img == 0] = np.nan                      # 0: no picture there (MControl writes 1 for black)
        return cls(img, j["to_stage"], j.get("um_per_px"), kind=j.get("kind", "map"), weight=j.get("weight", 1.0),
                   name=png.stem)

    @classmethod
    def load_all(cls, folder) -> list["Reference"]:
        """Every *.png with its .json in a folder (reference/: map.png, design.png)."""
        folder = Path(folder)
        return [cls.load(p) for p in sorted(folder.glob("*.png")) if p.with_suffix(".json").exists()]


def sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear, NaN outside."""
    h, w = img.shape
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0c, y0c = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    v = (img[y0c, x0c] * (1 - fx) * (1 - fy) + img[y0c, x0c + 1] * fx * (1 - fy)
         + img[y0c + 1, x0c] * (1 - fx) * fy + img[y0c + 1, x0c + 1] * fx * fy)
    return np.where(ok, v, np.nan).astype(np.float32)


def shrink(img: np.ndarray, gw: int, gh: int) -> np.ndarray:
    """Area average onto gw x gh (PIL's box filter on a float image)."""
    from PIL import Image
    return np.asarray(Image.fromarray(img.astype(np.float32), "F").resize((gw, gh), Image.Resampling.BOX), np.float32)


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian by FFT (edges reflected)."""
    h, w = img.shape
    p = int(3 * sigma) + 1
    a = np.pad(img, p, mode="reflect")
    H, W = a.shape
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.irfft2(np.fft.rfft2(a) * g, s=a.shape)[p:p + h, p:p + w].astype(np.float32)


def phase_shift(a: np.ndarray, b: np.ndarray, power: float = 0.6):
    """Shift d (x, y) with b(p) ~ +-a(p - d), and how far the peak stands out of the rest of the correlation
    (in its sigmas). Hann window; the spectrum only partly whitened (|.|^power): fully whitened, the pixel noise
    of a faint sample outweighs its few objects. Sub-pixel by a parabola through the peak."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    A, B = np.fft.fft2(a * win), np.fft.fft2(b * win)
    r = B * np.conj(A)
    r /= np.abs(r) ** power + 1e-9
    c = np.fft.ifft2(r).real
    # contrast may be the other way round in the other light (a dark-field reference): the deepest dip counts too
    iy, ix = np.unravel_index(int(np.argmax(np.abs(c))), c.shape)
    if c[iy, ix] < 0:
        c = -c
    peak = float(c[iy, ix])
    rest = np.roll(np.roll(c, -iy, 0), -ix, 1)
    rest[:3, :3] = rest[:3, -2:] = rest[-2:, :3] = rest[-2:, -2:] = np.nan
    z = (peak - np.nanmedian(rest)) / (1.4826 * np.nanmedian(np.abs(rest - np.nanmedian(rest))) + 1e-12)

    def sub(m, p, q):
        d = m - 2 * p + q
        return 0.0 if d == 0 else 0.5 * (m - q) / d
    dx = ix + sub(c[iy, ix - 1], peak, c[iy, (ix + 1) % w])
    dy = iy + sub(c[iy - 1, ix], peak, c[(iy + 1) % h, ix])
    if dx > w / 2:
        dx -= w
    if dy > h / 2:
        dy -= h
    return np.array([dx, dy]), float(z)


def shifted(a: np.ndarray, d) -> np.ndarray:
    """a moved by d (x, y), Fourier shift (periodic: compare away from the edges)."""
    h, w = a.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (fx * d[0] + fy * d[1]))).real.astype(np.float32)


def match(frame: np.ndarray, patch: np.ndarray, sig: float, kind: str = "map"):
    """frame (grid px) against the reference resampled on the same grid: shift d (the frame really is d further
    in grid px), how far the peak stands out (sigmas), and the NCC of the two after the shift (centre)."""
    gh, gw = frame.shape
    fill = float(np.nanmedian(patch))
    p = np.nan_to_num(patch, nan=fill)
    # band: finer than the frame's lighting (sig), coarser than the pixel noise (1 px)
    a, b = blur(frame, 1.0) - blur(frame, sig), blur(p, 1.0) - blur(p, sig)
    if kind == "design":
        # the marks may look bright, dark, or bright with dark rims: how far from the background, either way
        a = np.abs(a)
        a = blur(a, 1.0) - blur(a, sig)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return None
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    d, peak = phase_shift(a, b)
    sa = shifted(a, d)
    core = (slice(gh // 8, gh - gh // 8), slice(gw // 8, gw - gw // 8))
    ok = ~np.isnan(patch[core])
    if ok.sum() < 64:
        return None
    ncc = abs(float(np.corrcoef(sa[core][ok], b[core][ok])[0, 1]))
    return d, peak, ncc


def frame_rows(ses, pos, infos, ref: Reference, weight: float, pairs: list | None = None):
    """A pin per frame found in the reference: [k, centre x, centre y, target x, target y, weight] (working px).
    The reference is resampled onto the frame's own grid at the reference's resolution, where the solve put the
    frame; both high-passed; phase correlation. Kept if the peak stands out, the two agree after the shift (NCC)
    and the shift is within the stage's reach."""
    s = ses._s
    scale = 2 ** ses.level
    prof = ses.profile
    minv = np.linalg.inv(prof.matrix())
    to_ref = np.linalg.inv(np.vstack([ref.to_stage, [0.0, 0.0, 1.0]]))[:2]
    f = max(1.0, ref.um_per_px / (prof.um_per_px * scale))        # frame px (working level) per grid px
    reach_px = 3.0 * prof.repeatability_um / (prof.um_per_px * scale)
    rows, tried, kept = [], 0, 0
    for k, inf in enumerate(infos):
        if not inf["ready"]:
            continue
        gw, gh = int(inf["w"] / f), int(inf["h"] / f)
        if gw < 24 or gh < 24:
            continue
        tried += 1
        gx, gy = np.meshgrid((np.arange(gw) + 0.5) * f - 0.5, (np.arange(gh) + 0.5) * f - 0.5)
        st = np.stack([gx + pos[k][0], gy + pos[k][1]], -1) * scale @ minv.T      # stage um
        rp = st @ to_ref[:, :2].T + to_ref[:, 2]                                   # reference px
        patch = sample(ref.image, rp[..., 0], rp[..., 1])
        if np.isnan(patch).mean() > 0.2:
            continue
        frame = shrink(s.tile_rgb(k).astype(np.float32).mean(axis=2), gw, gh)
        r = match(frame, patch, max(1.5, min(gw, gh) / 16), ref.kind)
        if r is None:
            continue
        d, z, ncc = r
        d = d * f
        if z < ref.min_z or ncc < ref.min_ncc or np.hypot(*d) > reach_px:
            continue
        kept += 1
        c = np.array([inf["w"] / 2.0, inf["h"] / 2.0])
        t = pos[k] + c + d
        rows.append([k, c[0], c[1], t[0], t[1], weight * ref.weight * min(1.0, 2 * ncc if ref.kind == "design" else ncc)])
        if pairs is not None:
            # for a model to learn what in a frame is lithography: the frame and the drawing where it really is
            gx2, gy2 = gx + d[0], gy + d[1]
            st2 = np.stack([gx2 + pos[k][0], gy2 + pos[k][1]], -1) * scale @ minv.T
            rp2 = st2 @ to_ref[:, :2].T + to_ref[:, 2]
            pairs.append({"frame": frame.astype(np.float16), "label": sample(ref.image, rp2[..., 0], rp2[..., 1]).astype(np.float16),
                          "k": k, "z": z, "ncc": ncc, "um_per_px": ref.um_per_px})
    return rows, {f"{ref.name}_tried": tried, f"{ref.name}_found": kept}
