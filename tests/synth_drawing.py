"""A scan of a sample carrying a lithography drawing: crosses (and blocks standing for their numbers) on bare
substrate with a few clusters of crystals; frames placed by a stage that misses by jitter_px."""
import math

import numpy as np

import synth
from mstitch.drawing import Drawing


def cross_poly(c, arm=5.0, w=0.2):
    x, y = c
    return [x - arm, y, x, y, x, y - arm, x + w, y - arm, x + w, y, x + arm, y, x + arm, y + w, x + w, y + w,
            x + w, y + arm, x, y + arm, x, y + w, x - arm, y + w]


def drawing(n=(10, 10), pitch=30.0, origin=(-120.0, -150.0)):
    polys = []
    for i in range(1, n[0] + 1):
        for j in range(1, n[1] + 1):
            c = (origin[0] + (i - 1) * pitch, origin[1] + (j - 1) * pitch)
            polys.append(cross_poly(c))
            # "numbers": blocks below and left, different per cross
            a = 1.0 + 0.3 * (i % 3)
            polys.append([c[0] - 1, c[1] - 8, c[0] - 1 + a, c[1] - 8, c[0] - 1 + a, c[1] - 6, c[0] - 1, c[1] - 6])
            b = 1.0 + 0.3 * (j % 3)
            polys.append([c[0] - 9, c[1] - 1, c[0] - 7, c[1] - 1, c[0] - 7, c[1] - 1 + b, c[0] - 9, c[1] - 1 + b])
    return Drawing(polys, origin, (pitch, pitch), n)


def scan(dw, nx=6, ny=6, w=640, h=480, overlap=0.5, um_per_px=0.05, jitter_px=12, seed=1, noise=2.0,
         turn_deg=0.7, shift=(8.0, 6.0), clusters=12):
    rng = np.random.default_rng(seed)
    m = synth.stage_matrix(um_per_px, 0.55, True)
    minv = np.linalg.inv(m)
    t = math.radians(turn_deg)
    St = np.array([[math.cos(t), -math.sin(t), shift[0]], [math.sin(t), math.cos(t), shift[1]]])   # stage -> drawing
    step = np.array([w * (1 - overlap), h * (1 - overlap)])
    targets = [minv @ (np.array([i, j]) * step) for j in range(ny) for i in range(nx)]
    margin = 80
    tl = np.array([m @ s - [w / 2, h / 2] for s in targets])
    true_tl = np.round(tl + rng.uniform(-jitter_px, jitter_px, tl.shape))
    off = -true_tl.min(axis=0) + margin
    W = int(np.ceil((true_tl[:, 0] + off[0]).max() + w + margin))
    H = int(np.ceil((true_tl[:, 1] + off[1]).max() + h + margin))
    # world px p <-> stage minv (p - off) <-> drawing St; so px = m St^-1 (X) + off
    Si = np.linalg.inv(St[:, :2])
    A = m @ Si
    px_from_drawing = np.c_[A, off - A @ St[:, 2]]
    metal = dw.raster(px_from_drawing, W, H, supersample=3)
    base = synth.world(W, H, seed)
    yy, xx = np.mgrid[0:H, 0:W]
    keep = np.zeros((H, W), bool)
    for _ in range(clusters):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        keep |= (xx - cx) ** 2 + (yy - cy) ** 2 < (0.06 * W) ** 2
    sample = np.where(keep[..., None], base, np.array((0.47, 0.52, 0.62), np.float32))
    sample = sample * (1 - 0.7 * metal[..., None])                  # marks dark
    vig = synth.vignette(w, h)[..., None]
    frames, raws = [], []
    for k, (s, tt) in enumerate(zip(targets, true_tl)):
        x0, y0 = int(tt[0] + off[0]), int(tt[1] + off[1])
        img = sample[y0:y0 + h, x0:x0 + w] * vig
        img = img + rng.normal(0, noise / 255, img.shape).astype(np.float32)
        px = synth.bayer_rg(np.clip(img, 0, 1), 8)
        meta = {"seq": k, "w": w, "h": h, "fmt": "bayer_rg8", "bits": 8, "codec": "lossless", "raw_bytes": px.nbytes,
                "xyz_um": [float(s[0]), float(s[1]), 0.0], "moving": False}
        frames.append(synth.Frame(meta, synth.pack_lossless(px)))
        raws.append((meta, px))
    scan.raws = raws
    # the truth: frame k's full-res pixel centre (x, y) is at stage minv (true_tl + (x, y)), drawing St(...)
    def drawing_of(k, x, y):
        s_ = minv @ (true_tl[k] + np.array([x, y]))
        return St[:, :2] @ s_ + St[:, 2]
    return frames, m, St, drawing_of
