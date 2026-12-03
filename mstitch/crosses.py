r"""Crosses of the substrate's lattice: found in every frame (batched on the device), centred to a fraction of a
pixel (the two arms fitted as lines), then accepted only if they sit on one lattice with the drawing's pitch.

Lattices (from the DXF): el56 (e-beam) pitch 90 um, cross 10 um, arm 0.2 um (drawn with its centre at +0.1, +0.1);
opt30 (optical) pitch 200 um, cross 10 um, arm 2 um.

Why it is robust against the things on real frames (labels next to every cross, hairs, dust, crystals):
1. a candidate needs BOTH arms: the minimum of the horizontal- and the vertical-bar correlation, so a label, a
   hair or a scratch (one direction) does not pass;
2. after the first solve every candidate is put into the drawing's coordinates and must land on a node of one
   lattice (within lattice_tol_frac of the pitch); a dust speck or a label does not;
3. every cross is seen in 1-4 frames: the observations of one node must agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backend import asnp, asxp, batch_size, ndi, xp

LATTICES = {
    "el56": dict(name="e-beam 56x56", pitch=90.0, size=10.0, arm=0.2, n=56, offset=(0.1, 0.1),
                 first=(-2528.14, -2436.4)),
    "opt30": dict(name="optical 30x30", pitch=200.0, size=10.0, arm=2.0, n=30, offset=(0.0, 0.0),
                  first=(-3372.4, -3364.48)),
}


@dataclass
class Cross:
    frame: int
    q: np.ndarray            # centre, half px (corrected frame)
    sigma: float             # half px
    score: float
    flags: str = ""
    idx: tuple = None        # lattice node (relative), set by assign()
    resid: np.ndarray = None # um, after the solve
    hold: bool = False       # kept out of the solve (validation)
    use: bool = True


def _bar_templates(size_px: float, arm_px: float):
    L = int(np.ceil(size_px)) | 1
    pad = 6
    n = L + 2 * pad
    c = n // 2
    yy, xx = np.mgrid[:n, :n] - c
    w = max(arm_px, 1.6) / 2
    h = (np.abs(yy) <= w) & (np.abs(xx) <= L / 2)
    v = (np.abs(xx) <= w) & (np.abs(yy) <= L / 2)
    out = []
    for m in (h | v, h, v):
        t = ndi.gaussian_filter(asxp(m.astype(np.float32)), 1.0)
        out.append(asnp(t))
    return out, n


def _ncc_maps(G, T):
    """normalised cross-correlation of every frame in G (n, H, W) with template T (t, t), same size output"""
    n, H, Wd = G.shape
    t = T.shape[0]
    Tz = T - T.mean()
    Tz = Tz / np.sqrt((Tz ** 2).sum())
    pad = np.zeros((H, Wd), np.float32)
    pad[:t, :t] = Tz[::-1, ::-1]
    pad = np.roll(pad, (-(t // 2), -(t // 2)), (0, 1))
    FT = xp.fft.rfft2(asxp(pad))
    num = xp.fft.irfft2(xp.fft.rfft2(G) * FT, s=(H, Wd))
    mu = ndi.uniform_filter(G, size=(1, t, t))
    mu2 = ndi.uniform_filter(G * G, size=(1, t, t))
    sd = xp.sqrt(xp.maximum(mu2 - mu * mu, 1e-12) * t * t)
    return num / sd


def detect(frames, ids, A_half: np.ndarray, lattice: str, p, polarity: int = 0) -> tuple[list[Cross], int]:
    """frames: id -> corrected half-size grey.  A_half: drawing um -> half px (2x2).  polarity: -1 dark crosses,
    +1 bright, 0 find out.  Returns candidates (not yet checked against the lattice) and the polarity."""
    L = LATTICES[lattice]
    s = float(np.sqrt(abs(np.linalg.det(A_half))))            # half px per um
    (Tc, Th, Tv), tsz = _bar_templates(L["size"] * s, L["arm"] * s)
    H, Wd = frames(ids[0]).shape
    nb = batch_size(H * Wd * 4 * 14, cap=16)
    cands = {+1: [], -1: []}
    for i0 in range(0, len(ids), nb):
        kk = ids[i0:i0 + nb]
        G = xp.stack([asxp(frames(k), xp.float32) for k in kk])
        G = G - ndi.gaussian_filter(G, (0, 3 * tsz, 3 * tsz))
        Rc, Rh, Rv = (_ncc_maps(G, T) for T in (Tc, Th, Tv))
        for pol in (+1, -1) if polarity == 0 else (polarity,):
            sc = xp.minimum(pol * Rh, pol * Rv)
            sc = xp.where(pol * Rc > p.cross_thr, sc, 0)
            mx = ndi.maximum_filter(sc, size=(1, tsz, tsz))
            keep = (sc == mx) & (sc > p.cross_thr)
            b = int(tsz // 2 + 2)
            keep[:, :b] = False; keep[:, -b:] = False; keep[:, :, :b] = False; keep[:, :, -b:] = False
            fi, yy, xx = (asnp(v) for v in xp.nonzero(keep))
            vals = asnp(sc[keep])
            for f, y, x, v in zip(fi, yy, xx, vals):
                cands[pol].append((kk[f], float(x), float(y), float(v)))
    if polarity == 0:
        polarity = +1 if sum(c[3] for c in cands[+1]) > sum(c[3] for c in cands[-1]) else -1
    out = []
    for k, x, y, v in cands[polarity]:
        q, sig, fl = centre(frames(k), np.array([x, y]), L["size"] * s, L["arm"] * s, polarity)
        if q is not None:
            out.append(Cross(k, q, sig, v, fl))
    return out, polarity


def centre(g, q0, size_px, arm_px, polarity, iters=2):
    """sub-pixel centre: centroids of the profiles across each arm (centre zone left out) fitted by a line per arm,
    the lines intersected.  sigma from the line fits; 'asym' if the two halves of an arm disagree."""
    g = asnp(g).astype(np.float64)
    Lh = int(round(size_px / 2))
    wz = int(np.ceil(max(arm_px, 1.6))) + 2           # centre zone left out
    band = int(np.ceil(max(arm_px, 1.6) / 2)) + 3     # rows/cols across the arm used for the centroid
    q = np.asarray(q0, float)
    flags = ""
    for _ in range(iters):
        cx, cy = int(round(q[0])), int(round(q[1]))
        r = Lh + band + 2
        if cx - r < 0 or cy - r < 0 or cx + r + 1 > g.shape[1] or cy + r + 1 > g.shape[0]:
            return None, np.inf, "edge"
        P = g[cy - r:cy + r + 1, cx - r:cx + r + 1]
        bg = np.median(np.concatenate([P[0], P[-1], P[:, 0], P[:, -1]]))
        D = np.clip((bg - P) if polarity < 0 else (P - bg), 0, None)
        o = r                                          # centre index in P
        lines = []
        for axis in (0, 1):                            # 0: horizontal arm (profile along y), 1: vertical arm
            ts, cs, ws, side = [], [], [], []
            for t in list(range(-Lh + 1, -wz + 1)) + list(range(wz, Lh)):
                if axis == 0:
                    prof = D[o - band:o + band + 1, o + t]
                else:
                    prof = D[o + t, o - band:o + band + 1]
                sw = prof.sum()
                if sw <= 0:
                    continue
                u = np.arange(-band, band + 1)
                ts.append(t); cs.append((u * prof).sum() / sw); ws.append(sw); side.append(t > 0)
            if len(ts) < 4:
                return None, np.inf, "no arm"
            ts, cs, ws, side = map(np.array, (ts, cs, ws, side))
            Aw = np.column_stack([np.ones_like(ts), ts]) * np.sqrt(ws)[:, None]
            coef, *_ = np.linalg.lstsq(Aw, cs * np.sqrt(ws), rcond=None)
            res = cs - (coef[0] + coef[1] * ts)
            sig = np.sqrt(np.sum(ws * res ** 2) / ws.sum() / max(len(ts) - 2, 1))
            # the two halves of the arm: their intercepts at the centre
            hl = [np.polyfit(ts[sd], cs[sd], 1, w=np.sqrt(ws[sd]))[1] if sd.sum() >= 3 else np.nan
                  for sd in (side, ~side)]
            if np.isfinite(hl).all() and abs(hl[0] - hl[1]) > 0.3 + 4 * sig:
                flags = "asym"
            lines.append((coef, sig))
        (ah, bh), sh = lines[0]                        # horizontal arm: y = ah + bh x
        (av, bv), sv = lines[1]                        # vertical arm:   x = av + bv y
        x = (av + bv * ah) / (1 - bv * bh)
        y = ah + bh * x
        q = np.array([cx + x, cy + y])
    return q, float(np.hypot(sh, sv)), flags


# ----------------------------------------------------------------------------- lattice
def assign(W_um: np.ndarray, pitch: float, tol: float):
    """W_um: (n, 2) candidate positions in drawing-aligned um.  Finds the lattice offset O (circular mean, then
    median), the node of every candidate and whether it is on the lattice.  Returns O, idx (n, 2) int, resid
    (n, 2) um, ok (n,)."""
    W_um = np.asarray(W_um, float)
    ph = np.exp(2j * np.pi * W_um / pitch)
    O = np.angle(ph.mean(0)) / (2 * np.pi) * pitch
    for _ in range(3):
        idx = np.round((W_um - O) / pitch).astype(int)
        resid = W_um - O - idx * pitch
        ok = np.hypot(*resid.T) < tol
        if ok.sum() == 0:
            break
        O = O + np.median(resid[ok], 0)
    idx = np.round((W_um - O) / pitch).astype(int)
    resid = W_um - O - idx * pitch
    return O, idx, resid, np.hypot(*resid.T) < tol
