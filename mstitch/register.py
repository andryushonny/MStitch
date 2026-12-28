r"""Pair registration, in batches on the device.

Convention: the shift s of pair (a, b) is where a pixel of b lies in a: b(x) = a(x + s), i.e. the point at x in b
is at x + s in a.  From the stage: s ~ M_half (stage_b - stage_a).

1. Filtered phase correlation (what the experiments settled on): Tukey window, partial whitening |X|^-alpha with
   alpha = 0.8, Gaussian band-pass exp(-(k/k_hi)^2) (1 - exp(-(k/k_lo)^2)); the peak is searched only within the
   stage's uncertainty around the prediction (the sensor's fixed pattern makes a false peak at zero).
2. Refinement in the scan: the peak of that same correlation to 1/50 px by the upsampled DFT (no iterations, no
   second correlation); rho = normalised correlation of the crops at the measured shift.
   Refinement in the calibrations: ECC (Evangelidis-Psarakis), translation: maximises the zero-mean normalised correlation, so it
   does not depend on brightness or contrast; sub-pixel warps by the Fourier shift theorem, all pairs of a batch
   at once; covariance of s from the normal matrix and the ECC residual.  The same on 3 sub-patches along the overlap gives point correspondences (for the distortion
   terms of the solve).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backend import asnp, asxp, batch_size, xp


@dataclass
class Pair:
    a: int
    b: int
    pred: np.ndarray                     # predicted s (half px)
    s: np.ndarray = None                 # measured s
    cov: np.ndarray = None               # 2x2, half px^2
    psr: float = 0.0
    rho: float = 0.0
    ok: bool = False
    why: str = ""
    sub: list = field(default_factory=list)   # [(xa (2,), s_k (2,), cov_k (2,2))]: point xa in a <-> xa - s_k in b
    peak: tuple = ()                     # peak position in the search window (px), for the summary
    window: np.ndarray = None            # the filtered correlation around the prediction (for the summary)


def find_pairs(pred_pos: np.ndarray, W: int, H: int, min_overlap: float, ids=None) -> list[Pair]:
    """pred_pos: (N, 2) predicted frame offsets in half px (from the stage).  Every two frames that overlap."""
    P = np.asarray(pred_pos, float)
    ids = np.arange(len(P)) if ids is None else np.asarray(ids)
    out = []
    for i in range(len(P)):
        d = P[i + 1:] - P[i]
        ov = np.clip(W - np.abs(d[:, 0]), 0, None) * np.clip(H - np.abs(d[:, 1]), 0, None) / (W * H)
        for j in np.nonzero(ov >= min_overlap)[0]:
            out.append(Pair(int(ids[i]), int(ids[i + 1 + j]), d[j].copy()))
    return out


# ----------------------------------------------------------------------------- crops
def _overlap(shape, s):
    H, W = shape
    dx, dy = int(round(s[0])), int(round(s[1]))
    return ((slice(max(0, dy), min(H, H + dy)), slice(max(0, dx), min(W, W + dx))),
            (slice(max(0, -dy), min(H, H - dy)), slice(max(0, -dx), min(W, W - dx))))


def _crop_shape(shape, s, quant=16, margin=0):
    sa, _ = _overlap(shape, s)
    h, w = sa[0].stop - sa[0].start - 2 * margin, sa[1].stop - sa[1].start - 2 * margin
    return (max(h // quant * quant, 0), max(w // quant * quant, 0))


def _centered(sl: slice, n: int) -> slice:
    o = sl.start + (sl.stop - sl.start - n) // 2
    return slice(o, o + n)


def _crops(fa, fb, s, shape_c):
    sa, sb = _overlap(fa.shape, s)
    ra = (_centered(sa[0], shape_c[0]), _centered(sa[1], shape_c[1]))
    rb = (_centered(sb[0], shape_c[0]), _centered(sb[1], shape_c[1]))
    return fa[ra], fb[rb], np.array([ra[1].start, ra[0].start], float)


# ----------------------------------------------------------------------------- filters
_cache = {}


def _filters(shape, p):
    key = (shape, p.alpha, p.k_lo, p.k_hi, p.tukey, p.ecc_sigma)
    if key not in _cache:
        from scipy.signal.windows import tukey
        h, w = shape
        win = np.outer(tukey(h, p.tukey), tukey(w, p.tukey)).astype(np.float32)
        ky, kx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
        k = np.hypot(kx, ky)
        band = np.exp(-(k / p.k_hi) ** 2) * (1 - np.exp(-(k / p.k_lo) ** 2))
        smooth = np.exp(-2 * (np.pi * p.ecc_sigma) ** 2 * k ** 2)           # Gaussian sigma=ecc_sigma in Fourier
        kyr, kxr = np.meshgrid(np.fft.fftfreq(h), np.fft.rfftfreq(w), indexing="ij")
        smooth_r = np.exp(-2 * (np.pi * p.ecc_sigma) ** 2 * (kxr ** 2 + kyr ** 2))
        _cache[key] = tuple(asxp(v, xp.float32) for v in (win, band, smooth, kx, ky, smooth_r, kxr, kyr))
    return _cache[key]


# ----------------------------------------------------------------------------- 1. phase correlation
def phase_corr(A, B, pred_frac, p, R: int, spectra: bool = False):
    """A, B: (n, h, w) crops (B taken at the integer prediction).  Returns integer peak (n, 2) relative to the
    crop alignment, PSR (n,), the windows (n, 2R+1, 2R+1) for the summary."""
    win, band = _filters(A.shape[1:], p)[:2]
    A = (A - A.mean((1, 2), keepdims=True)) * win
    B = (B - B.mean((1, 2), keepdims=True)) * win
    FA, FB = xp.fft.fft2(A), xp.fft.fft2(B)
    X = FA * xp.conj(FB)
    F = X * band / xp.maximum(xp.abs(X), 1e-12) ** p.alpha
    c = xp.fft.ifft2(F).real
    c = xp.fft.fftshift(c, axes=(1, 2))
    n, h, w = c.shape
    cy, cx = h // 2, w // 2
    win_c = c[:, cy - R:cy + R + 1, cx - R:cx + R + 1]
    flat = win_c.reshape(n, -1)
    k = xp.argmax(flat, 1)
    iy, ix = k // (2 * R + 1), k % (2 * R + 1)
    peak = xp.stack([ix - R, iy - R], 1)
    # PSR: peak vs the rest of the surface (13 x 13 around the peak left out)
    mask = xp.ones((n, h, w), bool)
    yy = (cy + iy - R)[:, None] + xp.arange(-6, 7)[None]
    xx = (cx + ix - R)[:, None] + xp.arange(-6, 7)[None]
    bi = xp.arange(n)[:, None, None]
    mask[bi, xp.clip(yy, 0, h - 1)[:, :, None], xp.clip(xx, 0, w - 1)[:, None, :]] = False
    vals = c.reshape(n, -1)
    m = mask.reshape(n, -1)
    cnt = m.sum(1)
    mu = (vals * m).sum(1) / cnt
    sd = xp.sqrt(((vals - mu[:, None]) ** 2 * m).sum(1) / cnt)
    psr = (flat[xp.arange(n), k] - mu) / xp.maximum(sd, 1e-12)
    if spectra:
        return peak, psr, win_c, F, FA, FB
    return peak, psr, win_c, F


# ----------------------------------------------------------------------------- 2. refinement: upsampled DFT (the scan)
def dft_peak(F, peak, kmax, up=(10, 50)):
    """The peak of the filtered correlation to a fraction of a pixel, without iterating (Guizar-Sicairos, Thurman,
    Fienup 2008): c(d) = sum_k F(k) exp(2 pi i k.d) is evaluated directly on a fine grid of shifts d round the
    integer peak -- two small matrix products instead of a big zero-padded FFT.  The band-pass makes F vanish
    beyond |k| ~ 3 k_hi, so only those frequencies are summed (kmax).
    Two zooms: +-1 px in 1/10 px, then +-0.1 px in 1/50 px; a parabola through the best point and its neighbours.
    F: (n, h, w) filtered cross-power spectrum (unshifted); peak: (n, 2) integer peak (x, y).
    Returns the peak (n, 2), px, as numpy."""
    n, h, w = F.shape
    fy0, fx0 = np.fft.fftfreq(h), np.fft.fftfreq(w)
    jy, jx = np.nonzero(np.abs(fy0) <= kmax)[0], np.nonzero(np.abs(fx0) <= kmax)[0]
    Fc = F[:, asxp(jy)][:, :, asxp(jx)].astype(xp.complex64)
    fy, fx = asxp(fy0[jy], xp.float32), asxp(fx0[jx], xp.float32)
    c0 = asxp(asnp(peak).astype(np.float32))
    bi = xp.arange(n)
    for u, half in ((up[0], 1.0), (up[1], 0.1)):
        d = asxp(np.linspace(-half, half, int(round(2 * half * u)) + 1).astype(np.float32))
        m = int(d.shape[0])
        dy = c0[:, 1, None] + d[None]                                               # (n, m)
        dx = c0[:, 0, None] + d[None]
        Ky = xp.exp((2j * np.pi) * dy[:, :, None] * fy[None, None, :]).astype(xp.complex64)   # (n, m, hk)
        Kx = xp.exp((2j * np.pi) * dx[:, None, :] * fx[None, :, None]).astype(xp.complex64)   # (n, wk, m)
        c = xp.matmul(xp.matmul(Ky, Fc), Kx).real                                    # (n, m_y, m_x)
        j = xp.argmax(c.reshape(n, -1), 1)
        iy, ix = xp.clip(j // m, 1, m - 2), xp.clip(j % m, 1, m - 2)
        cc = c[bi, iy, ix]
        ym, yp = c[bi, iy - 1, ix], c[bi, iy + 1, ix]
        xm, xq = c[bi, iy, ix - 1], c[bi, iy, ix + 1]
        dny, dnx = ym - 2 * cc + yp, xm - 2 * cc + xq
        oy = xp.where(dny < 0, 0.5 * (ym - yp) / xp.where(dny < 0, dny, -1.0), 0.0)
        ox = xp.where(dnx < 0, 0.5 * (xm - xq) / xp.where(dnx < 0, dnx, -1.0), 0.0)
        step = 2 * half / (m - 1)
        c0 = xp.stack([dx[bi, ix] + xp.clip(ox, -1, 1) * step, dy[bi, iy] + xp.clip(oy, -1, 1) * step], 1)
    return asnp(c0).astype(float)


def rho_spectral(FA, FB, p, shape):
    """normalised correlation of the two windowed, zero-mean crops as they are aligned, from their spectra and
    the same smoothing as ECC (Parseval: no transform more): independent of brightness and contrast"""
    S2 = _filters(shape, p)[2] ** 2
    S2 = S2.copy()
    S2[0, 0] = 0
    num = (FA * xp.conj(FB)).real
    ab = (num * S2[None]).sum((1, 2))
    aa = ((FA.real ** 2 + FA.imag ** 2) * S2[None]).sum((1, 2))
    bb = ((FB.real ** 2 + FB.imag ** 2) * S2[None]).sum((1, 2))
    return asnp(ab / xp.sqrt(xp.maximum(aa * bb, 1e-30)))


# ----------------------------------------------------------------------------- 2b. refinement: ECC (calibrations)
def ecc_refine(A, B, f0, masks, p, max_iter=None):
    """ECC (Evangelidis & Psarakis 2008), translation, batched: maximises the zero-mean normalised correlation
    rho = <a, b_p> / (|a| |b_p|) over the shift, b_p(x) = b(x + p_shift).  Invariant to gain and offset by
    construction (both images zero-mean and normalised in the criterion).  Sub-pixel warps by the Fourier shift
    theorem (exact for a band-limited image; masks keep the wrapped border out).
    A, B: (n, h, w) crops aligned by an integer shift; f0: (n, 2) start, as b(x - f) ~ a(x);
    masks: (m, h, w).  Returns f (n, m, 2), cov (n, m, 2, 2) half px^2, rho (n, m)."""
    n, h, w = A.shape
    m = masks.shape[0]
    *_, smooth, kx, ky = _filters((h, w), p)                   # real FFTs: half the work
    tw = 2 * np.pi
    ifft = lambda F: xp.fft.irfft2(F, s=(h, w))
    a = ifft(xp.fft.rfft2(A) * smooth)                         # template, smoothed (as OpenCV's gaussFiltSize)
    FB = xp.fft.rfft2(B) * smooth
    W = masks[None]                                            # (1, m, h, w)
    N = W.sum((2, 3))
    f0 = asxp(f0, xp.float32)
    q = -(f0 if f0.ndim == 3 else xp.repeat(f0[:, None, :], m, 1))   # warp parameter: b(x + q), q = -f
    def zm(v):
        return (v - (v * W).sum((2, 3), keepdims=True) / N[..., None, None]) * W
    ir = zm(a[:, None])
    nir2 = (ir * ir).sum((2, 3))
    for it in range(max_iter or p.ecc_iter):
        ph = xp.exp(1j * tw * (kx[None, None] * q[..., 0, None, None] + ky[None, None] * q[..., 1, None, None]))
        Fw = FB[:, None] * ph
        iw = zm(ifft(Fw))
        Gx = zm(ifft(Fw * (1j * tw * kx)))                      # d b(x+q) / d q_x
        Gy = zm(ifft(Fw * (1j * tw * ky)))
        Qxx, Qxy, Qyy = (Gx * Gx).sum((2, 3)), (Gx * Gy).sum((2, 3)), (Gy * Gy).sum((2, 3))
        det = xp.maximum(Qxx * Qyy - Qxy ** 2, 1e-20)
        def qinv(vx, vy):
            return (Qyy * vx - Qxy * vy) / det, (-Qxy * vx + Qxx * vy) / det
        rx, ry = (Gx * ir).sum((2, 3)), (Gy * ir).sum((2, 3))       # G^T i_r
        wx, wy = (Gx * iw).sum((2, 3)), (Gy * iw).sum((2, 3))       # G^T i_w
        ux, uy = qinv(wx, wy)
        vx, vy = qinv(rx, ry)
        num = (iw * iw).sum((2, 3)) - (wx * ux + wy * uy)
        den = (ir * iw).sum((2, 3)) - (rx * ux + ry * uy)
        lam = xp.where(den > 0, num / xp.maximum(den, 1e-20), 1.0)  # ECC's photometric factor lambda
        ex, ey = lam * rx - wx, lam * ry - wy                       # G^T (lambda i_r - i_w)
        dx, dy = qinv(ex, ey)
        q = q + xp.stack([dx, dy], -1)
        if float(xp.abs(xp.stack([dx, dy])).max()) < 1e-3:
            break
    ph = xp.exp(1j * tw * (kx[None, None] * q[..., 0, None, None] + ky[None, None] * q[..., 1, None, None]))
    iw = zm(ifft(FB[:, None] * ph))
    niw2 = (iw * iw).sum((2, 3))
    rho = (ir * iw).sum((2, 3)) / xp.sqrt(xp.maximum(nir2 * niw2, 1e-20))
    # covariance of q from the normal matrix and the ECC residual (template scaled to the warped image)
    lam = (ir * iw).sum((2, 3)) / xp.maximum(nir2, 1e-20)
    e = iw - lam[..., None, None] * ir
    s2 = (e * e).sum((2, 3)) / xp.maximum(N - 3, 1)
    kappa = 4 * np.pi * (p.ecc_sigma ** 2 + 0.5)                # correlated residuals: effective samples / N
    inv = xp.stack([xp.stack([Qyy, -Qxy], -1), xp.stack([-Qxy, Qxx], -1)], -2) / det[..., None, None]
    cov = inv * (s2 * kappa)[..., None, None]
    return -q, cov, rho


def _masks(h, w, K, border):
    """the full overlap, then about K sub-patches on a 2-D grid over it (points spread over the overlap in both
    directions: the distortion terms need them)"""
    base = np.zeros((h, w), np.float32)
    base[border:h - border, border:w - border] = 1
    ms = [base]
    if K > 1:
        ny = max(1, int(round(np.sqrt(K * h / w))))
        nx = max(1, int(np.ceil(K / ny)))
        ey = np.linspace(border, h - border, ny + 1).astype(int)
        ex = np.linspace(border, w - border, nx + 1).astype(int)
        for j in range(ny):
            for i in range(nx):
                if ey[j + 1] - ey[j] < 24 or ex[i + 1] - ex[i] < 24:
                    continue
                mk = np.zeros_like(base)
                mk[ey[j]:ey[j + 1], ex[i]:ex[i + 1]] = 1
                ms.append(mk)
    return ms


# ----------------------------------------------------------------------------- driver
def register_pairs(pairs: list[Pair], frames, p, R: int, progress=None, refine: str = "ecc") -> list[Pair]:
    """frames: callable id -> 2-D array (device or host, half-size grey, corrected).  Fills pair.s etc.
    refine="dft": the scan -- one filtered phase correlation per pair, its peak to 1/50 px by the upsampled DFT,
    the similarity at that shift; no second correlation, no iterations.  refine="ecc": the calibrations -- ECC
    on the whole overlap and on p.subpatches sub-patches (point correspondences for the distortion)."""
    if not pairs:
        return pairs
    shape0 = None
    groups: dict = {}
    for k, pr in enumerate(pairs):
        if shape0 is None:
            shape0 = tuple(frames(pr.a).shape)
        sc = _crop_shape(shape0, pr.pred)
        if min(sc) < 48:
            pr.ok, pr.why = False, "overlap too small"
            continue
        groups.setdefault(sc, []).append(k)
    done = 0
    for sc, ks in groups.items():
        nb = batch_size(sc[0] * sc[1] * 4 * 40)
        for i0 in range(0, len(ks), nb):
            kk = ks[i0:i0 + nb]
            A, B, org = [], [], []
            for k in kk:
                pr = pairs[k]
                a, b, o = _crops(asxp(frames(pr.a), xp.float32), asxp(frames(pr.b), xp.float32), pr.pred, sc)
                A.append(a); B.append(b); org.append(o)
            A, B = xp.stack(A), xp.stack(B)
            pred = np.array([pairs[k].pred for k in kk])
            frac = pred - np.round(pred)
            peak, psr, winc, F = phase_corr(A, B, frac, p, R)
            if refine == "dft":
                _dft_pairs(pairs, kk, A, B, F, peak, psr, winc, pred, shape0, sc, p, R, frames)
                done += len(kk)
                if progress:
                    progress(done, len(pairs))
                continue
            peak = asnp(peak).astype(float)
            # second crop at the found integer shift, then refine the fraction
            s_int = np.round(pred) + peak
            # the overlap at the found shift (can be smaller than at the prediction): one common crop size
            shp = np.array([_crop_shape(shape0, si) for si in s_int])
            sc2 = (int(min(shp[:, 0].min(), sc[0])), int(min(shp[:, 1].min(), sc[1])))
            if min(sc2) < 48:
                small = [t for t in range(len(kk)) if min(shp[t]) < 48]
                for t in small:
                    pairs[kk[t]].ok, pairs[kk[t]].why = False, "overlap too small at the found shift"
                keep = [t for t in range(len(kk)) if min(shp[t]) >= 48]
                if not keep:
                    continue
                kk = [kk[t] for t in keep]; s_int = s_int[keep]; peak = peak[keep]
                psr, winc = psr[asxp(np.array(keep))], winc[asxp(np.array(keep))]
                sc2 = (int(min(shp[keep, 0].min(), sc[0])), int(min(shp[keep, 1].min(), sc[1])))
            A2, B2 = [], []
            for k, si in zip(kk, s_int):
                a, b, _ = _crops(asxp(frames(pairs[k].a), xp.float32), asxp(frames(pairs[k].b), xp.float32), si, sc2)
                A2.append(a); B2.append(b)
            A2, B2 = xp.stack(A2), xp.stack(B2)
            border = 6
            ms = _masks(sc2[0], sc2[1], p.subpatches, border)
            # the whole overlap first, then the sub-patches from there (a few iterations each)
            f1, c1, r1 = ecc_refine(A2, B2, np.zeros((len(kk), 2)), asxp(ms[0][None]), p)
            if len(ms) > 1:
                f0s = xp.repeat(f1, len(ms) - 1, 1)
                f2, c2, r2 = ecc_refine(A2, B2, f0s, asxp(np.stack(ms[1:])), p, max_iter=6)
                f, cov, rho = xp.concatenate([f1, f2], 1), xp.concatenate([c1, c2], 1), xp.concatenate([r1, r2], 1)
            else:
                f, cov, rho = f1, c1, r1
            f, cov, rho, psr = asnp(f), asnp(cov), asnp(rho), asnp(psr)
            winc = asnp(winc)
            for t, k in enumerate(kk):
                pr = pairs[k]
                pr.s = s_int[t] + f[t, 0]
                pr.cov = cov[t, 0].astype(float)
                pr.psr, pr.rho = float(psr[t]), float(rho[t, 0])
                pr.peak = (float(peak[t, 0]), float(peak[t, 1]), float(winc[t].max()))
                pr.window = winc[t].astype(np.float32)
                # sub-patch correspondences: centre of patch k in the a-crop -> in a's frame coordinates
                _, _, oa = _crops(np.empty(shape0), np.empty(shape0), s_int[t], sc2)
                pr.sub = []
                for j in range(1, len(ms)):
                    yy, xx = np.nonzero(ms[j])
                    xa = oa + np.array([xx.mean(), yy.mean()])
                    pr.sub.append((xa, s_int[t] + f[t, j], cov[t, j].astype(float)))
                bad = []
                if pr.psr < p.min_psr:
                    bad.append(f"PSR {pr.psr:.0f}")
                if pr.rho < p.min_rho:
                    bad.append(f"rho {pr.rho:.2f}")
                if np.any(np.abs(peak[t]) >= R):
                    bad.append("peak at the window edge")
                if np.any(np.abs(f[t, 0]) > 1.5) or not np.all(np.isfinite(pr.s)):
                    bad.append("refinement ran away")
                pr.ok, pr.why = not bad, ", ".join(bad)
            done += len(kk)
            if progress:
                progress(done, len(pairs))
    return pairs


def _dft_pairs(pairs, kk, A, B, F, peak, psr, winc, pred, shape0, sc, p, R, frames):
    """the scan's refinement.  1: the peak of the filtered correlation of the crops at the prediction, to 1/50 px
    (upsampled DFT).  2: the crops again at that shift rounded, A moved by the remaining fraction (Fourier shift),
    the filtered correlation once more: what is left is the bias of step 1 (the crops' windows did not move with
    the content); its peak, again to 1/50 px, is added.  rho: normalised correlation at the final shift.
    sigma of s: one number for every pair (p.pair_sigma_px); the solve scales it to what the residuals show."""
    kmax = min(0.5, 3 * p.k_hi)
    pki = asnp(peak).astype(float)
    s1 = np.round(pred) + dft_peak(F, peak, kmax)
    psr, winc = asnp(psr), asnp(winc)
    # step 2, one crop size for the batch (the overlap at the found shift)
    s_int = np.round(s1)
    shp = np.array([_crop_shape(shape0, si) for si in s_int])
    sc2 = (int(min(shp[:, 0].min(), sc[0])), int(min(shp[:, 1].min(), sc[1])))
    s = s1.copy()
    rho = np.zeros(len(kk))
    if min(sc2) >= 48:
        A2, B2 = [], []
        for k, si in zip(kk, s_int):
            a, b, _ = _crops(asxp(frames(pairs[k].a), xp.float32), asxp(frames(pairs[k].b), xp.float32), si, sc2)
            A2.append(a); B2.append(b)
        A2, B2 = xp.stack(A2), xp.stack(B2)
        f1 = s1 - s_int
        kx, ky = _filters(sc2, p)[3:5]
        ff = asxp(f1.astype(np.float32))
        ph = xp.exp((2j * np.pi) * (kx[None] * ff[:, 0, None, None] + ky[None] * ff[:, 1, None, None]))
        A2s = xp.fft.ifft2(xp.fft.fft2(A2) * ph).real.astype(xp.float32)
        pk2, _, _, F2, FA2, FB2 = phase_corr(A2s, B2, None, p, 2, spectra=True)
        d = dft_peak(F2, pk2, kmax)
        ok2 = np.all(np.abs(d) < 0.5, 1)
        s = np.where(ok2[:, None], s_int + f1 + d, s1)
        rho = rho_spectral(FA2, FB2, p, sc2)
    cov = np.eye(2) * p.pair_sigma_px ** 2
    for t, k in enumerate(kk):
        pr = pairs[k]
        pr.s = s[t]
        pr.cov = cov.copy()
        pr.psr, pr.rho = float(psr[t]), float(rho[t])
        pr.peak = (float(pki[t, 0]), float(pki[t, 1]), float(winc[t].max()))
        pr.window = winc[t].astype(np.float32)
        pr.sub = []
        bad = []
        if min(shp[t]) < 48:
            bad.append("overlap too small at the found shift")
        if pr.psr < p.min_psr:
            bad.append(f"PSR {pr.psr:.0f}")
        if pr.rho < p.min_rho:
            bad.append(f"rho {pr.rho:.2f}")
        if np.any(np.abs(pki[t]) >= R):
            bad.append("peak at the window edge")
        if not np.all(np.isfinite(pr.s)) or np.any(np.abs(s[t] - np.round(pred[t]) - pki[t]) > 1.5):
            bad.append("sub-pixel peak ran away")
        pr.ok, pr.why = not bad, ", ".join(bad)
