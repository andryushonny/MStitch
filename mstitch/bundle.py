"""All frames placed at once in the drawing's coordinates: one least-squares problem over every frame, the
camera, and the stage.

Unknowns: q_k, where frame k's pixel (0, 0) is in the drawing (um); L, the camera (frame px -> drawing um): a
scale and a turn, L = [[a, -b], [b, a]] F with F its known mirror (square pixels: no shear), measured against
the drawing, whose crosses are true to nanometres; S, the stage's 2x3 (stage um -> drawing um). Every equation
is linear in them:

    cross (i, j) seen at pixel u of frame k:      q_k + L u = X_ij                  (sigma: the finder's, ~0.5 px)
    overlap of frames a, b found at shift t:      q_b - q_a - L t = 0               (sigma: 0.1 px / ncc^2)
    where the stage says frame k's centre c is:   q_k + L c - S s_k = 0             (sigma: the stage's repeatability)

Solved by conjugate gradients on the normal equations (sparse: a frame touches its neighbours only), sightings
far off the rest dropped (5 sigma, the sigma measured). How true it is, honestly: the crosses are held out a
fifth at a time, the rest solved again, and each held-out cross predicted from its frames alone (`loo`): that
is how far a point of the map can be from where the drawing has it.

numpy only."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Rows:
    """equations: up to 6 unknowns each (index, coefficient), right-hand side, sigma, kind"""
    idx: list = field(default_factory=list)
    coef: list = field(default_factory=list)
    rhs: list = field(default_factory=list)
    sig: list = field(default_factory=list)
    kind: list = field(default_factory=list)        # 0 cross, 1 overlap, 2 stage
    tag: list = field(default_factory=list)         # cross: sighting index; overlap: edge index; stage: frame

    def add(self, idx, coef, rhs, sig, kind, tag):
        idx = list(idx) + [0] * (6 - len(idx))
        coef = list(coef) + [0.0] * (6 - len(coef))
        self.idx.append(idx), self.coef.append(coef), self.rhs.append(rhs), self.sig.append(sig)
        self.kind.append(kind), self.tag.append(tag)

    def arrays(self):
        return (np.array(self.idx, np.int64), np.array(self.coef, float), np.array(self.rhs, float),
                np.array(self.sig, float), np.array(self.kind, int), np.array(self.tag, int))


def _cg(idx, coef, w, rhs, n, x0=None, tol=1e-13, maxit=20000):
    """min sum w (A x - rhs)^2 by conjugate gradients on A^T W A x = A^T W rhs, Jacobi preconditioned"""
    def A(x):
        return (coef * x[idx]).sum(axis=1)

    def At(y):
        return np.bincount(idx.ravel(), (coef * y[:, None]).ravel(), minlength=n)

    diag = np.bincount(idx.ravel(), (coef ** 2 * w[:, None]).ravel(), minlength=n)
    diag[diag <= 0] = 1.0
    b = At(w * rhs)
    x = np.zeros(n) if x0 is None else x0.copy()
    r = b - At(w * A(x))
    z = r / diag
    p = z.copy()
    rz = r @ z
    bn = np.linalg.norm(b) + 1e-300
    for _ in range(maxit):
        Ap = At(w * A(p))
        a = rz / (p @ Ap)
        x += a * p
        r -= a * Ap
        if np.linalg.norm(r) < tol * bn:
            break
        z = r / diag
        rz2 = r @ z
        p = z + (rz2 / rz) * p
        rz = rz2
    return x


@dataclass
class Result:
    q: np.ndarray                 # Nx2: frame k's pixel (0, 0) in the drawing (um)
    L: np.ndarray                 # 2x2: frame px -> drawing um
    S: np.ndarray                 # 2x3: stage um -> drawing um
    used: np.ndarray              # per sighting: kept
    resid_um: np.ndarray          # per sighting: drawing - prediction (um), NaN if dropped
    edge_resid_um: np.ndarray     # per edge (rows used): residual length, NaN if not used
    loo_um: np.ndarray            # per cross (node): held out, how far its frames put it from the drawing
    loo_nodes: np.ndarray         # Mx2 (i, j) of loo_um
    stats: dict


def solve(n_frames, sizes, stage_c, edges, sightings, nodes_xy, ready, sig_cross_px, upp, repeat_um,
          L0, folds: int = 5) -> Result | None:
    """n_frames; sizes Nx2 (w, h px); stage_c Nx2 stage um of each frame's centre; edges: dict i, j, t (px,
    j - i), ncc, used; sightings: Kx3 (frame, u, v) px; nodes_xy: Kx2 the drawing's place of each sighting's
    cross; ready: bool N; L0: 2x2 a first guess of the camera (only to scale sigmas)."""
    N = n_frames
    nq = 2 * N
    iL = nq            # a, b of the camera
    iS = nq + 2        # s00 s01 s02 s10 s11 s12
    nun = nq + 8
    f = -1.0 if np.linalg.det(L0) < 0 else 1.0     # the camera's mirror (y), from the first guess

    def Lab(xx):
        return np.array([[xx[iL], -xx[iL + 1]], [xx[iL + 1], xx[iL]]]) @ np.diag([1.0, f])

    def lx(u, v):
        """x row of L (u, v): a u - b f v ; y row: b u + a f v"""
        return [u, -f * v], [f * v, u]
    sightings = np.asarray(sightings, float).reshape(-1, 3)
    nodes_xy = np.asarray(nodes_xy, float).reshape(-1, 2)
    node_key = np.round(nodes_xy, 3)
    uniq, node_of = np.unique(node_key, axis=0, return_inverse=True)
    node_of = node_of.ravel()
    if len(uniq) < 3:
        return None
    sc = np.sqrt(abs(np.linalg.det(L0)))                     # um per px, roughly

    # overlaps the stage disowns: a pair over bare substrate "found" on noise holds its frames together firmly
    # and, with nothing else to say otherwise, carries them off; its shift against what the stage says is out
    # of all proportion to the others'
    eu = np.asarray(edges["used"]).astype(bool).copy()
    dev = np.full(len(eu), np.nan)
    if "pred" in edges:
        dev = np.hypot(*((np.asarray(edges["t"]) - np.asarray(edges["pred"])) @ L0.T).T)
        m = eu & np.isfinite(dev)
        if m.sum() >= 8:
            d0 = dev[m] - np.median(dev[m])
            lim = np.median(dev[m]) + max(6 * 1.4826 * np.median(np.abs(d0)), 3 * repeat_um)
            eu &= ~(dev > lim)
    dropped_stage = int(np.asarray(edges["used"]).astype(bool).sum() - eu.sum())

    def rows_for(skip_nodes=()):
        R = Rows()
        skip = set(skip_nodes)
        for s, (k, u, v) in enumerate(sightings):
            if node_of[s] in skip:
                continue
            k = int(k)
            X = nodes_xy[s]
            sg = sig_cross_px * sc
            cx_, cy_ = lx(u, v)
            R.add([2 * k, iL, iL + 1], [1.0] + cx_, X[0], sg, 0, s)
            R.add([2 * k + 1, iL, iL + 1], [1.0] + cy_, X[1], sg, 0, s)
        for e in range(len(edges["i"])):
            if not eu[e]:
                continue
            a, b = int(edges["i"][e]), int(edges["j"][e])
            if not (ready[a] and ready[b]):
                continue
            t = edges["t"][e]
            sg = 0.1 * sc / max(float(edges["ncc"][e]), 0.2) ** 2
            cx_, cy_ = lx(t[0], t[1])
            R.add([2 * b, 2 * a, iL, iL + 1], [1.0, -1.0, -cx_[0], -cx_[1]], 0.0, sg, 1, e)
            R.add([2 * b + 1, 2 * a + 1, iL, iL + 1], [1.0, -1.0, -cy_[0], -cy_[1]], 0.0, sg, 1, e)
        for k in range(N):
            if not ready[k]:
                continue
            c = (sizes[k] - 1) / 2.0
            s_ = stage_c[k]
            cx_, cy_ = lx(c[0], c[1])
            R.add([2 * k, iL, iL + 1, iS, iS + 1, iS + 2], [1.0] + cx_ + [-s_[0], -s_[1], -1.0], 0.0, repeat_um, 2, k)
            R.add([2 * k + 1, iL, iL + 1, iS + 3, iS + 4, iS + 5], [1.0] + cy_ + [-s_[0], -s_[1], -1.0], 0.0,
                  repeat_um, 2, k)
        return R.arrays()

    def fit(idx, coef, rhs, sig, kind, tag, x0=None):
        keep = np.ones(len(rhs), bool)
        gone = np.zeros(len(rhs), bool)                 # overlaps the stage disowned: out for good
        x = x0
        for _ in range(12):
            w = np.where(keep, 1.0 / sig ** 2, 0.0)
            x = _cg(idx, coef, w, rhs, nun, x)
            r = rhs - (coef * x[idx]).sum(axis=1)
            z = np.abs(r) / sig
            new = ~gone
            # a frame carried far from where the stage put it (stage rows: its residual, against the others'):
            # its overlap that disagrees most with the stage goes, then solved again
            st_ = (kind == 2)
            if st_.sum() >= 8:
                rs = r[st_]
                fr = tag[st_]
                per = np.array([np.hypot(*rs[fr == k]) for k in np.unique(fr)])
                ks = np.unique(fr)
                lim = np.median(per) + max(6 * 1.4826 * np.median(np.abs(per - np.median(per))), 3 * repeat_um)
                worst = ks[np.argmax(per)]
                if per.max() > lim:
                    # what holds it there: its overlaps and its crosses; the one the stage disowns most goes
                    Lc, Sc = Lab(x), x[iS:iS + 6].reshape(2, 3)
                    best_dev, best_rows = -1.0, None
                    mine_e = np.flatnonzero((np.asarray(edges["i"]) == worst) | (np.asarray(edges["j"]) == worst))
                    for e in mine_e:
                        rws = (kind == 1) & (tag == e) & keep
                        if rws.any() and np.isfinite(dev[e]) and dev[e] > best_dev:
                            best_dev, best_rows = dev[e], rws
                    c = (sizes[worst] - 1) / 2.0
                    for sgt in np.flatnonzero(sightings[:, 0] == worst):
                        rws = (kind == 0) & (tag == sgt) & keep
                        if not rws.any():
                            continue
                        dv = float(np.hypot(*(Sc[:, :2] @ stage_c[worst] + Sc[:, 2] + Lc @ (sightings[sgt][1:] - c)
                                               - nodes_xy[sgt])))
                        if dv > best_dev:
                            best_dev, best_rows = dv, rws
                    if best_rows is not None:
                        gone |= best_rows
                        new &= ~gone
            for kd in (0, 1):
                m = (kind == kd) & keep
                if m.sum() < 4:
                    continue
                med = np.median(z[m])
                lim = max(5.0, 5 * 1.4826 * med)
                # a sighting / overlap goes whole (both its rows)
                bad_tags = np.unique(tag[(kind == kd) & (z > lim)])
                new &= ~((kind == kd) & np.isin(tag, bad_tags))
            if (new == keep).all():
                break
            keep = new
        return x, keep, r

    idx, coef, rhs, sig, kind, tag = rows_for()
    x, keep, r = fit(idx, coef, rhs, sig, kind, tag)
    q = x[:nq].reshape(N, 2)
    L = Lab(x)
    S = x[iS:iS + 6].reshape(2, 3)
    K = len(sightings)
    used = np.zeros(K, bool)
    resid = np.full((K, 2), np.nan)
    for s in range(K):
        m = (kind == 0) & (tag == s)
        if m.any() and keep[m].all():
            used[s] = True
            resid[s] = r[m]
    erows = (kind == 1) & keep
    eres = np.full(len(edges["i"]), np.nan)
    if erows.any():
        et = tag[erows]
        er = r[erows]
        for e in np.unique(et):
            eres[e] = float(np.hypot(*er[et == e][:2])) if (et == e).sum() >= 2 else np.nan

    # held out a fifth of the crosses at a time: each predicted by its frames, placed by everything else
    order = np.random.default_rng(0).permutation(len(uniq))
    loo = np.full(len(uniq), np.nan)
    if len(uniq) >= 5:
        for fold in range(min(folds, len(uniq))):
            out = order[fold::folds]
            i2, c2, r2, s2, k2, t2 = rows_for(out)
            # keep the same sightings / overlaps out as the full fit did
            x2, kp2, rr2 = fit(i2, c2, r2, s2, k2, t2, x)
            import os
            if os.environ.get("MSTITCH_DEBUG"):
                print("fold", fold, "out", out, "kept", [int((kp2 & (k2 == kd)).sum()) for kd in (0, 1, 2)],
                      "of", [int((k2 == kd).sum()) for kd in (0, 1, 2)], "L", Lab(x2).round(5).tolist(), "vs", L.round(5).tolist(),
                      "max cross resid", float(np.abs(rr2[(k2 == 0) & kp2]).max()) if ((k2 == 0) & kp2).any() else None)
            q2 = x2[:nq].reshape(N, 2)
            L2 = Lab(x2)
            for nd in out:
                ss = np.flatnonzero((node_of == nd) & used)
                if not len(ss):
                    continue
                pred = np.array([q2[int(sightings[s][0])] + L2 @ sightings[s][1:] for s in ss])
                loo[nd] = float(np.hypot(*(pred.mean(axis=0) - uniq[nd])))
    det = np.linalg.det(L)
    sv = np.linalg.svd(L, compute_uv=False)
    stats = {
        "crosses": int(len(uniq)), "sightings": int(K), "overlaps_disowned_by_stage": dropped_stage, "sightings_used": int(used.sum()),
        "cross_rms_um": float(np.sqrt(np.nanmean((resid ** 2).sum(axis=1)))) if used.any() else None,
        "overlap_rms_um": float(np.sqrt(np.nanmean(eres ** 2))) if np.isfinite(eres).any() else None,
        "loo_rms_um": float(np.sqrt(np.nanmean(loo ** 2))) if np.isfinite(loo).any() else None,
        "loo_max_um": float(np.nanmax(loo)) if np.isfinite(loo).any() else None,
        "loo_median_um": float(np.nanmedian(loo)) if np.isfinite(loo).any() else None,
        "camera_um_per_px": float(np.sqrt(abs(det))), "camera_mirrored": bool(det < 0),
        "camera_turn_deg": float(np.degrees(np.arctan2(x[iL + 1], x[iL]))),
        "stage_rms_um": float(np.sqrt(np.mean(r[(kind == 2)] ** 2) * 2)),
    }
    return Result(q, L, S, used, resid, eres, loo, uniq, stats)
