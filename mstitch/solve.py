r"""Global least squares.

Unknowns
  X_k      position of frame k (its centre), um in the drawing's axes            2N
  B        half px -> um of the drawing (inverse of the scale matrix A)            4
  theta    residual distortion: polynomial on top of the calibration              2 n_terms
  S, t0    stage -> drawing: scale, rotation, shear of the stage and the sample's shift (and rotation)  6
  O        lattice origin (gauge: fixed after assignment)                         2

Residuals, each divided by its sigma
  1 pairs    X_a + B(u(x_a) - c) - X_b - B(u(x_b) - c)        point correspondences (sub-patches), cov from ECC
  2 crosses  X_f + B(u(q) - c) - O - pitch * (i, j)           sigma: centre fit (+) lattice fabrication
  3 stage    X_k - S x_k - t0                                 sigma: stage repeatability
  4 priors   B - B_cal (calibration of the scale), field(theta) / sigma_boot (calibration of the distortion)
u(q) = q + delta_theta(q): the frames are already undistorted with the calibration; theta corrects it.

Steps (the scan calls them in this order):
  linear(...)                     1 (one shift per pair) + 3, everything but X fixed           -> zero approximation
  linear(..., crosses)            + 2 with O free                                              -> crosses named
  nonlinear(...)                  all terms, all unknowns, robust loss, outliers out, repeated
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares
from scipy.sparse.linalg import lsqr

from .optics import Distortion, frame_geom


def _whiten(cov):
    """L with L^T L = cov^-1 (2x2), robust to near-singular covariances"""
    cov = np.asarray(cov, float) + np.eye(2) * 1e-10
    w, V = np.linalg.eigh(cov)
    return (V / np.sqrt(np.maximum(w, 1e-12))).T


@dataclass
class Problem:
    W: int
    H: int
    stage: np.ndarray                 # (N, 2) um, stage readings
    B0: np.ndarray                    # half px -> um (calibration)
    sigma_B_rel: float                # prior on B
    D0: Distortion                    # for the residual distortion basis and its prior
    sigma_stage: float
    pitch: float = 0.0
    sigma_fab: float = 0.02
    pairs: list = field(default_factory=list)
    crosses: list = field(default_factory=list)
    theta_prior: float = 1.0          # x the calibration's bootstrap sigma
    loss: str = "soft_l1"
    f_scale: float = 3.0


@dataclass
class Solution:
    X: np.ndarray
    B: np.ndarray
    theta: np.ndarray
    S: np.ndarray
    t0: np.ndarray
    O: np.ndarray
    sigma_X: np.ndarray = None        # (N,) um
    chi2_pairs: float = np.nan
    chi2_cross: float = np.nan
    pair_chi: np.ndarray = None       # per pair
    pair_resid: np.ndarray = None     # (n, 2) um, per pair
    cross_resid: np.ndarray = None    # (n, 2) um, every cross (used, held out, rejected)
    cost: float = np.nan
    nfev: int = 0


def stage_affine(stage, pos):
    """least squares S, t0 with pos ~ S stage + t0"""
    Aq = np.column_stack([stage, np.ones(len(stage))])
    sol = np.linalg.lstsq(Aq, pos, rcond=None)[0]
    return sol[:2].T, sol[2]


# ----------------------------------------------------------------------------- linear steps
def linear(P: Problem, S: np.ndarray, use_crosses: bool = False, O=None):
    """X (and O when crosses are used) with B, S fixed, t0 = 0.  Sparse normal equations."""
    N = len(P.stage)
    c, _ = frame_geom(P.W, P.H)
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(entries, b, L):
        nonlocal r
        # entries: list of (block index, scalar coefficient) on a 2-vector unknown; L: 2x2 whitening
        for i in range(2):
            for (blk, coef) in entries:
                for j in range(2):
                    if L[i, j] != 0:
                        rows.append(r + i); cols.append(2 * blk + j); vals.append(L[i, j] * coef)
            rhs.append((L @ b)[i])
        r += 2

    nO = N                                       # O is block N
    for pr in P.pairs:
        if not pr.ok:
            continue
        L = _whiten(P.B0 @ pr.cov @ P.B0.T)
        add([(pr.b, 1.0), (pr.a, -1.0)], P.B0 @ pr.s, L)
    Ls = np.eye(2) / P.sigma_stage
    for k in range(N):
        add([(k, 1.0)], S @ P.stage[k], Ls)
    if use_crosses:
        for cr in P.crosses:
            if not cr.use or cr.hold or cr.idx is None:
                continue
            sig = np.hypot(np.linalg.norm(P.B0, 2) * cr.sigma, P.sigma_fab)
            add([(cr.frame, 1.0), (nO, -1.0)], P.pitch * np.array(cr.idx) - P.B0 @ (cr.q - c), np.eye(2) / sig)
    n = 2 * (N + (1 if use_crosses else 0))
    J = sp.csr_matrix((vals, (rows, cols)), shape=(r, n))
    x = lsqr(J, np.array(rhs), atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    X = x[:2 * N].reshape(N, 2)
    return X, (x[2 * N:] if use_crosses else (np.zeros(2) if O is None else O))


# ----------------------------------------------------------------------------- nonlinear
class _Layout:
    def __init__(self, N, nth):
        self.N, self.nth = N, nth
        self.iX = 0
        self.iB = 2 * N
        self.ith = self.iB + 4
        self.iS = self.ith + nth
        self.it0 = self.iS + 4
        self.n = self.it0 + 2

    def unpack(self, z):
        N = self.N
        return (z[:2 * N].reshape(N, 2), z[self.iB:self.iB + 4].reshape(2, 2), z[self.ith:self.iS],
                z[self.iS:self.iS + 4].reshape(2, 2), z[self.it0:self.it0 + 2])


def nonlinear(P: Problem, init: Solution, fit_theta=True, fit_B=True, max_nfev=60) -> Solution:
    N = len(P.stage)
    D = Distortion(P.W, P.H, P.D0.degree)
    nth = 2 * D.n_terms if fit_theta else 0
    lay = _Layout(N, nth)
    c, _ = frame_geom(P.W, P.H)

    # ---- data in arrays
    pa, pb, xa, xb, Lp, pid = [], [], [], [], [], []
    for k, pr in enumerate(P.pairs):
        if not pr.ok:
            continue
        for (x, s, cv) in pr.sub:
            pa.append(pr.a); pb.append(pr.b); xa.append(x); xb.append(np.asarray(x) - s)
            Lp.append(_whiten(P.B0 @ cv @ P.B0.T)); pid.append(k)
    pa, pb, xa, xb, Lp, pid = (np.array(v) for v in (pa, pb, xa, xb, Lp, pid))
    ci = [i for i, cr in enumerate(P.crosses) if cr.use and not cr.hold and cr.idx is not None]
    cf = np.array([P.crosses[i].frame for i in ci], int)
    cq = np.array([P.crosses[i].q for i in ci]).reshape(-1, 2)
    cn = np.array([P.crosses[i].idx for i in ci], float).reshape(-1, 2) * P.pitch
    cs = np.array([np.hypot(np.linalg.norm(P.B0, 2) * P.crosses[i].sigma, P.sigma_fab) for i in ci])
    O = init.O
    use_cross = len(ci) > 0
    gp, _ = D.field(5, 4)
    sig_field = max(P.D0.boot_rms, 0.02)

    def u(q, th):
        return q if nth == 0 else q + D.delta(q, th)

    def fun(z):
        X, B, th, S, t0 = lay.unpack(z)
        out = []
        if len(pa):
            r = X[pa] + (u(xa, th) - c) @ B.T - X[pb] - (u(xb, th) - c) @ B.T
            out.append(np.einsum("nij,nj->ni", Lp, r).ravel())
        if use_cross:
            r = X[cf] + (u(cq, th) - c) @ B.T - O - cn
            out.append((r / cs[:, None]).ravel())
        out.append(((X - P.stage @ S.T - t0) / P.sigma_stage).ravel())
        out.append(((B - P.B0) / ((P.sigma_B_rel if fit_B else 1e-9) * np.abs(P.B0).max())).ravel())
        out.append((t0 - init.t0) / (10 * P.sigma_stage * np.sqrt(N)))
        if nth:
            out.append((D.delta(gp, th) / (sig_field * P.theta_prior)).ravel())
        return np.concatenate(out)

    # ---- sparsity
    ridx = 0
    entries = []
    def mark(r0, cols):
        for cc in cols:
            entries.append((r0, cc))
    glob_cols = list(range(lay.iB, lay.iB + 4 if fit_B else lay.iB)) + list(range(lay.ith, lay.ith + nth))
    for n in range(len(pa)):
        for i in range(2):
            mark(ridx + i, [2 * pa[n], 2 * pa[n] + 1, 2 * pb[n], 2 * pb[n] + 1] + glob_cols)
        ridx += 2
    for n in range(len(ci)):
        for i in range(2):
            mark(ridx + i, [2 * cf[n], 2 * cf[n] + 1] + glob_cols)
        ridx += 2
    for k in range(N):
        for i in range(2):
            mark(ridx + i, [2 * k + i] + list(range(lay.iS, lay.iS + 4)) + [lay.it0 + i])
        ridx += 2
    for i in range(4):
        mark(ridx + i, [lay.iB + i])
    ridx += 4
    for i in range(2):
        mark(ridx + i, [lay.it0 + i])
    ridx += 2
    if nth:
        for i in range(2 * len(gp)):
            mark(ridx + i, list(range(lay.ith, lay.ith + nth)))
        ridx += 2 * len(gp)
    r_, c_ = zip(*entries)
    Jsp = sp.csr_matrix((np.ones(len(r_)), (r_, c_)), shape=(ridx, lay.n))

    z0 = np.zeros(lay.n)
    z0[:2 * N] = init.X.ravel()
    z0[lay.iB:lay.iB + 4] = init.B.ravel()
    if nth:
        z0[lay.ith:lay.iS] = init.theta if init.theta is not None and len(init.theta) == nth else 0
    z0[lay.iS:lay.iS + 4] = init.S.ravel()
    z0[lay.it0:lay.it0 + 2] = init.t0
    res = least_squares(fun, z0, jac_sparsity=Jsp, method="trf", loss=P.loss, f_scale=P.f_scale, x_scale="jac",
                        tr_solver="lsmr", max_nfev=max_nfev)
    X, B, th, S, t0 = lay.unpack(res.x)
    # per-pair chi, per-cross residual (all crosses, also held out / rejected)
    sol = Solution(X=X, B=B, theta=th if nth else np.zeros(0), S=S, t0=t0, O=O, cost=float(res.cost), nfev=res.nfev)
    _diagnostics(P, sol, D if nth else None)
    sol.sigma_X = _frame_sigma(res.jac, N)
    return sol


def _diagnostics(P: Problem, sol: Solution, D: Distortion | None):
    c, _ = frame_geom(P.W, P.H)
    u = (lambda q: q) if D is None or not len(sol.theta) else (lambda q: q + D.delta(q, sol.theta))
    chis = np.full(len(P.pairs), np.nan)
    for k, pr in enumerate(P.pairs):
        if pr.s is None or not pr.sub:
            continue
        r2 = []
        for (x, s, cv) in pr.sub:
            x = np.atleast_2d(x); xb = x - s
            r = sol.X[pr.a] + (u(x) - c) @ sol.B.T - sol.X[pr.b] - (u(xb) - c) @ sol.B.T
            L = _whiten(sol.B @ cv @ sol.B.T)
            r2.append(np.sum((L @ r[0]) ** 2))
        chis[k] = np.sqrt(np.mean(r2) / 2)
    sol.pair_chi = chis
    okp = np.array([pr.ok for pr in P.pairs], bool)
    sol.chi2_pairs = float(np.nanmean(chis[okp] ** 2)) if okp.any() else np.nan
    if P.crosses:
        q = np.array([cr.q for cr in P.crosses])
        f = np.array([cr.frame for cr in P.crosses])
        Wd = sol.X[f] + (u(q) - c) @ sol.B.T
        sol.cross_world = Wd
        res = np.full((len(P.crosses), 2), np.nan)
        for i, cr in enumerate(P.crosses):
            if cr.idx is not None:
                res[i] = Wd[i] - sol.O - P.pitch * np.array(cr.idx)
                cr.resid = res[i]
        sol.cross_resid = res
        used = np.array([cr.use and not cr.hold and cr.idx is not None for cr in P.crosses])
        if used.any():
            sig = np.array([np.hypot(np.linalg.norm(P.B0, 2) * cr.sigma, P.sigma_fab) for cr in P.crosses])
            sol.chi2_cross = float(np.nanmean((np.hypot(*res[used].T) / sig[used]) ** 2 / 2))


def _frame_sigma(J, N):
    """sigma of every frame's position (um): diagonal of (J^T J)^-1 for the X blocks"""
    try:
        from scipy.sparse.linalg import splu
        JJ = (J.T @ J).tocsc() + sp.identity(J.shape[1], format="csc") * 1e-12
        lu = splu(JJ)
        n = J.shape[1]
        out = np.zeros(N)
        step = 256
        for i0 in range(0, 2 * N, step):
            idx = np.arange(i0, min(2 * N, i0 + step))
            E = np.zeros((n, len(idx))); E[idx, np.arange(len(idx))] = 1
            Z = lu.solve(E)
            d = Z[idx, np.arange(len(idx))]
            out_idx = idx // 2
            np.add.at(out, out_idx, d)
        return np.sqrt(np.maximum(out, 0))
    except Exception:
        return np.full(N, np.nan)


# ----------------------------------------------------------------------------- the scan's placement (linear)
def place(P: Problem, S0: np.ndarray, sig_pair: float, use_crosses: bool, sig_cross_scale: float = 1.0,
          O=None, sigma_S_rel: float = 0.01, sigma_t0: float = 1.0):
    r"""Where every frame is, from plain geometric facts.  Every one is a straight line in the unknowns, so the
    whole thing is one linear least squares problem -- no iterations, no starting point:

      pair (a, b)   X_b - X_a - B s_ab = 0                 the overlap: how far b is from a       sig_pair (um)
      stage k       X_k - S x_k - t0 = 0                   the stage: an affine map + noise        sigma_stage
      cross f       X_f + B (q - c) = O + pitch (i, j)     a cross sits on its lattice node        its own sigma
      priors        B = B_cal, S = S0 (calibrations); t0 = 0 without crosses (it fixes where the map is), and
                    without crosses B is the calibration's (nothing else measures the scale)

    O, the lattice origin, is the one the crosses were named with (fixed: it is the gauge with crosses).

    X: frame centres, um in the drawing's axes.  B: camera half px -> drawing um (the sample's rotation and the
    scale; prior = the scale calibration).  S, t0: stage -> drawing.  The distortion is
    the calibration's, already taken out of the frames: they are rigid, only shifted.
    The x row of every equation holds only x unknowns (X^x, O^x, B's and S's first rows, t0^x) and the y row the
    same with the same coefficients: two problems with one matrix -- sparse, positive definite, (N + 6) square;
    one factorisation, two right-hand sides.  Returns X (N, 2), B, S, t0."""
    from scipy.sparse.linalg import splu
    N = len(P.stage)
    c, _ = frame_geom(P.W, P.H)
    cr = [x for x in P.crosses if x.use and not x.hold and x.idx is not None] if use_crosses else []
    use_crosses = bool(cr)
    O = np.zeros(2) if O is None else np.asarray(O, float)
    iB = N
    iS = N + 2
    it = N + 4
    n = N + 5
    R, C, V = [], [], []
    rhs = []
    r = 0

    def rows(cols_vals, w, b):
        """append m rows: cols_vals list of (col array (m,), val array (m,)); w (m,) sqrt weights; b (m, 2)"""
        nonlocal r
        m = len(w)
        ri = np.arange(r, r + m)
        for cc, vv in cols_vals:
            R.append(ri); C.append(np.broadcast_to(cc, (m,))); V.append(np.broadcast_to(vv, (m,)) * w)
        rhs.append(np.asarray(b, float).reshape(m, 2) * w[:, None])
        r += m

    ok = [pr for pr in P.pairs if pr.ok]
    if ok:
        a = np.array([pr.a for pr in ok]); b = np.array([pr.b for pr in ok])
        s = np.array([pr.s for pr in ok], float)
        rows([(b, 1.0), (a, -1.0), (iB, -s[:, 0]), (iB + 1, -s[:, 1])],
             np.full(len(ok), 1 / sig_pair), np.zeros((len(ok), 2)))
    k = np.arange(N)
    st = np.asarray(P.stage, float)
    rows([(k, 1.0), (iS, -st[:, 0]), (iS + 1, -st[:, 1]), (it, -1.0)], np.full(N, 1 / P.sigma_stage), np.zeros((N, 2)))
    if use_crosses:
        f = np.array([x.frame for x in cr])
        q = np.array([x.q for x in cr], float) - c
        sB = np.linalg.norm(P.B0, 2)
        sig = sig_cross_scale * np.sqrt([sB ** 2 * x.sigma ** 2 + P.sigma_fab ** 2 for x in cr])
        rows([(f, 1.0), (iB, q[:, 0]), (iB + 1, q[:, 1])], 1 / sig,
             O + P.pitch * np.array([x.idx for x in cr], float))
    # priors: B, S row by row (row 1 of each goes with x, row 2 with y: the rhs columns)
    sB = np.linalg.norm(P.B0, 2)
    # without crosses nothing but the calibration knows the scale (B and S free together could shrink the map
    # to fit the stage's noise): B is the calibration's
    wB = 1 / (max(P.sigma_B_rel if use_crosses else 0.0, 1e-6) * sB)
    rows([(iB, 1.0)], np.array([wB]), P.B0[:, 0][None]); rows([(iB + 1, 1.0)], np.array([wB]), P.B0[:, 1][None])
    sS = np.linalg.norm(S0, 2)
    wS = 1 / (sigma_S_rel * sS)
    rows([(iS, 1.0)], np.array([wS]), S0[:, 0][None]); rows([(iS + 1, 1.0)], np.array([wS]), S0[:, 1][None])
    rows([(it, 1.0)], np.array([1 / (sigma_t0 if not use_crosses else 1e5)]), np.zeros((1, 2)))
    J = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(r, n))
    rhs = np.concatenate(rhs)
    # columns to unit length (um, half px and stage um differ by orders of magnitude): a well-conditioned matrix
    cn = np.sqrt(np.asarray(J.multiply(J).sum(0)).ravel())
    cn[cn == 0] = 1.0
    Js = J @ sp.diags(1 / cn)
    z = splu((Js.T @ Js).tocsc()).solve(Js.T @ rhs) / cn[:, None]
    X = z[:N]
    B = np.array([z[iB], z[iB + 1]]).T          # column j of z = coordinate j: B[j] = (z[iB, j], z[iB+1, j])
    S = np.array([z[iS], z[iS + 1]]).T
    return X, B, S, z[it]


def residuals(P: Problem, sol: Solution, sig_pair: float, sig_cross_scale: float = 1.0):
    """per pair: |X_b - X_a - B s| / sig_pair (a chi per coordinate); per cross: the residual from its node, um"""
    chis = np.full(len(P.pairs), np.nan)
    rp = np.full((len(P.pairs), 2), np.nan)
    for k, pr in enumerate(P.pairs):
        if pr.s is not None and np.all(np.isfinite(pr.s)):
            rp[k] = sol.X[pr.b] - sol.X[pr.a] - sol.B @ pr.s
            chis[k] = np.hypot(*rp[k]) / sig_pair / np.sqrt(2)
    sol.pair_chi, sol.pair_resid = chis, rp
    okp = np.array([pr.ok for pr in P.pairs], bool)
    sol.chi2_pairs = float(np.nanmean(chis[okp] ** 2)) if okp.any() else np.nan
    sol.cross_resid = None
    if P.crosses:
        c, _ = frame_geom(P.W, P.H)
        q = np.array([cr.q for cr in P.crosses])
        f = np.array([cr.frame for cr in P.crosses])
        Wd = sol.X[f] + (q - c) @ sol.B.T
        res = np.full((len(P.crosses), 2), np.nan)
        for i, cr in enumerate(P.crosses):
            if cr.idx is not None:
                res[i] = Wd[i] - sol.O - P.pitch * np.array(cr.idx)
                cr.resid = res[i]
        sol.cross_resid = res
        used = np.array([cr.use and not cr.hold and cr.idx is not None for cr in P.crosses])
        if used.any():
            sB = np.linalg.norm(P.B0, 2)
            sig = sig_cross_scale * np.array([np.hypot(sB * cr.sigma, P.sigma_fab) for cr in P.crosses])
            sol.chi2_cross = float(np.nanmean((np.hypot(*res[used].T) / sig[used]) ** 2 / 2))
    return sol
