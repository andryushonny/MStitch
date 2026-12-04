"""Calibration procedures, run on the microscope through mcontrol; each saves its item with the mcontrol version,
the server and the camera settings it was made at ("confirmed by mcontrol").

    import mstitch.calibrate as C
    C.exposure(m, "10x");  C.dark(m, "10x", ask);  C.flat(m, "10x");  C.vignetting(m, "10x")
    C.orientation(m, "10x");  C.distortion(m, "10x");  C.scale(m, "10x", "el56")
    C.focus(m, "10x");  C.focus_plane(m, "10x", region)

ask(question) -> bool: how the operator confirms (the lamp off for the dark frames).
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage as nd

from .backend import asnp
from .calib import DOF_UM, Calibration, fit_plane
from .config import Params
from .crosses import LATTICES, assign, detect
from .optics import Distortion, fit_distortion, frame_geom
from .plan import Variant, field_um, snake
from . import prep as P
from .prep import METRICS, Z_MOTOR_UM, Prep, half_grey, saturation, sharpness, vignetting_residual
from .register import find_pairs, register_pairs


def _who(m) -> str:
    try:
        import mcontrol
        v = mcontrol.__version__
    except Exception:
        v = "?"
    link = getattr(m, "link", None)
    host = getattr(link, "addr", None) or getattr(link, "host", None) or type(m).__name__
    server = getattr(link, "server", {}) or {}
    name = server.get("name", "") if isinstance(server, dict) else ""
    return f"mcontrol {v} @ {host}{' ' + name if name else ''}"


def _avg(m, n):
    acc = None
    for _ in range(n):
        r = m.snap().raw().astype(np.float32)
        acc = r if acc is None else acc + r
    return acc / n


def _say(log, msg):
    (log or print)(msg)


# ----------------------------------------------------------------------------- exposure, dark, flat
def exposure(m, objective, target=0.80, ambient=None, log=None) -> dict:
    """percentile regulator: the 99.9th percentile of the brightest Bayer channel to `target` of full scale"""
    cal = Calibration(objective, ambient)
    m.camera.auto_exposure(False)
    for it in range(10):
        s = saturation(m.snap().raw())
        e = float(m.camera.exposure_ms)
        if s["saturated"] > 1e-5:
            m.camera.exposure_ms = e / 2
            continue
        k = target / max(s["p999_frac"], 1e-3)
        if abs(k - 1) < 0.05:
            break
        m.camera.exposure_ms = e * float(np.clip(k, 0.25, 4))
    s = saturation(m.snap().raw())
    e = float(m.camera.exposure_ms)
    cal.set("exposure", dict(exposure_ms=e, p999_frac=s["p999_frac"], saturated=s["saturated"], ok=s["ok"],
                             light_level=int(m.light.level)), _who(m))
    for name in ("dark", "flat"):
        d = cal.item(name) or {}
        if d and abs(d.get("exposure_ms", 0) - e) > 0.01 * e:
            _say(log, f"exposure is now {e:.2f} ms: {name} was made at {d.get('exposure_ms'):.2f} ms -- redo it")
    _say(log, f"exposure {e:.2f} ms, p99.9 = {100*s['p999_frac']:.0f} % of full scale, saturated {s['saturated']:.1e}")
    return cal.item("exposure")


def dark(m, objective, ask, n=32, ambient=None, log=None) -> dict:
    cal = Calibration(objective, ambient)
    lit = float(m.snap().raw().mean())
    level = int(m.light.level)
    if not ask(f"Dark frames for the '{ambient}' room light: keep the room as it is in this session, cover the eyepiece; "
               "the lamp will be switched off. Ready?"):
        raise RuntimeError("dark frames cancelled")
    m.light.level = 0
    time.sleep(1.0)
    d = _avg(m, n)
    m.light.level = level
    if d.mean() > 0.2 * lit:
        raise RuntimeError(f"dark frame too bright ({d.mean():.1f} vs {lit:.1f} lit): light leaks in, try again")
    cal.save_dark(d, exposure_ms=float(m.camera.exposure_ms), light_level=0, mean=float(d.mean()), n=n,
                  confirmed_by=_who(m))
    _say(log, f"dark: mean {d.mean():.2f}, {n} frames at {m.camera.exposure_ms:.2f} ms")
    return cal.item("dark")


def flat(m, objective, n=64, span_um=300.0, sigma=10.0, seed=0, ambient=None, log=None) -> dict:
    """median of n frames at random places (the scene averages out), smoothed per Bayer channel (a noisy flat
    would print its own pattern into every frame), checked by halves; then the vignetting left is measured"""
    cal = Calibration(objective, ambient)
    x0, y0, z0 = m.stage.position
    rng = np.random.default_rng(seed)
    dk = cal.dark if cal.dark is not None else 0.0
    fr = []
    for k in range(n):
        dx, dy = rng.uniform(-span_um, span_um, 2)
        fr.append(m.snap(x=x0 + dx, y=y0 + dy).raw().astype(np.float32) - dk)
    m.goto(x=x0, y=y0)
    F = np.array(fr)

    def smooth_flat(stack):
        med = np.median(stack, 0)
        out = np.empty_like(med)
        for i in (0, 1):
            for j in (0, 1):
                out[i::2, j::2] = nd.gaussian_filter(med[i::2, j::2], sigma)
        return out / out.mean()

    fl = smooth_flat(F)
    a, b = smooth_flat(F[0::2]), smooth_flat(F[1::2])
    split = float(np.std((a / b)[40:-40, 40:-40]))
    cal.save_flat(fl, exposure_ms=float(m.camera.exposure_ms), light_level=int(m.light.level), sigma=sigma, n=n,
                  split_half=split, vignetting=None, confirmed_by=_who(m))
    _say(log, f"flat: {n} frames, halves differ by {100*split:.2f} % rms")
    return vignetting(m, objective, ambient=ambient, log=log)


def vignetting(m, objective, n=16, span_um=300.0, seed=1, ambient=None, log=None) -> dict:
    """large-scale brightness left after dark + flat, on the median of n frames at other places"""
    cal = Calibration(objective, ambient)
    pre = Prep(cal)
    pre.und.coords = None
    x0, y0, _ = m.stage.position
    rng = np.random.default_rng(seed)
    g = []
    for k in range(n):
        dx, dy = rng.uniform(-span_um, span_um, 2)
        g.append(asnp(pre(m.snap(x=x0 + dx, y=y0 + dy).raw())))
    m.goto(x=x0, y=y0)
    v = vignetting_residual(np.median(np.array(g), 0))
    it = cal.item("flat")
    it["vignetting"] = v
    cal.save()
    _say(log, f"vignetting left after the flat: {100*v:.2f} % ({'ok' if v <= 0.02 else 'too much: redo the flat'})")
    return it


# ----------------------------------------------------------------------------- geometry
def _reference_M(cal):
    """the best guess of an objective's stage -> pixel matrix: its own when sane; else another objective's (the
    camera sits the same way for all of them: the rotation carries over), scaled by the magnifications; else the
    nominal scale with no rotation"""
    from .calib import M_sane
    if cal.M is not None and M_sane(cal)[0]:
        return np.asarray(cal.M, float)
    mag = float(cal.obj[:-1])
    for other in ("10x", "20x", "4x", "50x", "100x"):
        if other == cal.obj:
            continue
        try:
            c = Calibration(other, cal.ambient)
        except Exception:                                   # noqa: BLE001
            continue
        if c.M is not None and M_sane(c)[0]:
            return np.asarray(c.M, float) * mag / float(other[:-1])
    return np.diag([4.63, 4.63]) * mag / 10


def _grid_frames(m, cal, step_frac, nx, ny, n_avg, back, undistort=True):
    W, H = cal.frame_size
    x0, y0, z0 = m.stage.position
    from .calib import M_sane
    # a matrix that fails the sanity check (another objective's, a failed fit) would step off by its error:
    # the objective's nominal instead
    M = _reference_M(cal)
    Minv = np.linalg.inv(M)
    pre = Prep(cal)
    if not undistort:
        pre.und.coords = None
    G, ST = [], []
    for j in range(ny):
        for i in range(nx):
            d = Minv @ np.array([(i - (nx - 1) / 2) * step_frac * W, (j - (ny - 1) / 2) * step_frac * H])
            x, y = x0 + d[0], y0 + d[1]
            m.goto(x=x - back, y=y - back)
            f = m.snap(x=x, y=y)
            acc = f.raw().astype(np.float32)
            for _ in range(n_avg - 1):
                acc += m.snap().raw()
            G.append(asnp(pre(acc / n_avg)).astype(np.float32))
            ST.append(np.array(f.xyz_um[:2], float))
    m.goto(x=x0, y=y0)
    return G, np.array(ST)


def orientation(m, objective, step_frac=0.15, n=3, ambient=None, log=None) -> dict:
    """stage -> pixel matrix M from an n x n grid (small steps: works before anything is known)"""
    cal = Calibration(objective, ambient)
    p = Params.load(cal.obj)
    G, ST = _grid_frames(m, cal, step_frac, n, n, 2, 30.0, undistort=cal.distortion is not None)
    W, H = cal.frame_size
    pairs = find_pairs(np.zeros((len(G), 2)), W // 2, H // 2, 0.0)
    pairs = [pr for pr in pairs if np.linalg.norm(ST[pr.b] - ST[pr.a]) < 2.5 * step_frac * max(W, H) / 4.63 * 10 / int(cal.obj[:-1])]
    # the shift is searched round what the nominal scale predicts (+-40 % of it, any rotation within that), never
    # at zero: dust on the sensor and the vignetting stay put between frames and would give "no shift"
    nom = 0.463 * float(cal.obj[:-1]) / 2                      # half px per um
    Mref = _reference_M(cal) / 2
    # the shift predicted by the reference matrix (the rotation carried over from another objective), searched
    # within a third of it: the e-beam lattice repeats every 90 um, a free search could lock one pitch off
    for pr in pairs:
        pr.pred = Mref @ (ST[pr.b] - ST[pr.a])
    band = {id(pr): (nom * np.linalg.norm(ST[pr.b] - ST[pr.a]) * 0.6, nom * np.linalg.norm(ST[pr.b] - ST[pr.a]) * 1.4)
            for pr in pairs}
    # what stays put on every frame (dust on the sensor, vignetting, a lamp's pattern) taken out: the median frame
    fixed = np.median(np.stack(G), 0)
    G = [g - fixed for g in G]
    R = int(max(40, 0.35 * max(np.linalg.norm(pr.pred) for pr in pairs)))
    register_pairs(pairs, lambda k: G[k], p, R=R)
    for pr in pairs:
        if pr.ok:
            L = np.linalg.norm(pr.s)
            lo, hi = band[id(pr)]
            if not lo <= L <= hi:
                pr.ok = False
    ok = [pr for pr in pairs if pr.ok]
    if len(ok) < 4:
        raise RuntimeError(f"orientation: only {len(ok)} good pairs -- move to a place with texture")
    dS = np.array([ST[pr.b] - ST[pr.a] for pr in ok])
    s = np.array([pr.s for pr in ok])
    Mh = np.linalg.lstsq(dS, s, rcond=None)[0].T
    res = s - dS @ Mh.T
    sc = float(np.sqrt(abs(np.linalg.det(2 * Mh))))
    if not 0.7 <= sc / (2 * nom) <= 1.4:
        raise RuntimeError(f"orientation: {sc:.2f} px/um, expected about {2 * nom:.2f} for {cal.obj}: the shifts were not "
                           "found (bare spot, or another objective on the microscope); the old calibration is kept")
    cal.set("orientation", dict(M=(2 * Mh).tolist(), pairs=len(ok), rms_px=float(2 * np.sqrt((res ** 2).sum(1).mean()))), _who(m))
    _say(log, f"orientation: M = {np.round(2 * Mh, 4).tolist()} px/um, residual {2*np.sqrt((res**2).sum(1).mean()):.2f} px")
    return cal.items["orientation"]


def distortion(m, objective, n=7, step_frac=0.15, n_avg=4, degree=5, boot=20, ambient=None, log=None) -> dict:
    """self-calibration on an n x n grid: every overlap, sub-patch correspondences, polynomial + frame offsets
    fitted together, bootstrap over pairs; refuses to save a field that is not significant"""
    cal = Calibration(objective, ambient)
    if cal.M is None:
        raise RuntimeError("calibrate the orientation first")
    _sane_M(cal)
    p = Params.load(cal.obj)
    p.subpatches = 16
    G, ST = _grid_frames(m, cal, step_frac, n, n, n_avg, 30.0, undistort=False)
    W, H = cal.frame_size
    pred = ST @ (cal.M / 2).T
    pairs = find_pairs(pred, W // 2, H // 2, 0.15)
    R = int(np.ceil(np.abs(cal.M / 2).max() * 4 + 15))
    register_pairs(pairs, lambda k: G[k], p, R)
    C = dict(a=[], b=[], pA=[], pB=[], w=[])
    for pr in pairs:
        if not pr.ok:
            continue
        for (xa, s, cv) in pr.sub:
            C["a"].append(pr.a); C["b"].append(pr.b); C["pA"].append(xa); C["pB"].append(np.asarray(xa) - s)
            C["w"].append(1.0 / max(np.trace(cv), 1e-6))
    C = {k: np.array(v) for k, v in C.items()}
    C["w"] = C["w"] / C["w"].mean()
    D, met = fit_distortion(C, len(G), W // 2, H // 2, degree, boot, source=f"{n}x{n} grid, {n_avg} averaged")
    _say(log, f"distortion poly{degree}: field {2*met['field_max']:.2f} px (full), significance {met['significance']:.1f}, "
              f"held-out median {met['med_hold']:.3f} vs {met['med_hold_none']:.3f} without")
    helps = met["med_hold"] < met["med_hold_none"]
    if met["significance"] < 3 and not helps:
        raise RuntimeError(f"distortion not significant ({met['significance']:.1f} < 3) and the held-out pairs are no "
                           "better with it: calibrate on a textured spot (crosses, flakes), not bare substrate; "
                           "the old calibration is kept")
    if met["significance"] < 3:
        # the lens is nearly free of distortion here: the field is below 3 sigma, yet the pairs left out fit better
        # with it than without -- kept, and that is all this objective needs
        _say(log, f"distortion small (significance {met['significance']:.1f} < 3) but the held-out pairs fit better "
                  "with it: kept")
    cal.set("distortion", dict(D.to_json(), metrics=met), _who(m))
    return cal.items["distortion"]


def lattice_in_frame(qs: np.ndarray, pitch_px: float, tol=0.06):
    """two lattice vectors from the candidate centres of one frame: the most frequent pairwise vectors of
    length ~pitch (+-tol), nearly perpendicular.  Returns 2x2 (columns: the vectors, half px) or None."""
    if len(qs) < 3:
        return None
    d = (qs[None] - qs[:, None]).reshape(-1, 2)
    L = np.hypot(*d.T)
    v = d[(np.abs(L / pitch_px - 1) < tol)]
    if len(v) < 2:
        return None
    ang = np.arctan2(v[:, 1], v[:, 0]) % np.pi
    a0 = np.median(ang[(ang < np.pi / 4) | (ang > 3 * np.pi / 4)]) if np.any((ang < np.pi / 4) | (ang > 3 * np.pi / 4)) else None
    sel1 = v[np.abs(((np.arctan2(v[:, 1], v[:, 0]) - (a0 or 0)) + np.pi / 2) % np.pi - np.pi / 2) < 0.1]
    sel2 = v[np.abs(((np.arctan2(v[:, 1], v[:, 0]) - (a0 or 0) - np.pi / 2) + np.pi / 2) % np.pi - np.pi / 2) < 0.1]
    if len(sel1) == 0 or len(sel2) == 0:
        return None
    s1 = sel1 * np.sign(sel1[:, 0:1] + 1e-9); s2 = sel2 * np.sign(sel2[:, 1:2] + 1e-9)
    return np.column_stack([np.median(s1, 0), np.median(s2, 0)])


def _sane_M(cal):
    """the orientation's scale against the objective's nominal (4.63 px/um at 10x, in proportion): a matrix from
    another objective, or a failed fit, would send the stage far off -- refused before anything moves"""
    from .calib import M_sane
    ok, msg = M_sane(cal)
    if not ok:
        raise RuntimeError(msg)


def scale(m, objective, lattice, n=3, overlap=0.3, ambient=None, log=None) -> dict:
    """drawing um -> pixel matrix A from a set of crosses: n x n frames over the lattice, stitched (pairs +
    crosses, A free), every node seen in 1-4 frames; A from all of them, its sigma from the fit"""
    from .scan import FrameStore
    from .solve import Problem, Solution, linear, nonlinear, stage_affine

    cal = Calibration(objective, ambient)
    if cal.M is None or cal.distortion is None:
        raise RuntimeError("calibrate the orientation and the distortion first")
    _sane_M(cal)
    L = LATTICES[lattice]
    p = Params.load(cal.obj)
    W, H = cal.frame_size
    fu = field_um(cal.M, W, H)
    # enough frames to span two pitches each way (>= 3 x 3 nodes): an optical lattice at 20x needs more than 3
    n = max(n, int(np.ceil((2.2 * L["pitch"] / min(fu) - 1) / (1 - overlap))) + 1)
    _say(log, f"scale: {n} x {n} frames over {fu[0] * (1 + (n - 1) * (1 - overlap)):.0f} x "
              f"{fu[1] * (1 + (n - 1) * (1 - overlap)):.0f} um round here")
    x0, y0, _ = m.stage.position
    region = (x0 - fu[0] * (n - 1) * (1 - overlap) / 2 - fu[0] / 2, y0 - fu[1] * (n - 1) * (1 - overlap) / 2 - fu[1] / 2,
              x0 + fu[0] * (n - 1) * (1 - overlap) / 2 + fu[0] / 2, y0 + fu[1] * (n - 1) * (1 - overlap) / 2 + fu[1] / 2)
    plan, _ = snake(region, cal.M, W, H, overlap, Variant())
    pre = Prep(cal)
    G, ST = [], []
    for (j, i, x, y) in plan:
        m.goto(x=x - 30, y=y - 30)
        f = m.snap(x=x, y=y)
        acc = f.raw().astype(np.float32)
        for _ in range(3):
            acc += m.snap().raw()
        G.append(asnp(pre(acc / 4)).astype(np.float32)); ST.append(np.array(f.xyz_um[:2], float))
    m.goto(x=x0, y=y0)
    ST = np.array(ST)
    Mh = cal.M / 2
    s_guess = float(np.sqrt(abs(np.linalg.det(Mh))))
    cands, pol = detect(lambda k: G[k], list(range(len(G))), np.eye(2) * s_guess, lattice, p, 0)
    # A from the lattice seen inside each frame (no stage, no scale assumed)
    vecs = []
    for k in range(len(G)):
        qs = np.array([c.q for c in cands if c.frame == k])
        v = lattice_in_frame(qs, L["pitch"] * s_guess, tol=0.08)
        if v is not None:
            vecs.append(v / L["pitch"])
    if vecs:
        A0 = np.median(np.array(vecs), 0)                   # columns: drawing x, y -> half px
    elif len(cands) >= 4:
        # too few crosses in any one frame to see the lattice there (a 200 um lattice in a 280 um field): the
        # stage's matrix as the first guess (a percent or two off), the crosses across frames then fix it
        A0 = Mh.copy()
        _say(log, f"scale: the lattice is not seen within one frame; starting from the stage's matrix ({len(cands)} crosses)")
    else:
        raise RuntimeError(f"no crosses found in the frames ({len(cands)}): move over the crosses and check the lattice "
                           f"choice ({lattice}: pitch {L['pitch']:.0f} um)")
    B0 = np.linalg.inv(A0)
    pairs = find_pairs(ST @ Mh.T, W // 2, H // 2, p.min_overlap)
    R = int(np.ceil(np.abs(Mh).max() * 5 + p.search_margin_px))
    register_pairs(pairs, lambda k: G[k], p, R)
    P = Problem(W // 2, H // 2, ST, B0, 0.05, cal.distortion, p.stage_sigma_um, L["pitch"],
                0.02 if lattice == "el56" else 0.1, pairs, cands, p.distortion_prior, p.loss, p.f_scale)
    S0 = B0 @ Mh
    X, _ = linear(P, S0)
    c, _ = frame_geom(W // 2, H // 2)
    Wd = np.array([X[cr.frame] + B0 @ (cr.q - c) for cr in cands])
    O, idx, res, ok = assign(Wd, L["pitch"], p.lattice_tol_frac * L["pitch"])
    for cr, i, k in zip(cands, idx, ok):
        cr.idx = tuple(int(v) for v in i) if k else None
        cr.use = bool(k)
    X, O = linear(P, S0, use_crosses=True)
    S, t0 = stage_affine(ST, X)
    sol = nonlinear(P, Solution(X=X, B=B0, theta=None, S=S, t0=t0, O=O), fit_theta=False, fit_B=True)
    A = np.linalg.inv(sol.B)
    r = np.array([cr.resid for cr in cands if cr.idx is not None and cr.use]).reshape(-1, 2)
    nodes = len({cr.idx for cr in cands if cr.idx is not None})
    ext = np.ptp(np.array([cr.idx for cr in cands if cr.idx is not None]), 0).max() * L["pitch"]
    rms = float(np.sqrt((r ** 2).sum(1).mean())) if len(r) else np.nan
    sig_rel = rms / max(ext, 1) / np.sqrt(max(len(r), 1)) * 2
    if nodes < 4 or not np.isfinite(rms) or rms > 0.25:
        raise RuntimeError(f"scale: {nodes} nodes, crosses off the lattice by {rms:.3f} um rms -- not good enough")
    cal.set("scale", dict(A_half=A.tolist(), lattice=lattice, polarity=int(pol), n_crosses=int(len(r)), nodes=nodes,
                          rms_um=rms, sigma_rel=float(sig_rel), stage_scale=np.linalg.svd(sol.S, compute_uv=False).tolist(),
                          px_per_um_full=float(2 * np.sqrt(abs(np.linalg.det(A))))), _who(m))
    _say(log, f"scale: {2*np.sqrt(abs(np.linalg.det(A))):.5f} px/um (full), {nodes} nodes, crosses rms {rms*1000:.0f} nm, "
              f"stage vs drawing {np.round(np.linalg.svd(sol.S, compute_uv=False), 5).tolist()}")
    return cal.items["scale"]


# ----------------------------------------------------------------------------- focus
def _focus_scan(m, cal, x, y, zc, span, step=None, back_z=None, every=False, n_avg=4):
    """frames from zc - span to zc + span in whole motor steps, always upwards (the z backlash is the same);
    the peak: a parabola through the 5 smoothed points round the maximum"""
    pre = Prep(cal)
    step = max(1, round((step or Z_MOTOR_UM) / Z_MOTOR_UM)) * Z_MOTOR_UM
    n = int(round(span / step))
    zs = zc + np.arange(-n, n + 1) * step
    back_z = back_z or max(span, 2 * step)
    curves = {k: [] for k in (METRICS if every else (P.FOCUS["metric"],))}
    m.goto(x=x - 30, y=y - 30, z=zs[0] - back_z)
    m.goto(x=x, y=y)
    for z in zs:
        acc = m.snap(z=z).raw().astype(np.float32)
        for _ in range(n_avg - 1):                     # the mean of n_avg frames: the noise down by sqrt(n_avg)
            acc += m.snap().raw()
        g = pre(acc / n_avg)
        for k in curves:
            curves[k].append(sharpness(g, k))
    sh = np.array(curves[P.FOCUS["metric"]])
    sm = np.convolve(np.pad(sh, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    k = int(np.argmax(sm))
    inside = 2 <= k <= len(zs) - 3
    zb = zs[k]
    if inside:
        t = zs[k - 2:k + 3] - zs[k]
        c2, c1, _ = np.polyfit(t, sm[k - 2:k + 3], 2)
        if c2 < 0:
            zb = zs[k] + float(np.clip(-c1 / (2 * c2), t[0], t[-1]))
    ratio = 1.03 if P.FOCUS["metric"] == "hifrac" else 1.15
    ok = inside and sm[k] > ratio * min(sm[0], sm[-1])
    return float(zb), float(sh[k]), bool(ok), zs, {k2: np.array(v) for k2, v in curves.items()}


def focus(m, objective, span=50.0, ambient=None, log=None) -> dict:
    """the focus curve +- 50 um round here in the motor's own steps, every metric (the chosen one decides);
    the stage left at the peak"""
    cal = Calibration(objective, ambient)
    x, y, z = m.stage.position
    zb, s, ok, zs, cv = _focus_scan(m, cal, x, y, z, span, Z_MOTOR_UM, every=True)
    _say(log, {"curve": dict(z0=z, z=zs.tolist(), metric=P.FOCUS["metric"], peak=zb if ok else None,
                             v={k: v.tolist() for k, v in cv.items()})})
    m.goto(z=zb - 2 * Z_MOTOR_UM); m.goto(z=zb)
    cal.set("focus", dict(z=zb, x=x, y=y, sharpness=s, ok=ok, metric=P.FOCUS["metric"], k=P.FOCUS["k"],
                          curve=[zs.tolist(), cv[P.FOCUS["metric"]].tolist()]), _who(m))
    _say(log, f"focus ({P.FOCUS['metric']}): z = {zb:.2f} um ({zb - z:+.1f} from here), "
              f"{'at a maximum' if ok else 'NO clear maximum within +-50 um'}")
    if not ok:
        raise RuntimeError("no clear focus maximum within +-50 um: focus by hand nearer, on crosses or texture, and calibrate again")
    return cal.items["focus"]


def focus_plane(m, objective, region, points=None, span=None, n=11, ambient=None, log=None) -> dict:
    """best z at the region's corners and centre (or the points given), plane fitted; every point must have a
    clear sharpness maximum"""
    cal = Calibration(objective, ambient)
    dof = DOF_UM.get(cal.obj, 3.0)
    x0, y0, x1, y1 = region
    pts = points or [(x0, y0), (x1, y0), (x0, y1), (x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2)]
    z = m.stage.position[2]
    span = span or max(2 * dof, 4 * Z_MOTOR_UM)
    step = max(dof / 2, Z_MOTOR_UM)
    out = []
    for (x, y) in pts:
        zc = out[-1][2] if out else z
        zb, s, ok, *_ = _focus_scan(m, cal, x, y, zc, span, step)
        if not ok:
            zb, s, ok, *_ = _focus_scan(m, cal, x, y, zb, span, step)
        if not ok:
            raise RuntimeError(f"focus plane: no sharpness maximum at ({x:.0f}, {y:.0f}) -- no texture there? choose other points")
        out.append((x, y, zb))
        _say(log, f"  ({x:.0f}, {y:.0f}): z = {zb:.2f}")
    d = fit_plane(out)
    d["region"] = list(region)
    cal.set("focus_plane", d, _who(m))
    _say(log, f"focus plane: tilt {d['tilt_um_per_mm']:.2f} um/mm, points off it {d['rms']:.2f} um rms")
    return cal.items["focus_plane"]


# ----------------------------------------------------------------------------- stage, filter
def stage(m, objective, n=8, ambient=None, log=None) -> dict:
    """repeatability (same-side approach), backlash (approach from 4 sides) and settling time, on a textured spot.
    Frames compared at a shift of 0.3 field (never at zero: the sensor's fixed pattern would pull the peak)."""
    cal = Calibration(objective, ambient)
    if cal.M is None:
        raise RuntimeError("calibrate the orientation first")
    p = Params.load(cal.obj)
    p.subpatches = 1
    pre = Prep(cal)
    W, H = cal.frame_size
    Mh = cal.M / 2
    x0, y0, _ = m.stage.position
    d = np.linalg.solve(cal.M, [0.3 * W, 0.0])                 # 0.3 field along image x, in stage um
    back = 30.0
    m.goto(x=x0 - back, y=y0 - back); ref = asnp(pre(m.snap(x=x0, y=y0).raw()))
    R = int(np.abs(Mh).max() * 8 + 15)

    def shift(g):
        pr = find_pairs(np.array([[0, 0], Mh @ d]), W // 2, H // 2, 0.0)[0]
        register_pairs([pr], lambda k: ref if k == 0 else g, p, R)
        if not pr.ok:
            raise RuntimeError(f"stage: no match on this spot ({pr.why}) -- move to a textured place")
        return np.linalg.solve(Mh, pr.s)                      # um of the stage

    rng = np.random.default_rng(0)
    rep = []
    for _ in range(n):
        ox, oy = rng.uniform(-100, 100, 2)
        m.goto(x=x0 + ox, y=y0 + oy)
        m.goto(x=x0 + d[0] - back, y=y0 + d[1] - back)
        rep.append(shift(asnp(pre(m.snap(x=x0 + d[0], y=y0 + d[1]).raw()))))
    rep = np.array(rep)
    sigma = float(np.sqrt(np.mean(np.var(rep, 0))))
    sides = {}
    for name, (bx, by) in {"x-": (-back, 0), "x+": (back, 0), "y-": (0, -back), "y+": (0, back)}.items():
        v = []
        for _ in range(3):
            m.goto(x=x0 + d[0] + bx, y=y0 + d[1] + by)
            v.append(shift(asnp(pre(m.snap(x=x0 + d[0], y=y0 + d[1]).raw()))))
        sides[name] = (np.mean(v, 0) - rep.mean(0)).tolist()
    backlash = float(max(np.hypot(*v) for v in sides.values()))
    # settling: frames at increasing waits after the same approach vs a long wait
    waits = [0, 10, 20, 40, 80, 150, 300]
    m.goto(x=x0 + d[0] - back, y=y0 + d[1] - back)
    late = shift(asnp(pre(m.snap(x=x0 + d[0], y=y0 + d[1], settle_ms=600).raw())))
    settle = waits[-1]
    for w in waits:
        m.goto(x=x0 + d[0] - back, y=y0 + d[1] - back)
        if np.hypot(*(shift(asnp(pre(m.snap(x=x0 + d[0], y=y0 + d[1], settle_ms=w).raw()))) - late)) < max(0.05, sigma / 3):
            settle = w
            break
    m.goto(x=x0, y=y0)
    cal.set("stage", dict(sigma_um=sigma, backlash_um=backlash, sides_um=sides, settle_ms=settle, n=n), _who(m))
    _say(log, f"stage: repeatability {sigma:.3f} um, backlash up to {backlash:.2f} um, settles in {settle} ms")
    return cal.items["stage"]


def filter_band(m, objective, ambient=None, log=None) -> dict:
    """the phase correlation's band from the coherence of real overlaps: 3 x 3 frames, every pair aligned, the
    coherence gamma(k) of the aligned crops averaged over pairs; k_hi where gamma falls below 0.5"""
    from .register import _crops
    cal = Calibration(objective, ambient)
    if cal.M is None:
        raise RuntimeError("calibrate the orientation first")
    p = Params.load(cal.obj)
    p.subpatches = 1
    G, ST = _grid_frames(m, cal, 0.3, 3, 3, 2, 30.0)
    W, H = cal.frame_size
    pairs = find_pairs(ST @ (cal.M / 2).T, W // 2, H // 2, 0.3)
    R = int(np.abs(cal.M / 2).max() * 5 + 15)
    register_pairs(pairs, lambda k: G[k], p, R)
    ok = [pr for pr in pairs if pr.ok]
    if len(ok) < 3:
        raise RuntimeError("filter: too few pairs match -- move to a textured place")
    nb = 40
    num = np.zeros(nb, complex); da = np.zeros(nb); db = np.zeros(nb)
    for pr in ok:
        si = np.round(pr.s)
        a, b, _ = _crops(G[pr.a], G[pr.b], si, (256, 256))
        if a.shape != (256, 256):
            continue
        fr = pr.s - si
        ky, kx = np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256), indexing="ij")
        Fa = np.fft.fft2(a - a.mean())
        Fb = np.fft.fft2(b - b.mean()) * np.exp(-2j * np.pi * (kx * fr[0] + ky * fr[1]))
        k = np.hypot(kx, ky)
        idx = np.minimum((k / 0.5 * nb).astype(int), nb - 1)
        num += np.bincount(idx.ravel(), (Fa * np.conj(Fb)).ravel().real, nb) + 1j * np.bincount(idx.ravel(), (Fa * np.conj(Fb)).ravel().imag, nb)
        da += np.bincount(idx.ravel(), (np.abs(Fa) ** 2).ravel(), nb)
        db += np.bincount(idx.ravel(), (np.abs(Fb) ** 2).ravel(), nb)
    gam = np.abs(num) / np.sqrt(np.maximum(da * db, 1e-30))
    kc = (np.arange(nb) + 0.5) / nb * 0.5
    below = np.nonzero((gam < 0.5) & (kc > 0.02))[0]
    k_hi = float(np.clip(kc[below[0]] if len(below) else 0.25, 0.04, 0.25))
    k_lo = 0.01
    cal.set("filter", dict(k_lo=k_lo, k_hi=k_hi, alpha=0.8, coherence=[kc.tolist(), gam.tolist()], pairs=len(ok)), _who(m))
    _say(log, f"filter: coherence above 0.5 up to {k_hi:.3f} cycles/px (half size): band {k_lo}..{k_hi:.3f}")
    return cal.items["filter"]


# ----------------------------------------------------------------------------- everything, in order
ALL_STEPS = ["exposure", "dark", "flat", "focus", "orientation", "distortion", "orientation", "stage", "filter", "scale"]


def calibrate_all(m, objective, ambient, lattice, ask, log=None, only_missing=True, on_step=None) -> list:
    """every calibration MStitch needs for this objective and room light, in order; the operator is asked to
    put the stage where each step needs it.  only_missing: steps already valid are skipped (a new exposure makes
    the dark and the flat new too)."""
    cal = Calibration(objective, ambient)
    have = {c.item: c.ok for c in cal.check(exposure_ms=float(m.camera.exposure_ms), light_level=int(m.light.level),
                                            lattice=lattice)}
    obj = cal.obj
    need = {s for s in ALL_STEPS if not only_missing or not have.get(s, False)} - {"focus"}
    if "exposure" in need:
        need |= {"dark", "flat"}
    if "distortion" in need:
        need.add("orientation")                    # again after the distortion: measured on corrected frames
    geometry = {"orientation", "distortion", "stage", "filter", "scale"}
    todo = [s for s in ALL_STEPS if s in need or (s == "focus" and need & geometry)]
    if not todo:
        _say(log, f"{obj}: everything calibrated for '{ambient}'")
        return []
    say = {
        "exposure": f"{obj}: put a textured part of the substrate (crosses, crystals) under the objective and focus "
                    "by eye. The lamp level stays as it is now for every scan with this room light.",
        "flat": "Flat field: the stage will wander +-300 um around here. Stay over the substrate (no edge of the "
                "chip, no large dirt nearby).",
        "focus": "Geometry (focus, orientation, distortion, stage, filter): stay on a textured spot; the stage makes "
                 "small grids around it and finds the focus itself. Do not touch the microscope.",
        "scale": f"Scale: move onto the lattice of crosses ({lattice or 'el56'}) so several crosses are in view, focus "
                 "by eye.",
    }
    done = []
    asked = set()
    for k, step in enumerate(todo):
        if on_step:
            on_step(step, k, len(todo))
        q = say.get(step)
        if q and step not in asked:
            asked.add(step)
            if not ask(q):
                raise RuntimeError(f"stopped before {step}")
        if step == "scale":
            focus(m, objective, ambient=ambient, log=log)
            scale(m, objective, lattice or "el56", ambient=ambient, log=log)
        elif step == "dark":
            dark(m, objective, ask, ambient=ambient, log=log)
        elif step == "filter":
            filter_band(m, objective, ambient=ambient, log=log)
        else:
            globals()[step](m, objective, ambient=ambient, log=log)
        done.append(step)
    _say(log, f"{obj}: calibrated {', '.join(dict.fromkeys(done))} for '{ambient}'; kept on this PC for every project")
    return done
