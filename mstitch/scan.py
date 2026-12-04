r"""A scan, from the gate to the confirmed map.

    sc = Scanner(m, objective="10x", region=(x0, y0, x1, y1), lattice="el56", out="scans/chip7")
    result = sc.run()            # events go to sc.on_event (JSON lines on the command line)

1  gate: every calibration of the objective present and fresh (calib.Calibration.check), the lattice chosen, the
   temporary space within the budget -- otherwise refused before the stage moves.
2  pass: the snake; frames prepared on the GPU while the stage moves (dark, flat, half-size grey, distortion) and
   registered in batches as soon as both frames of a pair are in.  After the first rows the pairs are checked:
   if too many fail (focus, exposure, an empty substrate), the scan stops at once and says why.
3  zero approximation: linear least squares, pairs + stage.
4  crosses found in every frame, put into the drawing's coordinates, named by the lattice; candidates off the
   lattice are not crosses; 15 % of the nodes kept out for validation.  Linear again with the crosses.
5  nonlinear least squares with every term (frames, scale A, distortion, stage scale/rotation, shift), outliers
   out (limited), repeated.
6  quality: held-out crosses vs the lattice, chi^2 of pairs and crosses, outlier shares, physics (stage scale,
   change of A and of the distortion vs the calibration).  Bad frames -> the same snake shifted a little in X
   takes them again; repeated up to max_reshoot_rounds.
7  stability: another pass with the grid shifted and the snake from the opposite corner; both must agree within
   stability_um; up to max_passes.  Then one solve over all frames.
8  map + crosses + uncertainty map + summary; the temporary frames are deleted.  If the limits are not met the
   scan is reported as FAILED and no map is offered as the result.
"""
from __future__ import annotations

import json
import queue
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import backend
from .backend import asnp, asxp, xp
from .calib import Calibration, NotReady
from .config import Params, objective_key
from .crosses import LATTICES, assign, detect
from .optics import frame_geom
from .plan import Variant, shifted, snake
from .prep import Prep, saturation, sharpness
from .register import Pair, find_pairs, register_pairs
from .solve import Problem, Solution, linear, nonlinear, stage_affine


class ScanFailed(RuntimeError):
    pass


# ----------------------------------------------------------------------------- temporary frames
class FrameStore:
    """Prepared frames on disk, deleted at the end.
    grey:   uint16 = round(64 * grey), zlib -- steps of 1/64 count, 50x finer than the sensor's own 1 count, so
            the stitch loses nothing (the grey frame is what is registered); about half the size of float16
    colour: 'full' -- half-size RGB per frame (scans up to big_scan frames);
            'thumb' -- RGB shrunk by `k` (block mean), so the whole colour map fits map_budget_mb;
            None -- no colour."""

    SCALE = 64.0

    def __init__(self, budget_gb: float, root: Path | None = None, colour: str | None = "full", k: int = 1):
        self.dir = Path(tempfile.mkdtemp(prefix="mstitch_", dir=root))
        self.budget = budget_gb * 2**30
        self.colour, self.k = colour, max(int(k), 1)
        self.meta = []                     # per frame: dict(id, stage, cmd, row, col, tag, sharp)
        self._cache: dict = {}
        self._lock = threading.Lock()

    @property
    def bytes(self) -> int:
        return sum(f.stat().st_size for f in self.dir.glob("*.npz"))

    def add(self, g, rgb, meta) -> int:
        k = len(self.meta)
        g16 = np.clip(np.round(asnp(g) * self.SCALE), 0, 65535).astype(np.uint16)
        np.savez_compressed(self.dir / f"g{k:05d}.npz", g=g16)
        if rgb is not None and self.colour:
            r8 = asnp(rgb)
            if self.colour == "thumb" and self.k > 1:
                h, w = r8.shape[0] // self.k * self.k, r8.shape[1] // self.k * self.k
                r8 = r8[:h, :w].reshape(h // self.k, self.k, w // self.k, self.k, 3).mean((1, 3)).astype(np.uint8)
            np.savez_compressed(self.dir / f"c{k:05d}.npz", c=r8)
        self.meta.append(dict(meta, id=k))
        if k % 20 == 0 and self.bytes > self.budget:
            raise ScanFailed(f"temporary frames exceed the budget ({self.budget/2**30:.1f} GB): scan a smaller region")
        return k

    def grey(self, k):
        with self._lock:
            if k not in self._cache:
                if len(self._cache) > 96:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[k] = np.load(self.dir / f"g{k:05d}.npz")["g"].astype(np.float32) / self.SCALE
            return self._cache[k]

    def rgb(self, k):
        f = self.dir / f"c{k:05d}.npz"
        return np.load(f)["c"] if f.exists() else None

    def drop_grey(self, ids):
        """the grey frames of a finished pass (its pairs and crosses are measured): disk back"""
        for k in ids:
            (self.dir / f"g{k:05d}.npz").unlink(missing_ok=True)
            self._cache.pop(k, None)

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        self._cache.clear()


# ----------------------------------------------------------------------------- the scan
class Scanner:
    def __init__(self, m, objective, region, lattice: str, out, params: Params | None = None, on_event=None,
                 interactive: bool = True, cal: Calibration | None = None, colour: bool = True, ambient: str | None = None,
                 focus_points=None, autofocus: bool = True):
        self.m = m
        self.obj = objective_key(objective)
        self.region = tuple(map(float, region))
        self.lattice = lattice
        self.L = LATTICES.get(lattice) if lattice else None
        self.out = Path(out)
        self.p = params or Params.load(self.obj)
        self.cal = cal or Calibration(self.obj, ambient)
        self.autofocus = autofocus
        self.focus_points = [tuple(map(float, p)) for p in (focus_points or [])]   # (x, y, z) set by the operator for this objective
        # what the calibrations measured, unless the user set it in the summary window
        ov = Params.overrides(self.obj)
        f, st = self.cal.items.get("filter"), self.cal.items.get("stage")
        if f:
            for k in ("k_lo", "k_hi", "alpha"):
                if k not in ov and k in f:
                    setattr(self.p, k, float(f[k]))
        if st:
            if "stage_sigma_um" not in ov:
                self.p.stage_sigma_um = max(1.5 * st["sigma_um"], 0.2)
            if "settle_ms" not in ov:
                self.p.settle_ms = float(max(st["settle_ms"], 10))
        self.on_event = on_event or (lambda e: print(json.dumps(e, ensure_ascii=False), flush=True))
        self.interactive = interactive
        self.colour = colour
        self.pairs: list[Pair] = []
        self.crosses = []
        self.log = []
        self.t0 = time.time()

    # ---- events
    def emit(self, level, code, msg, **data):
        e = dict(event=code, level=level, msg=msg, t=round(time.time() - self.t0, 1), **data)
        self.log.append(e)
        self.on_event(e)

    # ---- 1 gate
    def gate(self):
        exp = float(self.m.camera.exposure_ms)
        light = int(self.m.light.level)
        ok, checks = self.cal.ready(exposure_ms=exp, light_level=light, region=self.region, lattice=self.lattice)
        for c in checks:
            self.emit("info" if c.ok and not c.warn else ("warn" if c.ok else "error"), "gate", str(c), item=c.item, ok=c.ok)
        if not ok:
            raise NotReady(checks)
        W, H = self.cal.frame_size
        plan0, _ = snake(self.region, self.cal.M, W, H, self.p.overlap)
        n = len(plan0)
        self.n_frames = n
        px = (W // 2) * (H // 2)
        # big scans: grey for the stitch, a colour map shrunk to map_budget_mb for the eye (mc-operator)
        self.big = n > self.p.big_scan
        if self.big:
            area = n * px * (1 - self.p.overlap) ** 2                      # map pixels at full resolution
            self.k = max(1, int(np.ceil(np.sqrt(area * 3 * 1.1 / (self.p.map_budget_mb * 2**20)))))
            self.colour_mode = "thumb" if self.colour else None
        else:
            self.k, self.colour_mode = 1, ("full" if self.colour else None)
        grey = 1.25 * px                                                    # bytes per frame, compressed (measured)
        col = 0 if not self.colour_mode else (3 * px * 0.6 if self.k == 1 else 3 * px / self.k ** 2)
        # big scans keep only the frames of the pass being taken (earlier passes: pairs and crosses kept)
        need = n * (grey + col) * (1.2 if self.big else self.p.max_passes)
        if need > self.p.temp_budget_gb * 2**30:
            raise ScanFailed(f"{n} frames need {need/2**30:.1f} GB of temporary space > {self.p.temp_budget_gb} GB: "
                             "scan a smaller region")
        if self.big:
            self.emit("info", "plan", f"{n} frames: stitched in grey, the colour map shrunk {self.k}x to <= "
                      f"{self.p.map_budget_mb:.0f} MB")
        self.emit("info", "plan", f"{len(plan0)} frames per pass, up to {self.p.max_passes} passes", frames=len(plan0),
                  backend=backend.info())

    # ---- 2 acquisition (prep + registration in a worker, on the GPU, while the stage moves)
    def capture(self, plan, tag: str, early_check=True):
        W, H = self.cal.frame_size
        Mh = self.cal.M_half
        q: queue.Queue = queue.Queue(maxsize=8)
        new_ids = []
        sent = [0]
        err = []

        def worker():
            while True:
                item = q.get()
                if item is None:
                    return
                try:
                    raw, meta = item
                    g = self.prep(raw)
                    meta["sharp"] = sharpness(g)
                    rgb = self.prep.rgb(raw) if self.store.colour else None
                    k = self.store.add(g, rgb, meta)
                    new_ids.append(k)
                except Exception as e:                          # noqa: BLE001
                    err.append(e)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        rows_done = set()
        b = self.p.back_um
        for n, (j, i, x, y) in enumerate(plan):
            if err:
                break
            z = self.cal.plane_z(x, y)
            self.m.goto(x=x - b, y=y - b, z=z)
            f = self.m.snap(x=x, y=y, z=z, settle_ms=self.p.settle_ms)
            raw = f.raw()
            if self.p.average > 1:
                acc = raw.astype(np.float32)
                for _ in range(self.p.average - 1):
                    acc += self.m.snap().raw()
                raw = acc / self.p.average
            if n == 0:
                s = saturation(raw)
                if not s["ok"]:
                    q.put(None)
                    raise ScanFailed(f"saturated at the first frame (p99.9 = {100*s['p999_frac']:.0f} % of full scale): "
                                     "recalibrate the exposure")
            q.put((raw, dict(cmd=[x, y, z], stage=list(f.xyz_um[:2]), row=j, col=i, tag=tag, t=time.time())))
            sent[0] += 1
            self.emit("info", "frame", f"{tag}: {n + 1}/{len(plan)}", done=n + 1, total=len(plan))
            if early_check and j not in rows_done:
                rows_done.add(j)
                if len(rows_done) == self.p.early_check_rows + 1:
                    t_w = time.time()
                    while len(new_ids) + len(err) < sent[0] and time.time() - t_w < 60:
                        time.sleep(0.02)
                    self._early_check(list(new_ids))
        q.put(None)
        th.join()
        if err:
            raise ScanFailed(f"frame preparation failed: {err[0]}")
        return new_ids

    def _early_check(self, ids):
        ids = [k for k in ids if k < len(self.store.meta)]
        if len(ids) < 3:
            return
        prs = self._pairs_among(ids)
        register_pairs(prs, self.store.grey, self.p, self.R)
        if not prs:
            return
        bad = np.mean([not pr.ok for pr in prs])
        sh = np.array([self.store.meta[k]["sharp"] for k in ids])
        ref = self.cal.items.get("focus", {}).get("sharpness")
        msg = f"first rows: {100*(1-bad):.0f} % of {len(prs)} pairs good"
        if ref:
            msg += f", sharpness {np.median(sh)/ref:.2f} of the focus calibration"
        self.emit("info", "early", msg)
        if bad > self.p.early_max_bad:
            why = [f"{100*bad:.0f} % of the pairs fail after {self.p.early_check_rows} rows"]
            if ref and np.median(sh) < 0.5 * ref:
                why.append("frames much less sharp than at the focus calibration: the focus plane is off")
            why.append("worst pairs: " + "; ".join(f"{pr.a}-{pr.b} {pr.why}" for pr in sorted(prs, key=lambda p: p.rho)[:3]))
            raise ScanFailed("stopped early: " + ". ".join(why))

    # ---- pairs
    @property
    def R(self):
        rep = self.p.stage_sigma_um * 3 + self.p.back_um * 0
        return int(np.ceil(np.abs(self.cal.M_half).max() * (rep + 2.0) + self.p.search_margin_px))

    def _pred_pos(self, ids):
        st = np.array([self.store.meta[k]["stage"] for k in ids])
        return st @ self.cal.M_half.T

    def _pairs_among(self, ids, only_with=None):
        W, H = self.cal.frame_size
        prs = find_pairs(self._pred_pos(ids), W // 2, H // 2, self.p.min_overlap, ids=ids)
        if only_with is not None:
            s = set(only_with)
            prs = [p for p in prs if p.a in s or p.b in s]
        return prs

    # ---- 3-5 solve
    def problem(self, ids, with_crosses=True, fit_B=True) -> Problem:
        W, H = self.cal.frame_size
        idmap = {k: n for n, k in enumerate(ids)}
        prs = []
        for pr in self.pairs:
            if pr.a in idmap and pr.b in idmap and pr.s is not None:
                q = Pair(idmap[pr.a], idmap[pr.b], pr.pred, pr.s, pr.cov, pr.psr, pr.rho, pr.ok, pr.why, pr.sub, pr.peak)
                q._src = pr
                prs.append(q)
        crs = []
        if with_crosses:
            for c in self.crosses:
                if c.frame in idmap:
                    c2 = replace(c, frame=idmap[c.frame])
                    c2._src = c
                    crs.append(c2)
        D = self.cal.distortion
        P = Problem(W // 2, H // 2, np.array([self.store.meta[k]["stage"] for k in ids]), self.B_cal,
                    0.02 if fit_B else 1e-9, D, self.p.stage_sigma_um, self.L["pitch"] if self.L else 0.0,
                    0.02 if self.lattice == "el56" else 0.1, prs, crs, self.p.distortion_prior, self.p.loss, self.p.f_scale)
        return P

    def solve(self, ids, label):
        P = self.problem(ids)
        S0 = self.B_cal @ self.cal.M_half
        X, _ = linear(P, S0)
        self.emit("info", "solve", f"{label}: zero approximation (pairs + stage)")
        # crosses
        if self.L:
            self._name_crosses(P, X, ids)
            X, O = linear(P, S0, use_crosses=True)
        else:
            O = np.zeros(2)
        S, t0 = stage_affine(P.stage, X)
        init = Solution(X=X, B=self.B_cal.copy(), theta=None, S=S, t0=t0, O=O)
        # one pass has too few frames to refine the distortion reliably: only the solve over all passes does
        fit_th = label == "final"
        sol = nonlinear(P, init, fit_theta=fit_th, fit_B=bool(self.L))
        # variance components: the ECC and cross-centre sigmas are scaled so that each group's residuals match
        # them (robust: the largest 10 % left out); the factors are reported and limited in quality()
        self.var_pair, self.var_cross = self._variance_factors(P, sol)
        for pr in P.pairs:
            pr.cov = pr.cov * self.var_pair
            pr.sub = [(x, s_, c_ * self.var_pair) for (x, s_, c_) in pr.sub]
        for cr in P.crosses:
            cr.sigma *= np.sqrt(self.var_cross)
        P.sigma_fab *= np.sqrt(self.var_cross)
        sol = nonlinear(P, sol, fit_theta=fit_th, fit_B=bool(self.L))
        # outliers: limited share, then once more
        for _ in range(2):
            dropped = self._outliers(P, sol)
            if not dropped:
                break
            sol = nonlinear(P, sol, fit_theta=fit_th, fit_B=bool(self.L))
        for c in P.crosses:
            c._src.resid, c._src.use = c.resid, c.use
        for pr in P.pairs:
            pr._src.ok, pr._src.why = pr.ok, pr.why
        return P, sol

    @staticmethod
    def _variance_factors(P, sol):
        def trimmed(v):
            v = np.sort(v[np.isfinite(v)])
            return float(np.mean(v[:max(1, int(0.9 * len(v)))])) if len(v) else 1.0
        okp = np.array([pr.ok for pr in P.pairs], bool)
        fp = trimmed(sol.pair_chi[okp] ** 2) if okp.any() else 1.0
        used = [c for c in P.crosses if c.use and not c.hold and c.idx is not None and c.resid is not None]
        if used:
            sig = np.array([np.hypot(np.linalg.norm(P.B0, 2) * c.sigma, P.sigma_fab) for c in used])
            fc = trimmed((np.hypot(*np.array([c.resid for c in used]).T) / sig) ** 2 / 2)
        else:
            fc = 1.0
        return max(fp, 1.0), max(fc, 1.0)

    def _name_crosses(self, P, X, ids):
        c, _ = frame_geom(P.W, P.H)
        if not P.crosses:
            return
        Wd = np.array([X[cr.frame] + P.B0 @ (cr.q - c) for cr in P.crosses])
        tol = self.p.lattice_tol_frac * P.pitch
        O, idx, res, ok = assign(Wd, P.pitch, tol)
        nodes = {}
        for cr, i, k in zip(P.crosses, idx, ok):
            cr.idx = tuple(int(v) for v in i) if k else None
            cr.use = bool(k)
            if k:
                nodes.setdefault(cr.idx, []).append(cr)
        # held out: a share of the nodes (all observations of a node), fixed by its index (same in every solve)
        for node, lst in nodes.items():
            h = (hash(node) % 1000) / 1000 < self.p.cross_holdout
            for cr in lst:
                cr.hold = h
        for cr in P.crosses:
            cr._src.idx, cr._src.use, cr._src.hold = cr.idx, cr.use, cr.hold
        n_off = int((~ok).sum())
        self.emit("info", "crosses", f"{len(nodes)} lattice nodes, {int(ok.sum())} observations, {n_off} candidates off "
                  f"the lattice (not crosses)", nodes=len(nodes), off=n_off)

    def _outliers(self, P, sol):
        dropped = 0
        chi = sol.pair_chi
        okp = np.array([pr.ok for pr in P.pairs])
        lim = max(int(self.p.max_pair_outliers * okp.sum()), 1)
        order = np.argsort(-np.nan_to_num(chi))
        for k in order[:lim]:
            if P.pairs[k].ok and chi[k] > 5:
                P.pairs[k].ok, P.pairs[k].why = False, f"outlier chi {chi[k]:.1f}"
                dropped += 1
        if P.crosses:
            sig = np.array([np.hypot(np.linalg.norm(P.B0, 2) * c.sigma, P.sigma_fab) for c in P.crosses])
            r = np.array([np.hypot(*c.resid) if c.resid is not None else 0 for c in P.crosses]) / sig
            used = np.array([c.use and not c.hold and c.idx is not None for c in P.crosses])
            lim = max(int(self.p.max_cross_outliers * used.sum()), 1)
            for k in np.argsort(-r)[:lim]:
                if used[k] and r[k] > 5:
                    P.crosses[k].use = False
                    P.crosses[k].flags += " outlier"
                    dropped += 1
        return dropped

    # ---- 6 quality
    def quality(self, P: Problem, sol: Solution) -> dict:
        p = self.p
        q = {}
        okp = np.array([pr.ok for pr in P.pairs])
        q["pairs"] = int(len(P.pairs)); q["pairs_ok"] = int(okp.sum())
        q["pair_outliers"] = float(np.mean([("outlier" in pr.why) for pr in P.pairs])) if P.pairs else 0
        q["chi2_pairs"] = sol.chi2_pairs
        q["pair_var_factor"] = float(getattr(self, "var_pair", 1.0))
        q["cross_var_factor"] = float(getattr(self, "var_cross", 1.0))
        cr = P.crosses
        used = [c for c in cr if c.use and not c.hold and c.idx is not None]
        hold = [c for c in cr if c.hold and c.idx is not None]
        q["crosses_used"] = len(used); q["crosses_held"] = len(hold)
        q["nodes"] = len({c.idx for c in cr if c.idx is not None})
        q["cross_outliers"] = float(np.mean(["outlier" in c.flags for c in cr if c.idx is not None])) if used else 0
        q["chi2_crosses"] = sol.chi2_cross
        hr = np.array([c.resid for c in hold if c.resid is not None and np.all(np.isfinite(c.resid))]).reshape(-1, 2)
        q["holdout_rms_um"] = float(np.sqrt((hr ** 2).sum(1).mean())) if len(hr) else np.nan
        ur = np.array([c.resid for c in used if c.resid is not None]).reshape(-1, 2)
        q["cross_rms_um"] = float(np.sqrt((ur ** 2).sum(1).mean())) if len(ur) else np.nan
        sc = np.linalg.svd(sol.S, compute_uv=False)
        q["stage_scale"] = sc.tolist()
        q["stage_rot_deg"] = float(np.degrees(np.arctan2(sol.S[1, 0], sol.S[0, 0])))
        dB = np.linalg.norm(sol.B - self.B_cal) / np.linalg.norm(self.B_cal)
        q["A_change"] = float(dB)
        from .optics import Distortion
        D = Distortion(P.W, P.H, P.D0.degree)
        q["distortion_change_px"] = float(2 * np.hypot(*D.delta(D.field()[0], sol.theta).T).max()) if len(sol.theta) else 0.0
        q["sigma_frame_um_max"] = float(np.nanmax(sol.sigma_X)) if sol.sigma_X is not None else np.nan
        px_um = float(np.sqrt(abs(np.linalg.det(np.linalg.inv(sol.B)))))
        q["px_per_um_half"] = px_um
        # verdict
        fails = []
        if self.L:
            if not np.isfinite(q["holdout_rms_um"]):
                fails.append("no held-out crosses to validate (no crosses found on the lattice)")
            elif q["holdout_rms_um"] > p.target_um:
                fails.append(f"held-out crosses {q['holdout_rms_um']:.3f} um > target {p.target_um} um")
        if q["pair_outliers"] > p.max_pair_outliers:
            fails.append(f"pair outliers {100*q['pair_outliers']:.1f} % > {100*p.max_pair_outliers:.0f} %")
        if q["cross_outliers"] > p.max_cross_outliers:
            fails.append(f"cross outliers {100*q['cross_outliers']:.1f} % > {100*p.max_cross_outliers:.0f} %")
        q["warnings"] = []
        if q["pair_var_factor"] > p.max_chi2:
            msg = (f"pair residuals {np.sqrt(q['pair_var_factor']):.1f}x their ECC sigma (limit {np.sqrt(p.max_chi2):.0f}x)")
            # the crosses are the truth: when the held-out ones meet the target, the pairs' formal sigma is only
            # optimistic (real frames: correlated noise, texture-poor overlaps) -- weighed down by the solve, said,
            # not a failure
            if self.L and np.isfinite(q["holdout_rms_um"]) and q["holdout_rms_um"] <= p.target_um:
                q["warnings"].append(msg + ": the held-out crosses meet the target, the pairs' sigma is just optimistic")
            else:
                fails.append(msg + ": the shifts disagree -- distortion or scale calibration off, or the stage moved "
                                   "during exposure")
        if max(abs(s - 1) for s in sc) > p.max_stage_scale_dev:
            fails.append(f"stage scale {sc.round(4).tolist()} off by > {100*p.max_stage_scale_dev:.1f} %: the stage's "
                         "predictions miss -- recalibrate the orientation")
        elif max(abs(s - 1) for s in sc) > 0.005:
            q["warnings"].append(f"stage scale {sc.round(4).tolist()} vs the drawing (absorbed by the solve; the crosses hold the map)")
        if self.L and dB > p.max_A_change:
            fails.append(f"scale A moved {100*dB:.2f} % from its calibration: recalibrate the scale")
        if q["distortion_change_px"] > max(2 * 3 * (self.cal.distortion.boot_max if self.cal.distortion else 0), 0.3):
            fails.append(f"distortion differs by {q['distortion_change_px']:.2f} px from its calibration: recalibrate it")
        q["fails"] = fails
        q["ok"] = not fails
        return q

    def bad_frames(self, P: Problem, sol: Solution, ids) -> dict:
        """frames to take again (local id -> why)"""
        n = len(ids)
        good = np.zeros(n, int)
        chi_bad = np.zeros(n, int)
        for k, pr in enumerate(P.pairs):
            if pr.ok:
                good[pr.a] += 1; good[pr.b] += 1
            elif "outlier" in pr.why or pr.rho < self.p.min_rho:
                chi_bad[pr.a] += 1; chi_bad[pr.b] += 1
        has_cross = np.zeros(n, bool)
        for c in P.crosses:
            if c.use and c.idx is not None:
                has_cross[c.frame] = True
        out = {}
        for k in range(n):
            if good[k] == 0 and not has_cross[k]:
                out[k] = "no good pair and no cross"
            elif chi_bad[k] >= 2 and chi_bad[k] >= good[k]:
                out[k] = f"{chi_bad[k]} bad pairs"
        sx = sol.sigma_X
        if sx is not None and np.isfinite(sx).any():
            lim = max(3 * np.nanmedian(sx), self.p.target_um)
            for k in np.nonzero(sx > lim)[0]:
                out.setdefault(int(k), f"position uncertain ({sx[k]:.3f} um)")
        return out

    # ---- the whole scan
    def focus_first(self):
        """the focus plane of this sample, measured now when missing, stale or not covering the region"""
        from . import calibrate as C
        from .calib import DOF_UM, SESSION_ITEMS, fit_plane, plane_covers
        # the points of this objective near the region (the sample may hold old ones elsewhere: they do not count)
        if len(self.focus_points) >= 3:
            x0, y0, x1, y1 = self.region
            mx, my = 0.25 * (x1 - x0) + 500, 0.25 * (y1 - y0) + 500
            near = [p for p in self.focus_points if x0 - mx <= p[0] <= x1 + mx and y0 - my <= p[1] <= y1 + my]
            if len(near) >= 3:
                if len(near) < len(self.focus_points):
                    self.emit("info", "focus", f"{len(self.focus_points) - len(near)} focus point(s) far from the region left out")
                self.focus_points = near
        if len(self.focus_points) >= 3:
            d = fit_plane(self.focus_points)
            d["region"] = list(self.region)
            d["source"] = f"{len(self.focus_points)} focus points set in mc-operator for {self.obj}"
            if not plane_covers(d, self.region):
                # a plane is a plane: beyond its points it is extrapolated, not refused
                self.emit("warn", "focus", f"the focus points of {self.obj} do not surround the region: the plane is "
                          "extended beyond them (points near the corners make it surer)")
            # z set by hand is in whole motor steps: the plane cannot fit better than about one step
            from .prep import Z_MOTOR_UM
            lim = max(DOF_UM.get(self.obj, 3) / 4, Z_MOTOR_UM)
            if d["rms"] > lim:
                P = np.asarray(self.focus_points, float)
                c = d["coef"]
                r = P[:, 2] - (c[0] + c[1] * P[:, 0] + c[2] * P[:, 1])
                k = int(np.argmax(np.abs(r)))
                raise ScanFailed(f"the focus points of {self.obj} are {d['rms']:.2f} um off one plane (limit {lim:.2f}); "
                                 f"the worst: ({P[k, 0]:.0f}, {P[k, 1]:.0f}) z {P[k, 2]:.1f}, {r[k]:+.1f} um off: "
                                 f"set it again or delete it (Points tool)")
            self.cal.set("focus_plane", d, "mc-operator focus points")
            self.emit("info", "focus", f"focus plane from {len(self.focus_points)} points: tilt {d['tilt_um_per_mm']:.2f} um/mm, "
                      f"off the plane {d['rms']:.2f} um rms")
            return
        if not self.autofocus:
            # autofocus off: every frame at the z the scan starts at (the operator focused by hand)
            z = float(self.m.stage.position[2])
            x0, y0, x1, y1 = self.region
            d = fit_plane([(x0, y0, z), (x1, y0, z), (x0, y1, z), (x1, y1, z)])
            d["region"] = list(self.region)
            d["source"] = "autofocus off: the z the scan started at"
            self.cal.set("focus_plane", d, "mc-operator, autofocus off")
            self.emit("info", "focus", f"autofocus off: all frames at z = {z:.2f} um")
            return
        if self.focus_points:
            self.emit("warn", "focus", f"only {len(self.focus_points)} focus point(s) for {self.obj}: the plane is measured automatically")
        d = self.cal.item("focus_plane")
        fresh = bool(d) and time.time() - d.get("time", 0) < SESSION_ITEMS["focus_plane"] and plane_covers(d, self.region) \
            and d.get("rms", 1e9) <= DOF_UM.get(self.obj, 3) / 4
        if fresh:
            return
        self.emit("info", "focus", "measuring the focus plane over the region (corners and centre)")
        x0, y0, x1, y1 = self.region
        self.m.goto(x=(x0 + x1) / 2, y=(y0 + y1) / 2)
        log = lambda s: None if isinstance(s, dict) else self.emit("info", "focus", s)
        try:
            C.focus(self.m, self.obj, ambient=self.cal.ambient, log=log)
            C.focus_plane(self.m, self.obj, self.region, ambient=self.cal.ambient, log=log)
        except RuntimeError as e:
            raise ScanFailed(f"focus plane: {e}")
        self.cal = Calibration(self.obj, self.cal.ambient)

    def run(self):
        self.gate()
        try:
            self.focus_first()
        except ScanFailed as e:
            self.emit("error", "failed", str(e))
            return dict(ok=False, error=str(e), log=self.log)
        self.prep = Prep(self.cal)
        self.B_cal = np.linalg.inv(self.cal.A_half)
        self.store = FrameStore(self.p.temp_budget_gb, colour=self.colour_mode, k=self.k)
        try:
            return self._run()
        except (ScanFailed, NotReady) as e:
            self.emit("error", "failed", str(e))
            return dict(ok=False, error=str(e), log=self.log)
        finally:
            if not self.p.keep_frames:
                self.store.cleanup()
                self.emit("info", "cleanup", "temporary frames deleted")

    def trial(self):
        """a big scan starts with a trial: ~100 frames in the middle of the region, stitched and checked like the
        real one (2 passes); the scan goes on only if it passed, with the time per frame measured"""
        W, H = self.cal.frame_size
        from .plan import field_um
        f = field_um(self.cal.M, W, H) * (1 - self.p.overlap)
        n = int(np.sqrt(self.p.trial_frames))
        cx, cy = (self.region[0] + self.region[2]) / 2, (self.region[1] + self.region[3]) / 2
        sub = (cx - n * f[0] / 2, cy - n * f[1] / 2, cx + n * f[0] / 2, cy + n * f[1] / 2)
        if sub[2] - sub[0] >= self.region[2] - self.region[0] and sub[3] - sub[1] >= self.region[3] - self.region[1]:
            return None
        self.emit("info", "trial", f"trial scan: ~{n * n} frames in the middle of the region, 2 passes")
        p = self.p.updated({"max_passes": 2, "trial_frames": 0})
        t = time.time()
        tr = Scanner(self.m, self.obj, sub, self.lattice, self.out / "trial", params=p, on_event=self.on_event,
                     interactive=False, cal=self.cal, colour=False, ambient=self.cal.ambient,
                     focus_points=self.focus_points)
        tr.on_event = lambda e: self.on_event(dict(e, msg="trial: " + e.get("msg", "")))
        res = tr.run()
        shutil.rmtree(self.out / "trial", ignore_errors=True)
        q = res.get("quality", {})
        if not res.get("ok"):
            raise ScanFailed("trial scan failed, the big scan is not started: " + ("; ".join(q.get("fails", [])) or res.get("error", "")))
        per = (time.time() - t) / max(len(tr.store.meta), 1)
        eta = per * self.n_frames * 2 / 60
        self.emit("info", "trial", f"trial passed: held-out crosses {q.get('holdout_rms_um', float('nan')):.3f} um; "
                  f"the scan will take about {eta:.0f} min for 2 passes", eta_min=eta)
        return q

    def _run(self):
        W, H = self.cal.frame_size
        if self.big and self.p.trial_frames:
            self.trial()
        # every pass is a whole new snake: shifted by a little (reshoot_shift_frac of the field) and started from
        # the opposite corner, so the result cannot depend on where and how the snake went
        sh = self.p.reshoot_shift_frac
        variants = [Variant((0, 0), 0, "pass 1"), Variant((sh, sh * 0.7), 3, "pass 2"),
                    Variant((2 * sh, sh * 0.3), 1, "pass 3"), Variant((3 * sh, sh), 2, "pass 4")]
        passes, results = [], []
        for v in variants[:self.p.max_passes]:
            plan, pitch = snake(self.region, self.cal.M, W, H, self.p.overlap, v)
            if self.big and passes:                     # the previous pass's frames: measured, not needed any more
                self.store.drop_grey(passes[-1][1])
            ids = self.capture(plan, v.name, early_check=not passes)
            self._register_new(ids)
            P, sol = self._solve_and_find(ids, v.name)
            q = self.quality(P, sol)
            bad = self.bad_frames(P, sol, ids)
            self._report(v.name, q, bad, ids)
            passes.append((v, ids))
            results.append((P, sol, q))
            if len(passes) >= 2:
                st = self._stability(results[-2], results[-1])
                self.emit("info", "stability", f"passes {len(passes)-1} and {len(passes)} differ by {st:.3f} um "
                          f"(limit {self.p.stability_um})", diff_um=st)
                if st <= self.p.stability_um and q["ok"] and results[-2][2]["ok"]:
                    break
                if st <= self.p.stability_um:
                    # stable but short of the limits: another pass gives the same answer (the error is systematic:
                    # calibration, focus, bare frames), so the stitch is finished and shown with what failed
                    self.emit("warn", "stable", f"{v.name}: as the pass before it, still short of the limits: "
                              "more passes will not change it; the map is made and the summary says what failed")
                    break
            if bad or not q["ok"]:
                self.emit("warn", "reshoot", f"{v.name}: {len(bad)} bad frames / limits not met -- the whole region "
                          "again with the snake shifted", why={int(ids[k]): w for k, w in list(bad.items())[:20]})
        # one solve over the passes (big scans: no pairs between passes -- each pass is held by the crosses)
        all_ids = sorted({k for _, ids in passes for k in ids})
        if not self.big:
            self._register_new(all_ids, cross_pass=True)
        P, sol = self._solve_and_find(all_ids, "final")
        q = self.quality(P, sol)
        if len(passes) >= 2:
            q["stability_um"] = self._stability(results[-2], results[-1])
            if q["stability_um"] > self.p.stability_um:
                q["fails"].append(f"passes disagree by {q['stability_um']:.3f} um > {self.p.stability_um} um")
                q["ok"] = False
        else:
            q["fails"].append("only one pass: stability not shown (max_passes = 1)")
            q["ok"] = False
        self._report("final", q, {}, all_ids)
        from .render import render_all
        # the map from the frames still on disk (big scans: the last pass), placed by the solve over all passes
        on_disk = [k for k in all_ids if (self.store.dir / f"g{k:05d}.npz").exists()]
        res = render_all(self, P, sol, q, all_ids, draw=on_disk, k=self.k)
        if self.interactive:
            from .summary import show_summary
            # the stitch is done here: what follows is the operator's time at the summary window
            self.emit("info", "summary", "the summary window is open: confirm or decline it")
            decision, changed = show_summary(res, self.p, self.obj)
            res["decision"] = decision
            if decision == "decline" and changed:
                self.p.updated(changed).save_overrides(self.obj)
                self.emit("info", "params", "changed parameters saved for the next scan", changed=changed)
        else:
            res["decision"] = "confirm" if q["ok"] else "decline"
        res["ok"] = bool(q["ok"]) and res["decision"] == "confirm"
        (self.out / "result.json").write_text(json.dumps({k: v for k, v in res.items() if k not in ("figures", "windows")},
                                                         indent=1, default=_js), encoding="utf-8")
        if q["ok"]:
            self.emit("info", "done", f"map ready: {self.out}", out=str(self.out), quality=q)
        else:
            self.emit("error", "failed", "stitch FAILED the quality limits -- the map is not a result: " + "; ".join(q["fails"]),
                      out=str(self.out), quality=q)
        return res

    def _register_new(self, ids, against=None, cross_pass=False):
        have = {(p.a, p.b) for p in self.pairs}
        base = list(ids) + (list(against) if against else [])
        prs = [p for p in self._pairs_among(sorted(set(base)), only_with=None if cross_pass or against is None else ids)
               if (p.a, p.b) not in have]
        if prs:
            t = time.time()
            register_pairs(prs, self.store.grey, self.p, self.R)
            self.pairs += prs
            self.emit("info", "pairs", f"{len(prs)} pairs registered in {time.time()-t:.1f} s, "
                      f"{sum(p.ok for p in prs)} good", n=len(prs))
        # crosses in the new frames
        if self.L:
            seen = set(ids) | {p.a for p in prs} | {p.b for p in prs}
            new_frames = sorted(seen - getattr(self, "_cross_done", set()))
            if new_frames:
                cs, self.polarity = detect(self.store.grey, new_frames, self.cal.A_half, self.lattice, self.p,
                                           getattr(self, "polarity", self.cal.items.get("scale", {}).get("polarity", 0)))
                self.crosses += cs
                self._cross_done = getattr(self, "_cross_done", set()) | set(new_frames)

    def _solve_and_find(self, ids, label):
        P, sol = self.solve(ids, label)
        return P, sol

    def _stability(self, r1, r2) -> float:
        """how much two passes' solutions differ, um: the lattice residuals of the nodes both saw (rms), the
        distortion fields (max), and -- without crosses -- the scale/rotation A over the region"""
        (P1, s1, q1), (P2, s2, q2) = r1, r2
        ext = np.hypot(self.region[2] - self.region[0], self.region[3] - self.region[1])
        dA = np.linalg.norm(s1.B - s2.B, 2) / np.linalg.norm(s1.B, 2) * ext
        from .optics import Distortion
        D = Distortion(P1.W, P1.H, P1.D0.degree)
        g = D.field(9, 7)[0]
        d1 = D.delta(g, s1.theta) if len(s1.theta) else np.zeros((len(g), 2))
        d2 = D.delta(g, s2.theta) if len(s2.theta) else np.zeros((len(g), 2))
        dD = float(np.sqrt(((d1 - d2) ** 2).sum(1).mean())) * np.linalg.norm(s1.B, 2)
        # per node: the mean residual of its observations in each pass and that mean's sigma
        def nodes(P):
            out = {}
            for c in P.crosses:
                if c.idx is not None and c.resid is not None and c.use:
                    s_ = np.hypot(np.linalg.norm(P.B0, 2) * c.sigma, P.sigma_fab)
                    out.setdefault(c.idx, []).append((c.resid, s_))
            return {k: (np.mean([r for r, _ in v], 0), np.sqrt(np.mean([s_ ** 2 for _, s_ in v]) / len(v))) for k, v in out.items()}
        n1, n2 = nodes(P1), nodes(P2)
        common = set(n1) & set(n2)
        if common:
            d2 = np.mean([np.sum((n1[k][0] - n2[k][0]) ** 2) for k in common])
            noise2 = np.mean([2 * (n1[k][1] ** 2 + n2[k][1] ** 2) for k in common])   # 2 coordinates
            dN = float(np.sqrt(max(d2 - noise2, 0.0)))          # what the crosses' own noise does not explain
        else:
            dN = 0.0
        # with crosses the map is held by them: a difference of A is not extrapolated over the region (it is
        # what the nodes' residuals and the distortion show); without crosses it is
        return float(max(dD, dN) if self.L and common else max(dA, dD, dN))

    def _report(self, label, q, bad, ids):
        lvl = "info" if q["ok"] else "warn"
        msg = (f"{label}: held-out crosses {q.get('holdout_rms_um', np.nan):.3f} um, pairs {q['pairs_ok']}/{q['pairs']} "
               f"chi2 {q['chi2_pairs']:.2f}, crosses {q['crosses_used']} (+{q['crosses_held']} held out) "
               f"chi2 {q['chi2_crosses']:.2f}, stage scale {np.round(q['stage_scale'], 4).tolist()}")
        if q["fails"]:
            msg += " | " + "; ".join(q["fails"])
        if bad:
            msg += f" | {len(bad)} frames to take again"
        self.emit(lvl, "quality", msg, quality=q)


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
