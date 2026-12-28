r"""A scan, from the gate to the confirmed map.

    sc = Scanner(m, objective="10x", region=(x0, y0, x1, y1), lattice="el56", out="scans/chip7")
    result = sc.run()            # events go to sc.on_event (JSON lines on the command line)

1  gate: every calibration of the objective present and fresh (calib.Calibration.check), the lattice chosen, the
   temporary space within the budget -- otherwise refused before the stage moves.
2  pass: the snake; frames prepared on the GPU while the stage moves (dark, flat, half-size grey, distortion) and
   registered in batches as soon as both frames of a pair are in.  After the first rows the pairs are checked:
   if too many fail (focus, exposure, an empty substrate), the scan stops at once and says why.
3  pairs: only frames that overlap by the stage; per pair one filtered phase correlation (searched within the
   stage's uncertainty round its prediction), the peak to 1/50 px by the upsampled DFT, checked once more at
   that shift (register.py).
4  crosses found in every frame, put into the drawing's coordinates with a first placement (pairs + stage),
   named by the lattice; candidates off the lattice are not crosses; 15 % of the nodes kept out for validation.
5  placement (solve.place): one linear least squares -- rigid frames, the camera -> drawing map B (the sample's
   rotation, the scale), the stage an affine map plus noise, the crosses on their nodes; the calibrated
   distortion already taken out of the frames.  The sigmas from the residuals (robust), outliers out, again.
6  quality: held-out crosses vs the lattice (the truth), outlier shares, physics (stage scale, scale vs its
   calibration).  The frames that failed are named.
7  map + crosses + summary; the temporary frames are deleted.  If the limits are not met the scan is reported
   as FAILED and no map is offered as the result.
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
from .solve import Problem, Solution, place, residuals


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
        need = n * (grey + col) * 1.2
        if need > self.p.temp_budget_gb * 2**30:
            raise ScanFailed(f"{n} frames need {need/2**30:.1f} GB of temporary space > {self.p.temp_budget_gb} GB: "
                             "scan a smaller region")
        if self.big:
            self.emit("info", "plan", f"{n} frames: stitched in grey, the colour map shrunk {self.k}x to <= "
                      f"{self.p.map_budget_mb:.0f} MB")
        self.emit("info", "plan", f"{len(plan0)} frames, one pass", frames=len(plan0),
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
        register_pairs(prs, self.store.grey, self.p, self.R, refine="dft")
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
        """one linear least squares (solve.place) with the physics in it: rigid frames, the camera -> drawing map B,
        the stage an affine map, the crosses on their nodes.  Then the sigmas from the residuals themselves
        (robust), outliers out, solved again -- a few times; each solve is one sparse factorisation."""
        P = self.problem(ids)
        S0 = self.B_cal @ self.cal.M_half
        sB = np.linalg.norm(self.B_cal, 2)
        sp_ = self.p.pair_sigma_px * sB                     # um
        t = time.time()
        X, B, S, t0 = place(P, S0, sp_, False)
        O = np.zeros(2)
        self.emit("info", "solve", f"{label}: first placement (pairs + stage)")
        use = bool(self.L)
        if use:
            # the crosses are put into the drawing with this first placement and named by the lattice
            self._name_crosses(P, X, ids)
            O = self.O_lattice
        scs = 1.0
        sol = None
        for it in range(4):
            X, B, S, t0 = place(P, S0, sp_, use, scs, O)
            sol = residuals(P, Solution(X=X, B=B, theta=np.zeros(0), S=S, t0=t0, O=O), sp_, scs)
            # the sigmas the residuals show (median absolute deviation: outliers do not inflate it)
            okp = np.array([pr.ok for pr in P.pairs], bool)
            if okp.sum() >= 5:
                r = np.abs(sol.pair_resid[okp]).ravel()
                sp_new = max(1.4826 * float(np.median(r)), 0.002)
            else:
                sp_new = sp_
            scs_new = scs
            if use:
                ur = [c for c in P.crosses if c.use and not c.hold and c.idx is not None and c.resid is not None]
                if len(ur) >= 5:
                    sig = np.array([np.hypot(sB * c.sigma, P.sigma_fab) for c in ur])
                    z = np.abs(np.array([c.resid for c in ur]) / sig[:, None]).ravel()
                    scs_new = max(1.4826 * float(np.median(z)), 1.0)
            changed = abs(sp_new / sp_ - 1) > 0.05 or abs(scs_new / scs - 1) > 0.05
            sp_, scs = sp_new, scs_new
            sol = residuals(P, sol, sp_, scs)
            dropped = self._outliers(P, sol, scs)
            if not dropped and not changed:
                break
        if dropped or changed:
            X, B, S, t0 = place(P, S0, sp_, use, scs, O)
            sol = residuals(P, Solution(X=X, B=B, theta=np.zeros(0), S=S, t0=t0, O=O), sp_, scs)
        self.sig_pair_um, self.var_pair, self.var_cross = sp_, 1.0, scs ** 2
        self.emit("info", "solve", f"{label}: solved in {time.time() - t:.1f} s; pairs agree to {sp_:.4f} um (sigma), "
                  f"crosses x{scs:.2f} their own sigma")
        for c in P.crosses:
            c._src.resid, c._src.use = c.resid, c.use
        for pr in P.pairs:
            pr._src.ok, pr._src.why = pr.ok, pr.why
        return P, sol

    def _name_crosses(self, P, X, ids):
        c, _ = frame_geom(P.W, P.H)
        if not P.crosses:
            return
        Wd = np.array([X[cr.frame] + P.B0 @ (cr.q - c) for cr in P.crosses])
        tol = self.p.lattice_tol_frac * P.pitch
        O, idx, res, ok = assign(Wd, P.pitch, tol)
        self.O_lattice = np.asarray(O, float)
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

    def _outliers(self, P, sol, scs=1.0):
        """pairs and crosses more than 5 sigma off the solution (sigma: what the residuals show), the worst first,
        at most the allowed share at a time"""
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
            sB = np.linalg.norm(P.B0, 2)
            sig = scs * np.array([np.hypot(sB * c.sigma, P.sigma_fab) for c in P.crosses])
            r = np.array([np.hypot(*c.resid) if c.resid is not None else 0 for c in P.crosses]) / sig / np.sqrt(2)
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
        q["pair_sigma_um"] = float(getattr(self, "sig_pair_um", np.nan))
        q["chi2_pairs"] = sol.chi2_pairs
        cr = P.crosses
        used = [c for c in cr if c.use and not c.hold and c.idx is not None]
        hold = [c for c in cr if c.hold and c.idx is not None]
        q["crosses_used"] = len(used); q["crosses_held"] = len(hold)
        q["nodes"] = len({c.idx for c in cr if c.idx is not None})
        q["cross_outliers"] = float(np.mean(["outlier" in c.flags for c in cr if c.idx is not None])) if used else 0
        q["cross_var_factor"] = float(getattr(self, "var_cross", 1.0))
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
        q["sample_rot_deg"] = float(np.degrees(np.arctan2(sol.B[1, 0], sol.B[0, 0]) - np.arctan2(self.B_cal[1, 0], self.B_cal[0, 0])))
        q["px_per_um_half"] = float(np.sqrt(abs(np.linalg.det(np.linalg.inv(sol.B)))))
        # verdict: the crosses kept out of the solve are the truth
        fails = []
        q["warnings"] = []
        if self.L:
            if not np.isfinite(q["holdout_rms_um"]):
                fails.append("no held-out crosses to validate (no crosses found on the lattice)")
            elif q["holdout_rms_um"] > p.target_um:
                fails.append(f"held-out crosses {q['holdout_rms_um']:.3f} um > target {p.target_um} um")
        else:
            q["warnings"].append("no lattice: nothing validates the map, the stage and the scale calibration hold it")
        if q["pair_outliers"] > p.max_pair_outliers:
            fails.append(f"pair outliers {100*q['pair_outliers']:.1f} % > {100*p.max_pair_outliers:.0f} %")
        if q["cross_outliers"] > p.max_cross_outliers:
            fails.append(f"cross outliers {100*q['cross_outliers']:.1f} % > {100*p.max_cross_outliers:.0f} %")
        if max(abs(s - 1) for s in sc) > p.max_stage_scale_dev:
            fails.append(f"stage scale {sc.round(4).tolist()} off by > {100*p.max_stage_scale_dev:.1f} %: the stage's "
                         "predictions miss -- recalibrate the orientation")
        elif max(abs(s - 1) for s in sc) > 0.005:
            q["warnings"].append(f"stage scale {sc.round(4).tolist()} vs the drawing (absorbed by the solve; the crosses hold the map)")
        bs = np.linalg.svd(sol.B, compute_uv=False) / np.linalg.svd(self.B_cal, compute_uv=False)
        if self.L and max(abs(bs - 1)) > p.max_A_change:
            fails.append(f"scale moved {100*max(abs(bs - 1)):.2f} % from its calibration: recalibrate the scale")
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

    def _run(self):
        W, H = self.cal.frame_size
        # one snake over the region; frames registered against their neighbours as they come
        plan, pitch = snake(self.region, self.cal.M, W, H, self.p.overlap, Variant((0, 0), 0, "pass 1"))
        ids = self.capture(plan, "scan")
        t = time.time()
        self.emit("info", "solve", f"final: stitching {len(ids)} frames (pairs, crosses, placement)")
        self._register_new(ids)
        P, sol = self.solve(ids, "final")
        q = self.quality(P, sol)
        bad = self.bad_frames(P, sol, ids)
        q["stitch_s"] = round(time.time() - t, 1)
        self._report("final", q, bad, ids)
        all_ids = ids
        on_disk = all_ids
        from .render import render_all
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
            register_pairs(prs, self.store.grey, self.p, self.R, refine="dft")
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

    def _report(self, label, q, bad, ids):
        lvl = "info" if q["ok"] else "warn"
        msg = (f"{label}: held-out crosses {q.get('holdout_rms_um', np.nan):.3f} um, pairs {q['pairs_ok']}/{q['pairs']} "
               f"(sigma {q['pair_sigma_um']:.4f} um), crosses {q['crosses_used']} (+{q['crosses_held']} held out), "
               f"stage scale {np.round(q['stage_scale'], 4).tolist()}, sample rotation {q['sample_rot_deg']:+.3f} deg")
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
