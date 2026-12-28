r"""A scan, from the gate to the confirmed map.

    sc = Scanner(m, objective="10x", region=(x0, y0, x1, y1), lattice="el56", out="scans/chip7")
    result = sc.run()            # events go to sc.on_event (JSON lines on the command line)

1  gate: every calibration of the objective present and fresh (calib.Calibration.check), the lattice chosen, the
   free disk space for the frames -- otherwise refused before the stage moves.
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
7  map + crosses + summary; the frames stay in out/session (stitch again: mstitch stitch).  If the limits are not met the scan is reported
   as FAILED and no map is offered as the result.
"""
from __future__ import annotations

import json
import queue
import shutil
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


# ----------------------------------------------------------------------------- the frames, on disk, kept
def _atomic_npz(path: Path, **arrays) -> str:
    """write an .npz so that a crash, a pulled cable or a full disk never leaves a half file under its name:
    a temporary name, flushed to the disk, then renamed.  Returns the file's sha256."""
    import hashlib
    import io
    import os
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    data = buf.getvalue()
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj):
    """a JSON file replaced whole or not at all"""
    import os
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1, default=_js))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class FrameStore:
    """Prepared frames of one session, kept on disk (out/session/frames) -- the scan's raw material: they are
    not deleted, so the stitch can be run again later, elsewhere (mstitch stitch --out DIR).
    grey:   uint16 = round(64 * grey), zlib -- steps of 1/64 count, 50x finer than the sensor's own 1 count, so
            the stitch loses nothing (the grey frame is what is registered); about half the size of float16
    colour: 'full' -- half-size RGB per frame (scans up to big_scan frames);
            'thumb' -- RGB shrunk by `k` (block mean), so the whole colour map fits map_budget_mb;
            None -- no colour.
    raw:    optional, the camera's own frame (uint16): the frames can be prepared again with other calibrations.
    Every file is written whole or not at all (temporary name, fsync, rename); then one line is appended to
    frames.jsonl (fsync): the frame's id, its place in the plan, the stage reading, the files' sha256.  What the
    journal lists is on the disk, checked by verify()."""

    SCALE = 64.0

    def __init__(self, root: Path, colour: str | None = "full", k: int = 1, raw: bool = False):
        self.dir = Path(root) / "frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.journal = Path(root) / "frames.jsonl"
        self.colour, self.k, self.raw = colour, max(int(k), 1), raw
        self.meta = []                     # per frame: dict(id, n, stage, cmd, row, col, tag, sharp, sha)
        self._cache: dict = {}
        self._lock = threading.Lock()
        if self.journal.exists():
            for line in self.journal.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                except ValueError:          # a line cut by a crash: the frame after it was never confirmed
                    continue
                if "repair" in e and e.get("id", -1) < len(self.meta):
                    self.meta[e["id"]]["sha"].update(e["repair"])      # a file made again from the raw frame
                elif e.get("id") == len(self.meta):
                    self.meta.append(e)

    @property
    def bytes(self) -> int:
        return sum(f.stat().st_size for f in self.dir.glob("*.npz"))

    def add(self, g, rgb, meta, raw=None) -> int:
        import os
        k = len(self.meta)
        sha = {}
        g16 = np.clip(np.round(asnp(g) * self.SCALE), 0, 65535).astype(np.uint16)
        sha["g"] = _atomic_npz(self.dir / f"g{k:05d}.npz", g=g16)
        if rgb is not None and self.colour:
            r8 = asnp(rgb)
            if self.colour == "thumb" and self.k > 1:
                h, w = r8.shape[0] // self.k * self.k, r8.shape[1] // self.k * self.k
                r8 = r8[:h, :w].reshape(h // self.k, self.k, w // self.k, self.k, 3).mean((1, 3)).astype(np.uint8)
            sha["c"] = _atomic_npz(self.dir / f"c{k:05d}.npz", c=r8)
        if raw is not None and self.raw:
            sha["r"] = _atomic_npz(self.dir / f"r{k:05d}.npz", r=np.asarray(raw).astype(np.uint16))
        e = dict(meta, id=k, sha=sha)
        with open(self.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps(e, default=_js) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.meta.append(e)
        return k

    def verify(self) -> dict:
        """frame id -> {kind ('g' grey, 'c' colour, 'r' raw): 'missing' | 'damaged'}; empty: every frame intact"""
        bad = {}
        for e in self.meta:
            k = e["id"]
            for kind, h in e.get("sha", {}).items():
                f = self.dir / f"{kind}{k:05d}.npz"
                if not f.exists():
                    bad.setdefault(k, {})[kind] = "missing"
                elif _sha(f) != h:
                    bad.setdefault(k, {})[kind] = "damaged"
        return bad

    def repair(self, k, prep) -> bool:
        """grey (and colour) of frame k made again from its raw frame, if that is intact"""
        import os
        e = self.meta[k]
        f = self.dir / f"r{k:05d}.npz"
        if "r" not in e.get("sha", {}) or not f.exists() or _sha(f) != e["sha"]["r"]:
            return False
        raw = np.load(f)["r"]
        g = prep(raw)
        g16 = np.clip(np.round(asnp(g) * self.SCALE), 0, 65535).astype(np.uint16)
        rep = {"g": _atomic_npz(self.dir / f"g{k:05d}.npz", g=g16)}
        if self.colour and "c" in e["sha"]:
            r8 = asnp(prep.rgb(raw))
            if self.colour == "thumb" and self.k > 1:
                h, w = r8.shape[0] // self.k * self.k, r8.shape[1] // self.k * self.k
                r8 = r8[:h, :w].reshape(h // self.k, self.k, w // self.k, self.k, 3).mean((1, 3)).astype(np.uint8)
            rep["c"] = _atomic_npz(self.dir / f"c{k:05d}.npz", c=r8)
        with open(self.journal, "a", encoding="utf-8") as fj:
            fj.write(json.dumps(dict(id=k, repair=rep)) + "\n")
            fj.flush()
            os.fsync(fj.fileno())
        e["sha"].update(rep)
        self._cache.pop(k, None)
        return True

    def grey(self, k):
        with self._lock:
            if k not in self._cache:
                if len(self._cache) > 96:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[k] = np.load(self.dir / f"g{k:05d}.npz")["g"].astype(np.float32) / self.SCALE
            return self._cache[k]

    def rgb(self, k):
        """None when there is none or it is damaged (the map then shows that frame in grey)"""
        if k in getattr(self, "no_colour", ()):
            return None
        f = self.dir / f"c{k:05d}.npz"
        try:
            return np.load(f)["c"] if f.exists() else None
        except Exception:                                   # noqa: BLE001
            return None

    def cleanup(self):
        """the frames stay (they are the session); only the memory goes"""
        self._cache.clear()


# ----------------------------------------------------------------------------- the scan
class Scanner:
    def __init__(self, m, objective, region, lattice: str, out, params: Params | None = None, on_event=None,
                 interactive: bool = True, cal: Calibration | None = None, colour: bool = True, ambient: str | None = None,
                 focus_points=None, autofocus: bool = True, capture_only: bool = False, resume: bool = False,
                 keep_raw: bool = False):
        self.m = m
        self.capture_only, self.resume, self.keep_raw = capture_only, resume, keep_raw
        self.sess = Path(out) / "session"            # the frames, the plan, the calibrations: kept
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
        self.layout(len(plan0))
        self.emit("info", "plan", f"{len(plan0)} frames, one pass; kept in {self.sess}", frames=len(plan0),
                  backend=backend.info())

    def layout(self, n):
        """how the frames are kept: grey for the stitch; big scans a colour map shrunk to map_budget_mb; the disk
        space checked"""
        W, H = self.cal.frame_size
        self.n_frames = n
        px = (W // 2) * (H // 2)
        self.big = n > self.p.big_scan
        if self.big:
            area = n * px * (1 - self.p.overlap) ** 2                      # map pixels at full resolution
            self.k = max(1, int(np.ceil(np.sqrt(area * 3 * 1.1 / (self.p.map_budget_mb * 2**20)))))
            self.colour_mode = "thumb" if self.colour else None
        else:
            self.k, self.colour_mode = 1, ("full" if self.colour else None)
        grey = 1.25 * px                                                    # bytes per frame, compressed (measured)
        col = 0 if not self.colour_mode else (3 * px * 0.6 if self.k == 1 else 3 * px / self.k ** 2)
        raw = 4 * px * 1.5 if self.keep_raw else 0
        need = n * (grey + col + raw) * 1.1
        self.sess.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.sess).free
        if need > free:
            raise ScanFailed(f"{n} frames need {need/2**30:.1f} GB on the disk of {self.sess}, {free/2**30:.1f} GB "
                             "free: free some, or scan a smaller region")
        if self.big:
            self.emit("info", "plan", f"{n} frames: stitched in grey, the colour map shrunk {self.k}x to <= "
                      f"{self.p.map_budget_mb:.0f} MB")
        self.emit("info", "plan", f"the frames need about {need/2**30:.1f} GB ({free/2**30:.0f} GB free)", need_gb=need / 2**30)

    # ---- 2 acquisition (prep + registration in a worker, on the GPU, while the stage moves)
    def _retry(self, what, fn):
        """the microscope's link can drop for a moment (network, mc-server restarting): try again, waiting longer
        each time, before giving up -- the frames taken so far are safe on the disk either way"""
        waits = [2, 5, 10, 20, 30, 60]
        for i in range(len(waits) + 1):
            try:
                return fn()
            except (ScanFailed, KeyboardInterrupt):
                raise
            except Exception as e:                          # noqa: BLE001
                if i == len(waits):
                    raise ScanFailed(f"{what}: {e} -- the microscope did not answer for {sum(waits)} s. The frames "
                                     f"taken are kept: go on with  mstitch scan --resume --out {self.out}")
                self.emit("warn", "retry", f"{what}: {e}; again in {waits[i]} s ({i + 1}/{len(waits)})")
                time.sleep(waits[i])

    def capture(self, plan, tag: str, early_check=True):
        """the plan's frames not on the disk yet (a resumed session: the rest), each kept as soon as it is ready"""
        done = {e.get("n") for e in self.store.meta}
        todo = [(n, it) for n, it in enumerate(plan) if n not in done]
        if done:
            self.emit("info", "resume", f"{len(done)} of {len(plan)} frames already on the disk: taking the other {len(todo)}")
        q: queue.Queue = queue.Queue(maxsize=8)
        new_ids = []
        sent = [0]
        err = []

        def worker():
            while True:
                item = q.get()
                if item is None:
                    return
                if err:
                    continue
                try:
                    raw, meta = item
                    g = self.prep(raw)
                    meta["sharp"] = sharpness(g)
                    rgb = self.prep.rgb(raw) if self.store.colour else None
                    k = self.store.add(g, rgb, meta, raw=raw if self.keep_raw else None)
                    new_ids.append(k)
                except Exception as e:                          # noqa: BLE001  (a full disk, ...)
                    err.append(e)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        rows_done = set()
        b = self.p.back_um
        try:
            for c_, (n, (j, i, x, y)) in enumerate(todo):
                if err:
                    break
                z = self.cal.plane_z(x, y)
                self._retry("move", lambda: self.m.goto(x=x - b, y=y - b, z=z))
                f = self._retry("frame", lambda: self.m.snap(x=x, y=y, z=z, settle_ms=self.p.settle_ms))
                raw = f.raw()
                if self.p.average > 1:
                    acc = raw.astype(np.float32)
                    for _ in range(self.p.average - 1):
                        acc += self._retry("frame", lambda: self.m.snap()).raw()
                    raw = acc / self.p.average
                if c_ == 0:
                    s_ = saturation(raw)
                    if not s_["ok"]:
                        raise ScanFailed(f"saturated at the first frame (p99.9 = {100*s_['p999_frac']:.0f} % of full scale): "
                                         "recalibrate the exposure")
                q.put((raw, dict(n=n, cmd=[x, y, z], stage=list(f.xyz_um[:2]), row=j, col=i, tag=tag, t=time.time())))
                sent[0] += 1
                self.emit("info", "frame", f"{tag}: {n + 1}/{len(plan)}", done=len(done) + c_ + 1, total=len(plan))
                if early_check and not done and j not in rows_done:
                    rows_done.add(j)
                    if len(rows_done) == self.p.early_check_rows + 1:
                        t_w = time.time()
                        while len(new_ids) + len(err) < sent[0] and time.time() - t_w < 60:
                            time.sleep(0.02)
                        self._early_check(list(new_ids))
        finally:
            q.put(None)
            th.join()                       # every frame handed over is on the disk before anything else
        if err:
            raise ScanFailed(f"frame preparation / saving failed: {err[0]}. The frames saved are kept: go on with  "
                             f"mstitch scan --resume --out {self.out}")
        return [e["id"] for e in self.store.meta]

    def _early_check(self, ids):
        ids = [k for k in ids if k < len(self.store.meta)]
        if len(ids) < 3:
            return
        prs = self._pairs_among(ids)
        register_pairs(prs, self.store.grey, self.p, self.R, refine="dft")
        if not prs:
            return
        sh = np.array([self.store.meta[k]["sharp"] for k in ids])
        ref = self.cal.items.get("focus", {}).get("sharpness")
        # frames over empty ground (off the chip, bare substrate) have nothing to correlate: their pairs fail by
        # nature, not because the scan is wrong -- they are left out of the verdict (placed by the stage)
        shk = {k: self.store.meta[k]["sharp"] for k in ids}
        lvl = 0.3 * (ref if ref else float(np.percentile(sh, 75)))
        blank = [pr for pr in prs if not pr.ok and min(shk[pr.a], shk[pr.b]) < lvl]
        prs = [pr for pr in prs if pr not in blank]
        if not prs:
            self.emit("warn", "early", f"first rows: all {len(blank)} pairs over empty ground: nothing to check yet")
            return
        bad = np.mean([not pr.ok for pr in prs])
        msg = f"first rows: {100*(1-bad):.0f} % of {len(prs)} pairs good" + (f" ({len(blank)} over empty ground left out)" if blank else "")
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

    # ---- the session: what a stitch needs, kept with the frames
    def _snapshot(self):
        """the calibrations as they are now, copied into the session: the frames were prepared with them and the
        stitch (also later, on another PC) uses them"""
        dst = self.sess / "calib"
        dst.mkdir(parents=True, exist_ok=True)
        for f in self.cal.dir.iterdir():
            if f.is_file() and not f.name.endswith(".part"):
                shutil.copy2(f, dst / f.name)
        self.cal = Calibration(self.obj, self.cal.ambient, root=dst)

    def _session_js(self, status, **extra):
        js = dict(version=__import__("mstitch").__version__, status=status, objective=self.obj,
                  ambient=self.cal.ambient, lattice=self.lattice, region=list(self.region), plan=self.plan,
                  params=asdict(self.p), colour=self.colour, colour_mode=self.colour_mode, k=self.k, big=self.big,
                  keep_raw=self.keep_raw, created=getattr(self, "created", time.strftime("%Y-%m-%d %H:%M:%S")),
                  updated=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
        self.created = js["created"]
        write_json(self.sess / "session.json", js)

    def _load_session(self):
        f = self.sess / "session.json"
        if not f.exists():
            raise ScanFailed(f"no scan session in {self.out} (no session/session.json)")
        js = json.loads(f.read_text(encoding="utf-8"))
        self.obj, self.lattice, self.region = js["objective"], js["lattice"], tuple(js["region"])
        self.L = LATTICES.get(self.lattice) if self.lattice else None
        from . import config
        self.p = Params().updated(js["params"])
        if config.RUN_OVERRIDES:
            self.p = self.p.updated(config.RUN_OVERRIDES)
        self.cal = Calibration(self.obj, js["ambient"], root=self.sess / "calib")
        self.plan = [tuple(v) for v in js["plan"]]
        self.colour, self.colour_mode, self.k, self.big = js["colour"], js["colour_mode"], js["k"], js["big"]
        self.keep_raw = js.get("keep_raw", False)
        self.n_frames = len(self.plan)
        self.created = js.get("created")
        return js

    @classmethod
    def from_session(cls, out, on_event=None, interactive=True):
        """a session taken earlier (maybe on another PC): stitched without the microscope"""
        f = Path(out) / "session" / "session.json"
        if not f.exists():
            raise ScanFailed(f"no scan session in {out} (no session/session.json)")
        js = json.loads(f.read_text(encoding="utf-8"))
        cal = Calibration(js["objective"], js["ambient"], root=Path(out) / "session" / "calib")
        sc = cls(None, js["objective"], js["region"], js["lattice"], out, params=Params(), on_event=on_event,
                 interactive=interactive, cal=cal)
        sc._load_session()
        return sc

    def run(self):
        """take the frames (or the rest of them, --resume) into the session, then stitch (unless capture_only)"""
        if self.resume:
            js = self._load_session()
            self.emit("info", "resume", f"session of {js['created']}: {self.obj}, {self.lattice}, "
                      f"{len(self.plan)} frames planned")
            exp = float(self.m.camera.exposure_ms)
            it = self.cal.item("exposure") or {}
            if it.get("exposure_ms") and abs(exp - it["exposure_ms"]) > 0.02 * it["exposure_ms"]:
                raise ScanFailed(f"the camera is at {exp:.2f} ms, the session was taken at {it['exposure_ms']:.2f} ms: "
                                 "set it back (the frames must match)")
        else:
            if (self.sess / "session.json").exists():
                raise ScanFailed(f"{self.out} already holds a scan session: --resume to go on with it, or another --out")
            self.gate()
            try:
                self.focus_first()
            except ScanFailed as e:
                self.emit("error", "failed", str(e))
                return dict(ok=False, error=str(e), log=self.log)
            W, H = self.cal.frame_size
            plan, _ = snake(self.region, self.cal.M, W, H, self.p.overlap, Variant((0, 0), 0, "pass 1"))
            self.plan = [(int(j), int(i), float(x), float(y)) for (j, i, x, y) in plan]
            self._snapshot()
            self._session_js("capturing")
        self.prep = Prep(self.cal)
        self.B_cal = np.linalg.inv(self.cal.A_half)
        self.store = FrameStore(self.sess, colour=self.colour_mode, k=self.k, raw=self.keep_raw)
        try:
            try:
                ids = self.capture(self.plan, "scan")
            except BaseException:
                self._session_js("interrupted", frames=len(self.store.meta))
                raise
            self._session_js("captured", frames=len(ids))
            self.emit("info", "captured", f"all {len(ids)} frames on the disk ({self.sess}); "
                      + ("stitch them with  mstitch stitch --out " + str(self.out) if self.capture_only else "stitching"),
                      frames=len(ids), out=str(self.out))
            if self.capture_only:
                return dict(ok=True, captured=True, frames=len(ids), out=str(self.out), log=self.log)
            return self._stitch()
        except (ScanFailed, NotReady) as e:
            self.emit("error", "failed", str(e))
            return dict(ok=False, error=str(e), log=self.log)
        finally:
            self.store.cleanup()

    def stitch(self):
        """the frames of the session, checked, stitched (no microscope)"""
        self.B_cal = np.linalg.inv(self.cal.A_half)
        self.store = FrameStore(self.sess, colour=self.colour_mode, k=self.k, raw=self.keep_raw)
        try:
            return self._stitch()
        except (ScanFailed, NotReady) as e:
            self.emit("error", "failed", str(e))
            return dict(ok=False, error=str(e), log=self.log)
        finally:
            self.store.cleanup()

    def _stitch(self):
        ids = [e["id"] for e in self.store.meta]
        if not ids:
            raise ScanFailed("no frames in the session")
        t = time.time()
        bad = self.store.verify()
        if not bad:
            self.emit("info", "integrity", f"all {len(ids)} frames intact (sha256)")
        out_, grey_only, fixed = [], [], []
        prep = None
        for k, kinds in bad.items():
            if "g" in kinds:
                if prep is None:
                    prep = Prep(self.cal)
                if self.store.repair(k, prep):
                    fixed.append(k)
                else:
                    out_.append(k)
            elif "c" in kinds:
                grey_only.append(k)
        self.store.no_colour = set(grey_only)
        if fixed:
            self.emit("warn", "integrity", f"{len(fixed)} frame(s) damaged, made again from their raw frames: {fixed[:20]}")
        if grey_only:
            self.emit("warn", "integrity", f"{len(grey_only)} frame(s) with a damaged colour file: stitched, drawn in grey: {grey_only[:20]}")
        if out_:
            self.emit("warn", "integrity", f"{len(out_)} frame(s) damaged or missing (no raw frame to remake them), "
                      f"left out of the stitch: " + "; ".join(f"{k}: {bad[k]}" for k in out_[:10]))
            ids = [k for k in ids if k not in set(out_)]
        self._integrity = ([f"{len(out_)} damaged frame(s) left out: the map has holes there"] if out_ else []) + \
            ([f"{len(grey_only)} frame(s) drawn in grey (colour file damaged)"] if grey_only else [])
        if len(self.store.meta) < len(self.plan):
            self.emit("warn", "integrity", f"{len(self.plan) - len(self.store.meta)} planned frames were never taken: "
                      "the map has holes (mstitch scan --resume --out ... takes them)")
        self.emit("info", "solve", f"final: stitching {len(ids)} frames (pairs, crosses, placement)")
        self._register_new(ids)
        P, sol = self.solve(ids, "final")
        q = self.quality(P, sol)
        q["warnings"] += getattr(self, "_integrity", [])
        if len(self.store.meta) < len(self.plan):
            q["warnings"].append(f"{len(self.plan) - len(self.store.meta)} planned frames never taken: holes in the map")
        bad_f = self.bad_frames(P, sol, ids)
        q["stitch_s"] = round(time.time() - t, 1)
        self._report("final", q, bad_f, ids)
        self._session_js("stitched", frames=len(self.store.meta), quality_ok=bool(q["ok"]))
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
