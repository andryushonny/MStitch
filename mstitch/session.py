"""Stitching session: frames from MControl in, report + canvas out."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import _core
from . import cuda as _cuda
from .canvas import Canvas
from .eta import Eta, Estimate, plan_features
from .profile import Profile

MODES = {"quick": 2, "quality": 1}   # working level per mode (2 = quarter, 1 = half resolution)


def _meta_args(meta: dict) -> dict:
    fmt = meta.get("fmt", "")
    if fmt == "jpeg":
        raise ValueError("a preview frame (fmt jpeg) cannot be stitched: use Microscope.snap() frames")
    xyz = meta.get("xyz_um") or (0.0, 0.0, 0.0)
    return dict(w=int(meta["w"]), h=int(meta["h"]), bits=int(meta.get("bits", 8)), fmt=fmt,
                codec=meta.get("codec", "raw"), sx=float(xyz[0]), sy=float(xyz[1]), moving=bool(meta.get("moving")))


@dataclass
class Report:
    """What solve() found. Positions are full-resolution pixels in the stage-aligned frame of the profile."""
    positions_px: np.ndarray      # Nx2: solved top-left of each frame (working level)
    predicted_px: np.ndarray      # Nx2: where the stage says it is (working level)
    edges: dict                   # i, j, pred, t, ncc, overlap, found, used, resid
    stats: dict
    poses: list                   # one dict per frame
    level: int

    def reshoot(self) -> list[dict]:
        """Frames to take again in the second pass: where to go (um) and why."""
        return [p["reshoot"] for p in self.poses if p["reshoot"]]

    def summary(self) -> str:
        n = len(self.poses)
        bad = sum(1 for p in self.poses if p["reshoot"])
        return (f"{n} frames, pairs used {self.stats['pairs_used']} (dropped {self.stats['pairs_dropped']}), "
                f"rms {self.stats['rms_px'] * 2 ** self.level:.2f} px full-res, to reshoot: {bad}, "
                f"registration on {self.stats.get('backend', '?')}")


class Session:
    """Collect frames, then solve() and render().

    >>> s = Session(Profile.load("profiles/10x.json"), mode="quick")
    >>> for x, y in plan: s.add(m.snap(x=x, y=y))
    >>> rep = s.solve(); cv = s.render(); cv.save("scans/chip7")
    """

    def __init__(self, profile: Profile, mode: str = "quick", level: int | None = None, threads: int = 0,
                 backend: str = "auto", eta: Eta | bool = True):
        """backend: 'auto' (GPU when there is one, else CPU), 'cuda' (GPU or an error), 'cpu'.
        eta: the timing model this session learns into and predicts from (True: the user's default file,
        False: none)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        if backend not in ("auto", "cuda", "cpu"):
            raise ValueError("backend must be auto, cuda or cpu")
        if backend != "cpu":
            _cuda.load()
            _core.cuda_device()      # start the GPU and compile the kernels now, not in the first solve()
        self.backend = backend
        self.profile = profile
        self.mode = mode
        self.level = MODES[mode] if level is None else level
        self.remove_pattern = True
        self._s = _core.Session(self.level, list(profile.m), threads)
        self.report: Report | None = None
        self.eta: Eta | None = Eta() if eta is True else (eta or None)
        self.timings: dict = {}           # seconds of the last solve() / render(), by phase
        self.render_times: dict = {}      # the last render(): flat-field estimate, map, the rest
        self.flat: np.ndarray | None = None   # flat-field estimated from this scan (when the profile has none)
        self.flat_level = self.level
        self.entities = None              # objects kept whole by the last render() (seams='objects')
        self._last_flat = None
        self._gained = False
        self.gains = None                 # per frame 9 numbers (a, b, c per colour), after render(gain=...)

    def __len__(self):
        return len(self._s)

    # --- frames in
    def add(self, frame=None, *, meta: dict | None = None, data: bytes | None = None, row: int = -1,
            col: int = -1) -> int:
        """An MControl Frame (from Microscope.snap / fetch), or its meta + data. Returns the frame index.
        Returns at once: unpacking and preparation run on all cores."""
        if frame is not None:
            meta, data = frame.meta, frame.data
        a = _meta_args(meta)
        return self._s.add_sensor(bytes(data), a["w"], a["h"], a["bits"], a["fmt"], a["codec"], a["sx"], a["sy"],
                                  a["moving"], row, col)

    def add_image(self, image: np.ndarray, x_um: float, y_um: float, moving: bool = False, row: int = -1,
                  col: int = -1) -> int:
        """A plain image (HxW or HxWx3, uint8/uint16, full resolution) taken with the stage at (x, y) um."""
        return self._s.add_image(np.ascontiguousarray(image), float(x_um), float(y_um), moving, row, col)

    # --- solve
    def solve(self, search_um: float | None = None, min_ncc: float = 0.3, min_overlap: float = 0.03,
              anchors_um=None, anchor_radius_um: float | None = None, anchor_weight: float = 0.25,
              reference=None, reference_weight: float = 0.25, drawing=None, drawing_prior=None) -> Report:
        """Register overlapping pairs, then place all frames. search_um: how far a frame may be from where the
        stage says (default 6 x repeatability).
        anchors_um: control points, Nx2 stage um: lithography crosses whose true places are known (from the
        drawing, through the lattice). Each is looked for in every frame that holds it (within anchor_radius_um,
        default 3 x repeatability) and pinned there, gently (anchor_weight against a perfect pair's 1): the frames
        keep to each other as their overlaps say (no seam torn to reach a cross, every distance kept); the pins
        steer what the overlaps leave free (drift along the map, frames with no good overlap). One found far off the others' consensus is dropped.
        reference: a map of the same place made with a weaker objective and already true to the lattice (every
        frame of it holds crosses): each frame is looked for in it, and where found, pinned there like a cross
        (reference_weight, times how sure the match is). Over bare substrate at high magnification a frame has
        nothing to match with its neighbours, but its objects and crosses are in the reference: so the distances
        between them are the reference's, not the stage's."""
        s = self._s
        t0 = time.perf_counter()
        s.wait()
        t1 = time.perf_counter()
        n = len(s)
        infos = [s.tile_info(k) for k in range(n)]
        scale = 2 ** self.level
        # what every frame has at the same pixel (dust on the optics, rings of the light) out of the images
        # the pairs are matched on: else it is in both frames of a pair and pulls their match to "no shift"
        fp = getattr(s, "remove_fixed_pattern", None)
        self.fixed_pattern = tuple(fp(64, 0.25)) if fp is not None and self.remove_pattern else (0.0, 0.0)
        if search_um is None:
            search_um = 6 * self.profile.repeatability_um
        search_px = max(4.0, search_um / self.profile.um_per_px / scale)
        s.register(search_px, True, 8, min_overlap, self.backend)
        pos, stats, edges = s.solve(1e-3, min_ncc, 1.5, 5)
        # The window narrowed to what the stage really does: the sure overlaps (sharp matches) show how far the
        # frames sit from where the stage put them; every pair is then looked for again only that far (5 sigma
        # round their common offset, 2 um at least). In a wide window a pair over bare substrate found its "match"
        # anywhere (dust on the optics, noise) and dragged frames tens of um off: the map showed the same strip
        # of the sample again and again.
        gate_um = None
        found = edges["found"].astype(bool) & (edges["ncc"] >= max(0.6, min_ncc))
        if found.sum() >= 6:
            dev = edges["t"][found] - edges["pred"][found]
            med = np.median(dev, axis=0)
            sig = 1.4826 * np.median(np.abs(dev - med), axis=0)
            px_per_um = 1.0 / (self.profile.um_per_px * scale)
            gate_px = float(np.abs(med).max() + max(5 * float(sig.max()), 2.0 * px_per_um))
            if gate_px < 0.8 * search_px:
                s.register(gate_px, True, 8, min_overlap, self.backend)
                pos, stats, edges = s.solve(1e-3, min_ncc, 1.5, 5)
                gate_um = gate_px / px_per_um
        t2 = time.perf_counter()
        stats_backend = {"backend": s.backend_used, "backend_note": s.backend_note}
        stats_backend["search_um"] = float(search_um)
        stats_backend["gate_um"] = gate_um
        stats_backend["fixed_pattern_frames"] = int(self.fixed_pattern[0])
        stats_backend["fixed_pattern_rel"] = float(self.fixed_pattern[1])
        targets = np.asarray(anchors_um, float).reshape(-1, 2) if anchors_um is not None else np.zeros((0, 2))
        if len(targets) or reference is not None:
            pos, stats, edges = self._anchored(pos, stats, edges, targets, infos, min_ncc, anchor_radius_um,
                                               anchor_weight, reference, reference_weight)
        self.bundle = None
        if drawing is not None:
            pos, stats = self._bundle(pos, stats, edges, infos, drawing, drawing_prior)
        t3 = time.perf_counter()
        self.timings = {"prepare_wait": t1 - t0, "register": t2 - t1, "solve": t3 - t2}
        stats.update(stats_backend)
        pred = s.predicted()
        self.report = Report(pos, pred, edges, stats, self._poses(infos, pos, pred, edges, min_ncc), self.level)
        return self.report

    def _anchored(self, pos, stats, edges, targets_um, infos, min_ncc, radius_um, weight, reference=None,
                  reference_weight=0.25):
        from .crosses import refine
        s = self._s
        scale = 2 ** self.level
        m = self.profile.matrix()
        tpx = (targets_um @ m.T) / scale              # where each cross must be (working level, absolute)
        r_um = radius_um if radius_um is not None else max(3.0 * self.profile.repeatability_um, 5.0)
        r_px = max(6, int(round(r_um / self.profile.um_per_px / scale)))
        greys = {}
        rows = []
        for t in tpx:
            for k, inf in enumerate(infos):
                if not inf["ready"]:
                    continue
                u, v = t - pos[k]                         # in the frame, as placed by the solve so far
                if u < r_px + 2 or v < r_px + 2 or u > inf["w"] - r_px - 3 or v > inf["h"] - r_px - 3:
                    continue
                if k not in greys:
                    greys[k] = s.tile_rgb(k).astype(np.float32).mean(axis=2)
                c = refine(greys[k], u, v, r_px)
                if c is not None:
                    rows.append([k, c[0], c[1], t[0], t[1], weight])
        n_cross = len(rows)
        ref_stats = {}
        refs = [] if reference is None else (list(reference) if isinstance(reference, (list, tuple)) else [reference])
        self.training_pairs = []
        for ref in refs:
            rr, st_ = self._reference_rows(pos, infos, ref, reference_weight)
            rows += rr
            ref_stats.update(st_)
        before = None
        if rows:
            a = np.array(rows)
            kind = np.r_[np.zeros(n_cross, bool), np.ones(len(rows) - n_cross, bool)]   # True: from the reference
            # how far the crosses sat from their places before pinning (the drift the pins take out)
            d0 = pos[a[:, 0].astype(int)] + a[:, 1:3] - a[:, 3:5]
            # the map as a whole stays where its frames put it (where the stage was is not the pins' business):
            # the pins are moved by their common offset and keep only the map's shape to the lattice
            a[:, 3:5] += np.median(d0, axis=0)
            d0 -= np.median(d0, axis=0)
            before = float(np.sqrt((d0 ** 2).sum(axis=1).mean())) * scale
            for _ in range(2):
                pos, stats, edges = s.solve(1e-3, min_ncc, 1.5, 5, np.ascontiguousarray(a))
                r = np.linalg.norm(pos[a[:, 0].astype(int)] + a[:, 1:3] - a[:, 3:5], axis=1)
                lim = max(1.0 / scale, 5 * 1.4826 * float(np.median(r)))
                keep = r <= lim
                if keep.all() or keep.sum() < 2:
                    break
                a, kind = a[keep], kind[keep]
            r = np.linalg.norm(pos[a[:, 0].astype(int)] + a[:, 1:3] - a[:, 3:5], axis=1) * scale
            # the camera's scale against the drawing: two crosses in one frame, their distance in the frame against
            # their distance by the drawing (what pins cannot fix: a frame is only moved, not stretched)
            ratios = []
            ac = a[~kind]
            for k in np.unique(ac[:, 0]):
                q = ac[ac[:, 0] == k]
                for i in range(len(q)):
                    for j in range(i + 1, len(q)):
                        dt = np.hypot(*(q[i, 3:5] - q[j, 3:5]))
                        if dt > 20:
                            ratios.append(np.hypot(*(q[i, 1:3] - q[j, 1:3])) / dt)
            if ratios:
                stats["frame_scale_ppm"] = float((np.median(ratios) - 1) * 1e6)
            stats.update(anchors_used=int((~kind).sum()), anchors_found=n_cross,
                         anchor_rms_px=float(np.sqrt((r[~kind] ** 2).mean())) if (~kind).any() else None,
                         anchor_drift_before_px=before)
            if refs:
                stats.update(reference_used=int(kind.sum()),
                             reference_rms_px=float(np.sqrt((r[kind] ** 2).mean())) if kind.any() else None)
        else:
            stats.update(anchors_used=0, anchors_found=0)
        stats["anchors_given"] = int(len(targets_um))
        stats.update(ref_stats)
        return pos, stats, edges

    def _bundle(self, pos, stats, edges, infos, dw, prior):
        """Crosses found in every frame by themselves, named by the drawing (through `prior`, stage um ->
        drawing um, 2x3: where the sample lies on the stage, known to a few um), then every frame placed at once
        in the drawing (bundle.solve). The map's pixels keep the camera's axes; the map -> drawing and map ->
        stage transforms come out of the solve."""
        from . import bundle
        from .drawing import find_crosses
        s = self._s
        scale = 2 ** self.level
        upp = self.profile.um_per_px * scale
        n = len(infos)
        ready = np.array([bool(i["ready"]) for i in infos])
        sizes = np.array([[i["w"], i["h"]] for i in infos], float)
        stage_c = np.array([[i["sx"], i["sy"]] for i in infos], float)
        minv = np.linalg.inv(self.profile.matrix()) * scale           # working px -> stage um
        out = dict(stats)
        # every frame looked over for crosses (numpy lets go of the GIL: a few at a time)
        import os
        from concurrent.futures import ThreadPoolExecutor

        def look(k):
            g = s.tile_rgb(k).astype(np.float32).mean(axis=2)
            return k, find_crosses(g, upp, dw.arm_um, dw.width_um)
        with ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2)))) as ex:
            found_in = list(ex.map(look, [k for k in range(n) if ready[k]]))
        numbering = "lattice"
        if prior is None:
            # where the sample lies is not known: the crosses' own directions turn the stage onto the drawing
            # (the sample lies flat: a turn, never a mirror; the quarter turn and which cross is which stay
            # unknown, so the numbers are provisional, the geometry is not)
            allc = [(k, c) for k, cs in found_in for c in cs]
            if len(allc) < 3:
                out["bundle"] = f"too few crosses found ({len(allc)})"
                return pos, out
            angs = []
            for k, c in allc:
                d = minv @ [np.cos(np.radians(c.angle)), np.sin(np.radians(c.angle))]
                angs.append(np.degrees(np.arctan2(d[1], d[0])))
            # arms every 90 deg: the median of the angles folded into (-45, 45]
            a4 = (np.array(angs) + 45.0) % 90.0 - 45.0
            phi = np.radians(float(np.median(a4)))
            R = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])     # turns phi back
            k0, c0 = max(allc, key=lambda kc: kc[1].z)
            st0 = stage_c[k0] + minv @ (np.array([c0.u, c0.v]) - (sizes[k0] - 1) / 2.0)
            mid = dw.node(max(1, dw.n[0] // 2), max(1, dw.n[1] // 2))
            prior = np.c_[R, mid - R @ st0]
            numbering = "provisional"
        P = np.asarray(prior, float).reshape(2, 3)
        sightings, nodes = [], []
        found = 0
        for k, cs in found_in:
            found += len(cs)
            best = {}
            for c in cs:
                st = stage_c[k] + minv @ (np.array([c.u, c.v]) - (sizes[k] - 1) / 2.0)
                X = P[:, :2] @ st + P[:, 2]
                ij, dist = dw.nearest(X)
                if dist[0] > min(15.0, 0.25 * float(dw.pitch.min())):
                    continue
                key = (int(ij[0, 0]), int(ij[0, 1]))
                # one sighting per cross per frame: the one nearest where it should be
                if key not in best or dist[0] < best[key][0]:
                    best[key] = (dist[0], c)
            for key, (_, c) in best.items():
                sightings.append([k, c.u, c.v])
                nodes.append(dw.node(*key))
        out["crosses_found"] = found
        L0 = P[:, :2] @ minv
        res = bundle.solve(n, sizes, stage_c, edges, sightings, nodes, ready, 0.5, upp,
                           self.profile.repeatability_um, L0)
        if res is None:
            out["bundle"] = f"too few crosses named ({len(set(map(tuple, np.round(nodes, 3))))}; 3 needed)"
            return pos, out
        self.bundle_sightings = np.asarray(sightings, float).reshape(-1, 3)[res.used]
        newpos = (np.linalg.inv(res.L) @ res.q.T).T
        newpos[~ready] = pos[~ready]
        self.bundle = res
        ij, _ = dw.nearest(res.loo_nodes)
        self.bundle_nodes = ij
        out.update({f"bundle_{k}": v for k, v in res.stats.items()})
        out["bundle"] = "ok"
        out["bundle_numbering"] = numbering
        return np.ascontiguousarray(newpos), out

    def _reference_rows(self, pos, infos, ref, weight):
        from .reference import frame_rows
        return frame_rows(self, pos, infos, ref, weight, self.training_pairs if ref.kind == "design" else None)

    def _poses(self, infos, pos, pred, edges, min_ncc):
        scale = 2 ** self.level
        minv = np.linalg.inv(self.profile.matrix())
        fov = np.array(self.profile.frame, float)
        poses = []
        for k, inf in enumerate(infos):
            mine = (edges["i"] == k) | (edges["j"] == k)
            used = mine & edges["used"].astype(bool)
            best = float(edges["ncc"][used].max()) if used.any() else 0.0
            d_px = (pos[k] - pred[k]) * scale
            d_um = minv @ d_px
            reason = None
            if not inf["ready"]:
                reason = "error: " + inf["error"]
            elif inf["moving"]:
                reason = "taken while the stage was moving"
            elif mine.any() and not used.any():
                reason = "no reliable overlap with any neighbour"
            elif mine.any() and best < max(min_ncc, 0.5):
                reason = f"weak overlap (best NCC {best:.2f})"
            reshoot = None
            if reason:
                # Step a quarter frame towards the neighbours that failed: the same place seen from another spot.
                bad = mine & ~edges["used"].astype(bool)
                off = np.zeros(2)
                if bad.any():
                    sign = np.where(edges["i"][bad] == k, 1.0, -1.0)[:, None]
                    v = (edges["pred"][bad] * sign).mean(axis=0)
                    if np.linalg.norm(v) > 0:
                        off = minv @ (v / np.linalg.norm(v) * 0.25 * fov.min())
                reshoot = {"index": k, "x_um": inf["sx"] + off[0], "y_um": inf["sy"] + off[1], "reason": reason}
            poses.append({"index": k, "row": inf["row"], "col": inf["col"], "x_um": inf["sx"], "y_um": inf["sy"],
                          "x_px": float(pos[k][0] * scale), "y_px": float(pos[k][1] * scale),
                          "dx_px": float(d_px[0]), "dy_px": float(d_px[1]),
                          "dx_um": float(d_um[0]), "dy_um": float(d_um[1]),
                          "pairs": int(used.sum()), "best_ncc": round(best, 4), "reshoot": reshoot})
        return poses

    # --- canvas out
    def render(self, flat: np.ndarray | None | str = "auto", seams: str = "objects", blend_px: float = 40.0,
               gain: str | None = "plane") -> Canvas:
        """The map at the working level, rendered on demand (see Canvas). flat: 'auto' = the profile's, else
        estimated from these frames (needs >= 8 frames); None = no correction; or an HxWx3 gain.
        seams: 'objects' = objects on the sample (crystals, crosses, flakes) are found and each is taken whole
        from the one frame that holds it, nearest its centre: seams run only through the quiet background and
        no object is cut or pieced together; 'voronoi' = each pixel from the frame whose centre is nearest.
        blend_px: near a seam, in the background, frames are blended over about this many pixels (working level),
        so a small brightness difference fades instead of stepping; objects are never blended. 0: hard seams.
        gain: frames evened out against each other before rendering (once per session): 'plane' = each frame's
        brightness times exp(a + b x + c y) per colour (also what is left of vignetting, tilted light), 'scalar'
        = times a constant per colour, None = as they are. Found from all overlaps at once, least squares."""
        if seams not in ("objects", "voronoi"):
            raise ValueError("seams must be objects or voronoi")
        if self.report is None:
            self.solve()
        t_render = time.perf_counter()
        s, rep = self._s, self.report
        n = len(s)
        idx = list(range(n))
        infos = [s.tile_info(k) for k in idx]
        ready = [k for k in idx if infos[k]["ready"]]
        t_flat = time.perf_counter()
        if isinstance(flat, str):
            shape = (infos[ready[0]]["h"], infos[ready[0]]["w"]) if ready else (0, 0)
            flat = self.profile.flat_at(self.level, shape)
            if flat is None:
                # estimated once per session from up to 24 frames spread over the scan (a pixel's median over
                # 24 frames ignores dust and crystals that cover it in fewer than half of them):
                # save it into the profile (`profile.flat = s.flat`) to skip this next time
                if self.flat is None and len(ready) >= 8:
                    pick = np.linspace(0, len(ready) - 1, min(24, len(ready))).round().astype(int)
                    self.flat = s.estimate_flat([ready[i] for i in sorted(set(pick))])
                    self.flat_level = self.level
                flat = self.flat
        t_box = time.perf_counter()
        pos = np.ascontiguousarray(rep.positions_px, dtype=np.float64)
        flat32 = None if flat is None else np.ascontiguousarray(flat, np.float32)
        self._last_flat = flat32
        if gain and not self._gained:
            self.gains = self._compensate(flat32, pos, gain)
            self._gained = True
        # the map's box: whole pixels around all frames (as core/render.cpp computes it)
        if ready:
            x0 = float(np.floor(min(pos[k][0] for k in ready)))
            y0 = float(np.floor(min(pos[k][1] for k in ready)))
            W = int(np.ceil(max(pos[k][0] + infos[k]["w"] for k in ready) - x0))
            H = int(np.ceil(max(pos[k][1] + infos[k]["h"] for k in ready) - y0))
        else:
            x0 = y0 = 0.0
            W = H = 0
        rects = [(pos[k][0] - x0, pos[k][1] - y0, infos[k]["w"], infos[k]["h"]) for k in ready]
        t_obj = time.perf_counter()
        self.entities = s.find_entities(idx, pos, flat32) if seams == "objects" and ready else None
        self.render_times_objects = time.perf_counter() - t_obj
        self.render_backend, self.render_note = None, ""

        def renderer(rx, ry, rw, rh):
            t = time.perf_counter()
            img, owner, _, _, used, note = s.render(idx, pos, flat32, float(rx), float(ry), int(rw), int(rh),
                                                    backend=self.backend, entities=self.entities,
                                                    blend_px=float(blend_px))
            self.render_backend, self.render_note = used, note
            self.render_times["map"] = self.render_times.get("map", 0.0) + time.perf_counter() - t
            return img, owner

        cv = Canvas(renderer, (x0, y0), (W, H), self.level, self._stage_from_px(ready, pos, x0, y0), rep.poses,
                    rects)
        b = getattr(self, "bundle", None)
        if b is not None:
            # canvas px -> drawing um, and how true the map is (for MControl and the export)
            cv.drawing_from_px = np.c_[b.L, b.L @ [x0, y0]]
            cv.quality = {k: v for k, v in rep.stats.items() if k.startswith("bundle")}
            cv.quality["loo"] = [[int(i), int(j), float(e)] for (i, j), e in zip(self.bundle_nodes, b.loo_um)
                                 if np.isfinite(e)]
        t_end = time.perf_counter()
        self.render_times = {"flat": t_box - t_flat, "objects": self.render_times_objects, "map": 0.0,
                             "other": (t_flat - t_render) + (t_end - t_box) - self.render_times_objects}
        self.timings["render"] = t_end - t_render       # until the map can be used; pixels come on demand
        self._learn(ready, (H, W))
        return cv

    # --- how well it went
    def metrics(self) -> dict:
        """Numbers to watch, scan after scan (MControl's Summary keeps their history and limits). After render().
        Pixels are full resolution.
          pair_rms_px / pair_p95_px / pair_max_px: how far each overlapping pair stays from its measured offset
            after the solve (the stitching's own consistency);
          ncc_median: how alike overlaps are (texture, focus);
          stage_dev_rms_um: how far frames landed from where the stage said, the common offset taken out
            (the stage's repeatability as seen);
          objects / objects_whole / objects_cut: objects kept whole from one frame;
          seam_step_pct: brightness difference of two frames over their overlap (flat field, exposure);
          background_sigma_pct: unevenness of each frame's background after the flat field (vignetting left)."""
        rep, s = self.report, self._s
        if rep is None:
            raise RuntimeError("solve() and render() first")
        scale = 2 ** self.level
        e = rep.edges
        used = e["used"].astype(bool)
        res = e["resid"][used] * scale
        m: dict = {"frames": len(rep.poses), "level": self.level, "pairs_used": int(used.sum()),
                   "pairs_dropped": int((~used & e["found"].astype(bool)).sum()),
                   "reshoot": sum(1 for p in rep.poses if p["reshoot"])}
        if res.size:
            m.update(pair_rms_px=float(np.sqrt((res ** 2).mean())), pair_p95_px=float(np.percentile(res, 95)),
                     pair_max_px=float(res.max()), ncc_median=float(np.median(e["ncc"][used])))
        for k in ("anchors_given", "anchors_found", "anchors_used", "anchor_rms_px", "anchor_drift_before_px",
                  "frame_scale_ppm"):
            if rep.stats.get(k) is not None:
                m[k] = rep.stats[k]
        d = np.array([[p["dx_um"], p["dy_um"]] for p in rep.poses])
        if len(d) >= 2:
            dev = d - np.median(d, axis=0)
            m["stage_dev_rms_um"] = float(np.sqrt((dev ** 2).sum(axis=1).mean()))
        if self.entities is not None:
            m.update(objects=len(self.entities), objects_whole=int(self.entities.whole),
                     objects_cut=int(self.entities.too_big))
        n = len(s)
        ready = [k for k in range(n) if s.tile_info(k)["ready"]]
        flat = self._last_flat
        # each frame's background: medians of 8 x 6 blocks (an object in a block does not move its median)
        sig = []
        views = {}
        for k in ready[:: max(1, len(ready) // 40)]:
            v = s.tile_rgb(k).astype(np.float32)
            if flat is not None and flat.shape == v.shape:
                v = v / np.maximum(flat, 0.05)
            g = v.mean(axis=2)
            views[k] = g
            h, w = g.shape
            bh, bw = h // 6, w // 8
            med = np.array([[np.median(g[j * bh:(j + 1) * bh, i * bw:(i + 1) * bw]) for i in range(8)] for j in range(6)])
            if med.mean() > 1:
                sig.append(med.std() / med.mean())
        if sig:
            m["background_sigma_pct"] = float(100 * np.median(sig))
        # brightness step over overlaps: medians of both frames over their common area
        pos = rep.positions_px
        steps = []
        idx = np.flatnonzero(used)
        for q in idx[:: max(1, len(idx) // 60)]:
            i, j = int(e["i"][q]), int(e["j"][q])
            gi = views.get(i)
            gj = views.get(j)
            if gi is None:
                gi = views[i] = self._grey(i, flat)
            if gj is None:
                gj = views[j] = self._grey(j, flat)
            dx, dy = (np.round(pos[j] - pos[i])).astype(int)
            h, w = gi.shape
            x0, x1, y0, y1 = max(0, dx), min(w, w + dx), max(0, dy), min(h, h + dy)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            a = np.median(gi[y0:y1, x0:x1])
            b = np.median(gj[y0 - dy:y1 - dy, x0 - dx:x1 - dx])
            if a + b > 2:
                steps.append(abs(a - b) / ((a + b) / 2))
        if steps:
            m["seam_step_pct"] = float(100 * np.median(steps))
        if self.gains is not None and len(self.gains):
            a = self.gains[:, [0, 3, 6]]
            m["gain_max_pct"] = float(100 * (np.exp(np.abs(a).max()) - 1))
        m["timings_s"] = {k: round(float(v), 3) for k, v in {**self.timings, **self.render_times}.items()}
        return m

    def _compensate(self, flat, pos, mode):
        """Each frame's gain from all overlaps at once: in log, g_i(p) - g_j(p) = log I_j(p) - log I_i(p) at
        points of every overlap (medians of small blocks: objects do not count), g = a + b x + c y per colour
        (x, y from -1 to 1 across the frame; 'scalar': b = c = 0), a weak pull of every gain to 1. Applied to
        the frames themselves."""
        s, rep = self._s, self.report
        e = rep.edges
        n = len(s)
        infos = [s.tile_info(k) for k in range(n)]
        # a few frames in memory at a time (all of them as float32 RGB took 15 MB a frame: out of memory on big
        # scans); overlaps are taken in the order of their later frame, so the frames needed stay close
        from collections import OrderedDict
        cache = OrderedDict()
        frame_mb = max(1.0, max((f["w"] * f["h"] * 12 / 2 ** 20 for f in infos), default=1.0))
        keep = int(max(8, min(256, 768 / frame_mb)))

        def img(k):
            if k in cache:
                cache.move_to_end(k)
                return cache[k]
            v = s.tile_rgb(k).astype(np.float32)
            if flat is not None and flat.shape == v.shape:
                v /= np.maximum(flat, 0.05)
            cache[k] = v
            while len(cache) > keep:
                cache.popitem(last=False)
            return v

        rows = []  # i, j, xi, yi, xj, yj, dlog (3)
        used = np.flatnonzero(e["used"].astype(bool))
        used = used[np.lexsort((np.minimum(e["i"][used], e["j"][used]), np.maximum(e["i"][used], e["j"][used])))]
        for q in used:
            i, j = int(e["i"][q]), int(e["j"][q])
            wi, hi, wj, hj = infos[i]["w"], infos[i]["h"], infos[j]["w"], infos[j]["h"]
            dx, dy = (np.round(pos[j] - pos[i])).astype(int)
            x0, x1, y0, y1 = max(0, dx), min(wi, dx + wj), max(0, dy), min(hi, dy + hj)
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            a, b = img(i), img(j)
            nx, ny = (6, 6)
            for gy in range(ny):
                for gx in range(nx):
                    bx0 = x0 + (x1 - x0) * gx // nx
                    bx1 = x0 + (x1 - x0) * (gx + 1) // nx
                    by0 = y0 + (y1 - y0) * gy // ny
                    by1 = y0 + (y1 - y0) * (gy + 1) // ny
                    if bx1 - bx0 < 3 or by1 - by0 < 3:
                        continue
                    mi = np.median(a[by0:by1, bx0:bx1].reshape(-1, 3), axis=0)
                    mj = np.median(b[by0 - dy:by1 - dy, bx0 - dx:bx1 - dx].reshape(-1, 3), axis=0)
                    if (mi < 8).any() or (mj < 8).any() or (mi > 250).any() or (mj > 250).any():
                        continue
                    dl = np.log(mj) - np.log(mi)
                    if (np.abs(dl) > 0.4).any():
                        continue
                    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                    hxi, hyi, hxj, hyj = (wi - 1) / 2, (hi - 1) / 2, (wj - 1) / 2, (hj - 1) / 2
                    rows.append([i, j, (cx - hxi) / hxi, (cy - hyi) / hyi, (cx - dx - hxj) / hxj, (cy - dy - hyj) / hyj,
                                 *dl])
        g = np.zeros((n, 9))
        if not rows:
            return g
        r = np.array(rows)
        ii, jj = r[:, 0].astype(int), r[:, 1].astype(int)
        ti = np.stack([np.ones(len(r)), r[:, 2], r[:, 3]], axis=1)
        tj = np.stack([np.ones(len(r)), r[:, 4], r[:, 5]], axis=1)
        if mode == "scalar":
            ti[:, 1:] = 0
            tj[:, 1:] = 0
        # the pull to 1: weak for a (a frame alone keeps its brightness), stronger for the slope
        per = max(1.0, len(r) / max(1, n))
        lam = np.tile([1e-3, 0.05, 0.05], n) * per

        def mat(x):
            th = x.reshape(n, 3)
            return (th[ii] * ti).sum(1) - (th[jj] * tj).sum(1)

        def mat_t(y):
            out = np.zeros((n, 3))
            np.add.at(out, ii, ti * y[:, None])
            np.add.at(out, jj, -tj * y[:, None])
            return out.ravel()

        for c in range(3):
            rhs = mat_t(r[:, 6 + c])
            x = np.zeros(3 * n)
            res = rhs - (mat_t(mat(x)) + lam * x)
            d = res.copy()
            rr = res @ res
            for _ in range(400):
                if rr < 1e-18:
                    break
                q = mat_t(mat(d)) + lam * d
                alpha = rr / (d @ q)
                x += alpha * d
                res -= alpha * q
                rr2 = res @ res
                d = res + (rr2 / rr) * d
                rr = rr2
            th = x.reshape(n, 3)
            th[:, 0] = np.clip(th[:, 0] - np.median(th[:, 0]), -0.3, 0.3)
            th[:, 1:] = np.clip(th[:, 1:], -0.2, 0.2)
            g[:, 3 * c:3 * c + 3] = th
        for k in range(n):
            if infos[k]["ready"] and np.abs(g[k]).max() > 1e-4:
                s.gain_tile(k, g[k].tolist())
        return g

    def _grey(self, k, flat):
        v = self._s.tile_rgb(k).astype(np.float32)
        if flat is not None and flat.shape == v.shape:
            v = v / np.maximum(flat, 0.05)
        return v.mean(axis=2)

    # --- how long it takes (eta.py)
    def _key(self, backend: str) -> str:
        inf = self._s.tile_info(0) if len(self._s) else {"full_w": self.profile.frame[0],
                                                          "full_h": self.profile.frame[1]}
        return Eta.setup_key(self.mode, backend, (inf["full_w"], inf["full_h"]), Eta.device_name(backend))

    def _learn(self, ready, shape) -> None:
        if self.eta is None or not {"register", "solve", "render"} <= self.timings.keys():
            return
        preps = [self._s.tile_info(k)["prep_ms"] for k in ready]
        prep = float(np.median(preps)) / 1e3 / max(1, self._s.threads) if preps else None
        feats = {"frames": len(ready), "pairs": int(len(self.report.edges["i"])),
                 "map_mpx": shape[0] * shape[1] / 1e6}
        self.eta.record(self._key(self.report.stats["backend"]), feats, self.timings, prep)

    def eta_remaining(self) -> Estimate | None:
        """Seconds still needed if the frames added so far were the whole scan: frames still being prepared +
        registration + solve + render. None until this setup has been timed min_runs times."""
        if self.eta is None or not len(self._s):
            return None
        backend = self.backend
        if backend == "auto":
            backend = "cuda" if _cuda.info()["ok"] else "cpu"
        xy = [(i["sx"], i["sy"]) for i in (self._s.tile_info(k) for k in range(len(self._s)))]
        f = plan_features(self.profile, xy, self.mode, self.level)
        return self.eta.predict_features(self._key(backend), f, pending_frames=self._s.pending())

    def _stage_from_px(self, ready, pos, ox, oy):
        """Affine canvas pixel -> stage um, fitted on frame centres (falls back to the profile matrix); after a
        bundle solve: canvas px -> map px -> drawing (L) -> stage (S undone)."""
        b = getattr(self, "bundle", None)
        if b is not None:
            Si = np.linalg.inv(b.S[:, :2])
            A = Si @ b.L
            return np.c_[A, A @ [ox, oy] - Si @ b.S[:, 2]]
        infos = [self._s.tile_info(k) for k in ready]
        uv = np.array([[pos[k][0] - ox + 0.5 * (i["w"] - 1), pos[k][1] - oy + 0.5 * (i["h"] - 1)]
                       for k, i in zip(ready, infos)])
        xy = np.array([[i["sx"], i["sy"]] for i in infos])
        if len(ready) >= 3:
            sv = np.linalg.svd(uv - uv.mean(axis=0), compute_uv=False)
            if sv[1] > 0.05 * sv[0] and sv[1] > 10:      # frames spread in 2-D: fit, else the profile decides
                sol, *_ = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], xy, rcond=None)
                return sol.T
        minv = np.linalg.inv(self.profile.matrix()) * 2 ** self.level
        b = xy.mean(axis=0) - minv @ uv.mean(axis=0) if len(ready) else np.zeros(2)
        return np.c_[minv, b]
