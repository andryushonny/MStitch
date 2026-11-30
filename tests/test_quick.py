import numpy as np
import pytest

import mstitch as ms
from synth import Frame, bayer_rg, pack_lossless, scan


def errors(rep, sc, level):
    got = rep.positions_px * 2 ** level
    d = got - sc.truth
    d -= d.mean(axis=0)                     # the map may sit anywhere: compare shapes
    return np.linalg.norm(d, axis=1)


@pytest.mark.parametrize("bits", [8, 12])
def test_lossless_unpack_matches_superpixel(bits):
    rng = np.random.default_rng(3)
    rgb = rng.uniform(0, 1, (64, 96, 3)).astype(np.float32)
    px = bayer_rg(rgb, bits)
    meta = {"w": 96, "h": 64, "fmt": f"bayer_rg{bits}", "bits": bits, "codec": "lossless", "xyz_um": [0, 0, 0]}
    s = ms.Session(ms.Profile.guess("t", 1.0), mode="quality")
    s.add(Frame(meta, pack_lossless(px)))
    s._s.wait()
    got = s._s.tile_rgb(0).astype(float)
    full = (1 << bits) - 1
    p = px.astype(float) / full
    exp = np.dstack([p[0::2, 0::2], (p[0::2, 1::2] + p[1::2, 0::2]) / 2, p[1::2, 1::2]]) * 255
    assert np.abs(got - exp).max() <= 1.0


def test_quick_grid_subpixel():
    sc = scan(nx=6, ny=5, jitter_px=12)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof, mode="quick")
    for f in sc.frames:
        s.add(f)
    rep = s.solve()
    e = errors(rep, sc, s.level)
    print(rep.summary(), "err rms", np.sqrt((e ** 2).mean()), "max", e.max())
    assert np.sqrt((e ** 2).mean()) < 0.2       # full-res px, from quarter-size images
    assert e.max() < 0.4
    assert rep.reshoot() == []


def test_quality_level_is_finer():
    sc = scan(nx=3, ny=3, jitter_px=12, seed=5)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof, mode="quality")
    for f in sc.frames:
        s.add(f)
    e = errors(s.solve(), sc, s.level)
    assert np.sqrt((e ** 2).mean()) < 0.05


def test_bad_frames_are_flagged_for_reshoot():
    sc = scan(nx=4, ny=3, blank={5}, moving={9}, seed=2)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof)
    for f in sc.frames:
        s.add(f)
    rep = s.solve()
    flagged = {r["index"] for r in rep.reshoot()}
    assert flagged == {5, 9}


def test_canvas_maps_pixels_to_stage():
    sc = scan(nx=4, ny=3, seed=4)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof)
    for f in sc.frames:
        s.add(f)
    s.solve()
    cv = s.render()
    assert (cv.owner >= 0).mean() > 0.9
    # the centre of frame 0 on the canvas maps back to (about) frame 0's stage position
    p = cv.poses[0]
    u = p["x_px"] / 4 - cv.origin[0] + (sc.w / 4 - 1) / 2
    v = p["y_px"] / 4 - cv.origin[1] + (sc.h / 4 - 1) / 2
    x, y = cv.to_stage(u, v)
    assert abs(x - p["x_um"]) < 10 and abs(y - p["y_um"]) < 10
    uu, vv = cv.to_px(x, y)
    assert abs(uu - u) < 1e-6 and abs(vv - v) < 1e-6
    assert abs(cv.um_per_px - 0.5 * 4) < 0.05
    cells = list(cv.grid(200.0))
    assert cells and all(c.image(cv).size for c in cells)


def test_calibrate_finds_matrix():
    sc = scan(nx=3, ny=3, overlap=0.4, jitter_px=1, seed=7)
    prof = ms.calibrate(sc.frames, "sim")
    assert abs(prof.um_per_px - 0.5) / 0.5 < 0.01
    assert abs(prof.rotation_deg - 0.55) < 0.15
    assert prof.mirrored
    assert prof.flat is not None and abs(prof.flat.mean() - 1) < 1e-3


def test_map_parts_equal_the_whole(tmp_path):
    sc = scan(nx=5, ny=4, seed=41)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof, backend="cpu", eta=False)
    for f in sc.frames:
        s.add(f)
    s.solve()
    lazy = s.render()
    whole = s.render()
    img, own = whole.image, whole.owner
    W, H = lazy.size
    assert img.shape == (H, W, 3) and lazy.shape == img.shape
    for (x0, y0, w, h) in [(0, 0, 100, 80), (W // 3, H // 4, 257, 133), (W - 50, H - 40, 50, 40)]:
        part, po = lazy.region(x0, y0, w, h, owner=True)
        assert (part == img[y0:y0 + h, x0:x0 + w]).all() and (po == own[y0:y0 + h, x0:x0 + w]).all()
    # cells and saved tiles come out the same as cuts of the whole map
    for c in list(lazy.grid(150.0))[:5]:
        x0, y0, w, h = c.px
        assert (c.image(lazy) == img[y0:y0 + h, x0:x0 + w]).all()
    from PIL import Image
    lazy.save(tmp_path / "m", tile=300)
    import json
    man = json.loads((tmp_path / "m" / "manifest.json").read_text())
    for t in man["tiles"][:6]:
        a = np.asarray(Image.open(tmp_path / "m" / t["file"]))
        assert a.shape[2] == 4
        cut = img[t["y"]:t["y"] + a.shape[0], t["x"]:t["x"] + a.shape[1]]
        assert (a[..., :3] == cut).all()
        # transparent exactly where no frame reaches
        o = own[t["y"]:t["y"] + a.shape[0], t["x"]:t["x"] + a.shape[1]]
        assert ((a[..., 3] == 0) == (o < 0)).all()


def test_objects_are_whole_from_one_frame():
    """Crystals and dust on the map: each object (with its margin) comes from a single frame, the seams run
    around them; the same map with plain nearest-centre seams cuts some of them."""
    sc = scan(nx=5, ny=4, seed=7)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof, mode="quality", backend="cpu", eta=False)
    for f in sc.frames:
        s.add(f)
    s.solve()
    cv = s.render(seams="objects")
    own = cv.owner
    ents = s.entities
    boxes = ents.boxes()
    assert len(ents) > 10 and ents.whole > 0.8 * len(ents)
    ox, oy = int(round(cv.origin[0])), int(round(cv.origin[1]))
    cut_objects = cut_voronoi = 0
    vor = s.render(seams="voronoi").owner
    for i, (x0, y0, w, h, o) in enumerate(boxes):
        if o < 0:
            continue
        m = ents.mask(i).astype(bool)
        sub = own[y0 - oy:y0 - oy + h, x0 - ox:x0 - ox + w][m]
        cut_objects += int((sub != o).any())
        cut_voronoi += int(len(set(vor[y0 - oy:y0 - oy + h, x0 - ox:x0 - ox + w][m].tolist())) > 1)
    print(len(ents), "objects,", ents.whole, "whole,", ents.too_big, "too big; cut by voronoi seams:", cut_voronoi)
    assert cut_objects == 0
    assert cut_voronoi > 0


def test_metrics():
    sc = scan(nx=4, ny=3, seed=5)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof, mode="quality", backend="cpu", eta=False)
    for f in sc.frames:
        s.add(f)
    s.solve()
    s.render()
    m = s.metrics()
    print(m)
    assert m["frames"] == 12 and m["pairs_used"] >= 15
    assert m["pair_rms_px"] < 0.5 and m["ncc_median"] > 0.5
    assert 0 <= m["seam_step_pct"] < 5 and 0 <= m["background_sigma_pct"] < 10
    assert m["objects_whole"] + m["objects_cut"] == m["objects"]


def test_soft_seams_leave_objects_alone():
    """Soft seams change only the background next to seams; objects are the same pixels either way."""
    sc = scan(nx=4, ny=3, seed=9)
    prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
    s = ms.Session(prof, mode="quality", backend="cpu", eta=False)
    for f in sc.frames:
        s.add(f)
    s.solve()
    hard = s.render(blend_px=0.0)
    img_h, own = hard.image.astype(float), hard.owner
    ents = s.entities
    soft = s.render(blend_px=16.0).image.astype(float)
    # objects untouched
    ox, oy = int(round(hard.origin[0])), int(round(hard.origin[1]))
    for i, (x0, y0, w, h, o) in enumerate(ents.boxes()):
        if o < 0:
            continue
        m = ents.mask(i).astype(bool)
        a = img_h[y0 - oy:y0 - oy + h, x0 - ox:x0 - ox + w][m]
        b = soft[y0 - oy:y0 - oy + h, x0 - ox:x0 - ox + w][m]
        assert (a == b).all()
    # the background next to seams: soft differs from hard there (blended), far from seams not at all
    seam = np.zeros(own.shape, bool)
    seam[:, 1:] |= own[:, 1:] != own[:, :-1]
    seam[1:, :] |= own[1:, :] != own[:-1, :]
    changed = np.abs(soft - img_h).max(axis=2) > 0
    assert changed.sum() > 0
    near = np.zeros_like(seam)
    ys, xs = np.nonzero(seam)
    for y, x in zip(ys[::7], xs[::7]):
        near[max(0, y - 20):y + 21, max(0, x - 20):x + 21] = True
    assert not changed[~near].any()


def test_crosses_pinned():
    """The profile's scale 0.3 % off: placed by the pairs, the map's crosses drift away from where the stage
    says they are, growing across the map; pinned as control points, each lands on its place."""
    sc = scan(nx=6, ny=4, seed=11, crosses_px=150.0, jitter_px=6)
    wrong = ms.Profile.guess("sim", 0.5 * 1.003, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)

    def off(rep, s, targets):
        """Each cross's distance from its place: found in the map's frames as placed, against the place."""
        from mstitch.crosses import refine
        scale = 2 ** s.level
        t = targets @ wrong.matrix().T / scale
        d = []
        for p in t:
            for k in range(len(s._s)):
                u, v = p - rep.positions_px[k]
                inf = s._s.tile_info(k)
                if 20 < u < inf["w"] - 20 and 20 < v < inf["h"] - 20:
                    c = refine(s._s.tile_rgb(k).astype(np.float32).mean(axis=2), u, v, 12)
                    if c is not None:
                        d.append((rep.positions_px[k] + c - p) * scale)
                    break
        d = np.array(d)
        # the map as a whole may sit anywhere (pins keep its shape, not its place): each cross against the rest
        return np.hypot(*(d - np.median(d, axis=0)).T)

    free = ms.Session(wrong, mode="quality", backend="cpu", eta=False)
    pinned = ms.Session(wrong, mode="quality", backend="cpu", eta=False)
    for f in sc.frames:
        free.add(f)
        pinned.add(f)
    rf = free.solve()
    rp = pinned.solve(anchors_um=sc.crosses_um)
    df, dp = off(rf, free, sc.crosses_um), off(rp, pinned, sc.crosses_um)
    print("free", np.abs(df).max(), "pinned", dp.max(), rp.stats)
    assert rp.stats["anchors_used"] > 10
    # what is left is the frames' own scale (0.3 % of half a frame: about 1 px at the edges), which the pins
    # measure: the camera's scale against the drawing
    assert np.sqrt((dp ** 2).mean()) < 0.7 and dp.max() < 1.7 and np.abs(df).max() > 2.0
    assert abs(rp.stats["frame_scale_ppm"] - 3000) < 400


def test_seams_hardly_seen():
    """Every frame up to 6 % brighter or darker, and lit unevenly (a tilt of its own): evened out and blended,
    the step across seams falls to what the texture itself gives (even frames, hard seams: 2.2 grey levels)."""
    sc = scan(nx=5, ny=4, seed=13, uneven=0.06)
    frames = sc.frames

    def step(gain, blend):
        prof = ms.Profile.guess("sim", 0.5, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=4)
        s = ms.Session(prof, mode="quality", backend="cpu", eta=False)
        for f in frames:
            s.add(f)
        s.solve()
        cv = s.render(gain=gain, blend_px=blend)
        hard = s.render(gain=None, blend_px=0.0)
        img = cv.image.astype(np.float32).mean(axis=2)
        own = hard.owner
        # mean brightness 6 px either side of each seam crossing (rows and columns), background only
        d = []
        for y in range(10, own.shape[0] - 10, 9):
            row = own[y]
            for x in np.flatnonzero(row[1:] != row[:-1])[::3]:
                if 8 <= x < own.shape[1] - 8 and row[x - 7] >= 0 and row[x + 8] >= 0:
                    d.append(abs(np.median(img[y - 3:y + 4, x - 7:x - 1]) - np.median(img[y - 3:y + 4, x + 2:x + 8])))
        return float(np.median(d)), s
    before, _ = step(None, 0.0)
    after, s = step("plane", 40.0)
    print("step before", before, "after", after, s.metrics().get("gain_max_pct"))
    assert after < 0.4 * before and after <= 2.5


def test_cross_in_a_small_window():
    """A cross with arms 6 px wide found with a small search window (as for crosses with numbers next to them)."""
    from mstitch.crosses import refine
    g = np.full((120, 120), 200.0, np.float32)
    cx, cy = 60.3, 57.6
    yy, xx = np.mgrid[0:120, 0:120] + 0.5
    g[(np.abs(yy - cy) < 3) & (np.abs(xx - cx) < 20)] = 60
    g[(np.abs(xx - cx) < 3) & (np.abs(yy - cy) < 20)] = 60
    c = refine(g, 61, 58, 13)
    assert c is not None and abs(c[0] - cx) < 0.6 and abs(c[1] - cy) < 0.6, c


def test_bare_substrate_and_dust_do_not_drag_frames():
    """Most of the sample bare, the same dust specks in every frame, a wide stage window (100x): a pair over bare
    substrate must not 'match' far from where the stage put it (before 0.6.8 frames went ~50 um off and the map
    repeated strips of the sample)."""
    import synth
    world0, vig0 = synth.world, synth.vignette

    def sparse(w, h, seed=0):
        img = world0(w, h, seed)
        yy, xx = np.mgrid[0:h, 0:w]
        img[~((xx < w * 0.35) & (yy < h * 0.4))] = (0.47, 0.52, 0.92)
        return img

    def dusty(w, h, k=0.35):
        v = vig0(w, h, k).copy()
        rng = np.random.default_rng(99)
        yy, xx = np.ogrid[0:h, 0:w]
        for _ in range(25):
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(3, 12)
            v *= (1 - 0.12 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))).astype(np.float32)
        return v

    synth.world, synth.vignette = sparse, dusty
    try:
        sc = synth.scan(nx=8, ny=8, w=640, h=480, overlap=0.35, um_per_px=0.05, jitter_px=20, seed=2, noise=3.0)
    finally:
        synth.world, synth.vignette = world0, vig0
    prof = ms.Profile.guess("sim", 0.05, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=5)
    s = ms.Session(prof, mode="quality")
    for f in sc.frames:
        s.add(f)
    rep = s.solve()
    e = errors(rep, sc, s.level)
    assert e.max() < 60, e.max()                # at most a few times the stage's own 20 px jitter


def test_bare_substrate_frames_held_by_crosses():
    """Mostly bare substrate: frames with nothing to match sit where the stage put them (20 px off). The lattice's
    crosses, given 2.5 um off as a whole (where the stage was this time), put every frame right: the pins keep
    the map's shape, not its place."""
    import synth
    world0 = synth.world

    def sparse(w, h, seed=0):
        img = world0(w, h, seed)
        yy, xx = np.mgrid[0:h, 0:w]
        img[~((xx < w * 0.35) & (yy < h * 0.4))] = (0.47, 0.52, 0.92)
        return img

    synth.world = sparse
    try:
        sc = synth.scan(nx=8, ny=8, w=640, h=480, overlap=0.35, um_per_px=0.2, jitter_px=20, seed=1, noise=3.0,
                        crosses_px=300.0)
    finally:
        synth.world = world0
    prof = ms.Profile.guess("sim", 0.2, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=5)
    s = ms.Session(prof, mode="quality", eta=False)
    for f in sc.frames:
        s.add(f)
    rep = s.solve(anchors_um=sc.crosses_um + np.array([2.0, -1.5]), anchor_radius_um=6.0)
    e = errors(rep, sc, s.level)
    assert rep.stats["anchors_used"] > 50 and e.max() < 1.5, (e.max(), rep.stats)


def test_reference_pins_frames_with_objects():
    """100x over mostly bare substrate with a few clusters of crystals: the clusters' frames, held only by the
    stage across the bare parts (20 px = 1 um), are found in a reference map at 1/5 resolution with the contrast
    the other way round, itself 1 um off as a whole: their distances become the reference's."""
    import synth
    world0 = synth.world

    def sparse(w, h, seed=0):
        img = world0(w, h, seed)
        yy, xx = np.mgrid[0:h, 0:w]
        keep = np.zeros((h, w), bool)
        rng = np.random.default_rng(seed + 7)
        for _ in range(6):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            keep |= (xx - cx) ** 2 + (yy - cy) ** 2 < (0.08 * w) ** 2
        img[~keep] = (0.47, 0.52, 0.92)
        return img

    synth.world = sparse
    try:
        sc = synth.scan(nx=8, ny=8, w=640, h=480, overlap=0.35, um_per_px=0.05, jitter_px=20, seed=1, noise=3.0)
    finally:
        synth.world = world0
    F = 5
    world = sc.sample.mean(axis=2)
    H, W = world.shape
    small = world[:H // F * F, :W // F * F].reshape(H // F, F, W // F, F).mean(axis=(1, 3))
    small = 0.3 + 0.8 * (1 - small) + np.random.default_rng(5).normal(0, 0.01, small.shape)
    minv = np.linalg.inv(sc.m)
    ref = ms.Reference(small.astype(np.float32),
                       np.c_[minv * F, minv @ (np.array([0.5 * F - 0.5] * 2) - sc.off) + np.array([1.0, -0.7])])
    prof = ms.Profile.guess("sim", 0.05, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=1.5)
    base = np.array((0.47, 0.52, 0.92))
    has = np.array([(np.abs(sc.sample[int(t[1] + sc.off[1]):int(t[1] + sc.off[1]) + sc.h,
                                      int(t[0] + sc.off[0]):int(t[0] + sc.off[0]) + sc.w] - base).max(axis=2) > 0.05).mean()
                    > 0.05 for t in sc.truth])

    def err(reference):
        s = ms.Session(prof, mode="quality", eta=False)
        for f in sc.frames:
            s.add(f)
        rep = s.solve(reference=reference)
        d = (rep.positions_px * 2 ** s.level - sc.truth)[has]
        d -= np.median(d, axis=0)
        return np.hypot(*d.T), rep

    free, _ = err(None)
    pinned, rep = err(ref)
    assert has.sum() >= 8 and rep.stats["reference_used"] >= 10
    assert free.max() > 5 and pinned.max() < 1.5, (free.max(), pinned.max(), rep.stats)


def test_design_pins_frames():
    """Bare substrate, crosses every 60 um: the lithography drawing rendered (crosses only, metal bright, 1.5 um
    off as a whole), and no map at all: each frame found in the drawing lands where it belongs."""
    import synth
    world0 = synth.world

    def bare(w, h, seed=0):
        img = world0(w, h, seed)
        img[:] = (0.47, 0.52, 0.92)
        return img

    synth.world = bare
    try:
        sc = synth.scan(nx=6, ny=5, w=640, h=480, overlap=0.3, um_per_px=0.2, jitter_px=12, seed=3, noise=3.0,
                        crosses_px=300.0)
    finally:
        synth.world = world0
    u = 0.4
    lo, hi = sc.crosses_um.min(0) - 40, sc.crosses_um.max(0) + 40
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], u), np.arange(lo[1], hi[1], u))
    img = np.ones(gx.shape, np.float32)
    rot = np.linalg.inv(sc.m) / np.linalg.norm(np.linalg.inv(sc.m)[:, 0])    # image axes in stage um
    for c in sc.crosses_um:
        d = np.stack([gx - c[0], gy - c[1]], -1) @ np.linalg.inv(rot).T          # stage -> image-aligned um
        arm = ((np.abs(d[..., 0]) <= 3.1) & (np.abs(d[..., 1]) <= 0.3)) | ((np.abs(d[..., 1]) <= 3.1) & (np.abs(d[..., 0]) <= 0.3))
        img[arm] = 255
    design = ms.Reference(img, [[u, 0, lo[0] + 1.5], [0, u, lo[1] - 1.0]], kind="design")
    prof = ms.Profile.guess("sim", 0.2, rotation_deg=0.55, flip_y=True, frame=(sc.w, sc.h), repeatability_um=3)
    out = {}
    for name, ref in (("free", None), ("design", design)):
        s = ms.Session(prof, mode="quality", eta=False)
        for f in sc.frames:
            s.add(f)
        rep = s.solve(reference=ref)
        out[name] = (errors(rep, sc, s.level), rep, s)
    e, rep, s = out["design"]
    assert rep.stats["design_found"] >= 20 and e.max() < 1.0, (e.max(), out["free"][0].max(), rep.stats)
    assert len(s.training_pairs) == rep.stats["design_found"]


def test_bundle_places_frames_in_the_drawing():
    """Crosses on bare substrate with a few clusters of crystals, the stage 12 px off: every frame placed in the
    drawing's coordinates to a fraction of a pixel from the crosses it sees and its overlaps, the camera's scale
    and turn measured, and the held-out crosses (each predicted without itself) honest about it."""
    import synth_drawing as sd
    dw = sd.drawing()
    frames, m, St, truth = sd.scan(dw)
    prof = ms.Profile.guess("sim", 0.05, rotation_deg=0.55, flip_y=True, frame=(640, 480), repeatability_um=1.0)
    s = ms.Session(prof, mode="quality", eta=False)
    for f in frames:
        s.add(f)
    # what the sample's placement is known to (a lattice from before): 3 um and 0.3 deg off
    t = np.radians(0.3)
    prior = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0]]) @ np.vstack([St, [0, 0, 1]])
    prior[:, 2] += [3.0, -2.0]
    rep = s.solve(drawing=dw, drawing_prior=prior)
    st = rep.stats
    assert st["bundle"] == "ok", st
    b = s.bundle
    scale = 2 ** s.level
    # frame k's working pixel (0, 0) is full-res (0.5, 0.5)
    err = np.array([np.hypot(*(b.q[k] - truth(k, 0.5 * (scale - 1), 0.5 * (scale - 1)))) for k in range(len(frames))])
    print("frames off the drawing: rms %.4f max %.4f um" % (np.sqrt((err ** 2).mean()), err.max()), st)
    # frames that see a cross: to a few nm; a frame over bare substrate with nothing to go by keeps the stage's
    # own error (here up to 0.6 um)
    seen = np.zeros(len(frames), bool)
    for k, u, v in np.asarray(getattr(s, "bundle_sightings", np.zeros((0, 3)))).reshape(-1, 3):
        seen[int(k)] = True
    assert seen.sum() >= 10 and err[seen].max() < 0.03, (err[seen].max(), seen.sum())
    assert err.max() < 1.0
    assert abs(st["bundle_camera_um_per_px"] - 0.05 * scale) < 0.0005
    # held out, a cross is predicted to a few nm where frames and overlaps hold it; where they do not (here
    # one cross whose frames hang on the stage alone) the held-out error says so
    assert st["bundle_loo_median_um"] < 0.02 and st["bundle_loo_max_um"] < 1.0, st


def test_bundle_without_prior_keeps_distances():
    """Where the sample lies is not known: the crosses' own directions turn the stage onto the drawing and the
    numbering is provisional, but every distance between frames is the drawing's."""
    import synth_drawing as sd
    dw = sd.drawing()
    frames, m, St, truth = sd.scan(dw, seed=2)
    prof = ms.Profile.guess("sim", 0.05, rotation_deg=0.55, flip_y=True, frame=(640, 480), repeatability_um=1.0)
    s = ms.Session(prof, mode="quality", eta=False)
    for f in frames:
        s.add(f)
    rep = s.solve(drawing=dw)
    assert rep.stats["bundle"] == "ok" and rep.stats["bundle_numbering"] == "provisional", rep.stats
    seen = sorted({int(k) for k in s.bundle_sightings[:, 0]})
    q = s.bundle.q
    T = {k: truth(k, 0.5, 0.5) for k in seen}
    d = [abs(np.hypot(*(q[a] - q[b])) - np.hypot(*(T[a] - T[b]))) for a in seen for b in seen if a < b]
    assert len(seen) >= 8 and max(d) < 0.03, max(d)


def test_cli_with_drawing(tmp_path):
    """The command line as MControl runs it: frames (.json + .npy), reference/drawing.json with where the
    sample lies; the map's manifest says where its pixels are in the drawing and how true it is."""
    import json
    import synth_drawing as sd
    from mstitch.__main__ import main
    dw = sd.drawing()
    frames, m, St, truth = sd.scan(dw, seed=3)
    for meta, px in sd.scan.raws:
        name = f"f{meta['seq']:03d}"
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(meta, codec="raw")))
        np.save(tmp_path / f"{name}.npy", px)
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "drawing.json").write_text(json.dumps({
        "name": "test", "origin": list(dw.origin), "pitch": list(dw.pitch), "n": list(dw.n),
        "outlines": [p.ravel().tolist() for p in dw.outlines], "stage_to_drawing": St.tolist()}))
    prof = ms.Profile.guess("sim", 0.05, rotation_deg=0.55, flip_y=True, frame=(640, 480), repeatability_um=1.0)
    prof.save(tmp_path / "profile.json")
    main(["stitch", str(tmp_path), "--profile", str(tmp_path / "profile.json"), "--mode", "quality",
          "--out", str(tmp_path / "map")])
    man = json.loads((tmp_path / "map" / "manifest.json").read_text())
    assert "drawing_from_px" in man and man["quality"]["bundle_numbering"] == "lattice", man.get("quality")
    assert man["quality"]["bundle_loo_median_um"] < 0.03
