"""Command line, for scans saved with MControl's Frame.save() (name.png or name.npy + name.json).

    python -m mstitch calibrate FOLDER --objective 10x --out profiles/10x.json
    python -m mstitch stitch FOLDER --profile profiles/10x.json [--mode quick|quality] --out scans/chip7
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import Profile, Session, calibrate


class _Saved:          # what Session.add / calibrate read from an MControl Frame
    def __init__(self, meta, data):
        self.meta, self.data = meta, data


def load_folder(folder: Path):
    """Yields (kind, item): ('frame', _Saved) for .npy sensor data, ('image', (img, x, y)) for colour images."""
    from PIL import Image

    for js in sorted(folder.glob("*.json")):
        meta = json.loads(js.read_text())
        xyz = meta.get("xyz_um") or [0, 0, 0]
        npy, img = js.with_suffix(".npy"), None
        if npy.exists():
            px = np.load(npy)
            meta = dict(meta, codec="raw")
            yield "frame", _Saved(meta, px.astype("<u2" if px.dtype != np.uint8 else np.uint8).tobytes())
            continue
        for ext in (".png", ".tif", ".tiff", ".jpg"):
            if js.with_suffix(ext).exists():
                img = np.asarray(Image.open(js.with_suffix(ext)).convert("RGB"))
                break
        if img is not None:
            yield "image", (img, float(xyz[0]), float(xyz[1]))


def _np_array(v):
    import numpy as _np
    return _np.asarray(v, float)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mstitch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="measure an objective's profile")
    c.add_argument("folder", type=Path)
    c.add_argument("--objective", required=True)
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("stitch", help="stitch a saved scan")
    s.add_argument("folder", type=Path)
    s.add_argument("--profile", type=Path, required=True)
    s.add_argument("--mode", default="quick", choices=["quick", "quality"])
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--seams", default="objects", choices=["objects", "voronoi"],
                   help="objects: crystals, crosses etc. each taken whole from one frame, seams only through the "
                        "background (default); voronoi: each pixel from the nearest frame centre")
    s.add_argument("--anchors", type=Path, default=None,
                   help="control points csv (x_um,y_um): crosses pinned at these stage places (default: anchors.csv "
                        "in the folder, if there)")
    s.add_argument("--reference", type=Path, default=None,
                   help="a map of the same place by a weaker objective, true to the lattice (png, with a .json beside "
                        "it: to_stage 2x3 px -> stage um, um_per_px): every frame found in it is pinned there "
                        "(default: every reference/*.png in the folder with its .json: map.png, design.png)")
    s.add_argument("--save-pairs", type=Path, default=None,
                   help="save every frame found in the drawing, with the drawing where it is (npz), to this folder")
    s.add_argument("--reference-weight", type=float, default=0.25,
                   help="how hard a frame found in the reference is held there, against a perfect pair's 1")
    s.add_argument("--anchor-weight", type=float, default=0.25,
                   help="how hard crosses pull their frames against a perfect overlap's 1 (small: seams stay exact)")
    s.add_argument("--gain", default="plane", choices=["plane", "scalar", "none"],
                   help="frames' brightness evened out against each other: per colour times exp(a + bx + cy) "
                        "(plane, default), times a constant (scalar), or not")
    s.add_argument("--blend", type=float, default=40.0,
                   help="soft seams through the background over this many pixels (0: hard seams)")
    a = ap.parse_args(argv)

    items = list(load_folder(a.folder))
    if not items:
        sys.exit(f"no frames (name.json + name.png/.npy) in {a.folder}")
    if a.cmd == "calibrate":
        prof = calibrate([it if k == "image" else it for k, it in items], a.objective)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        prof.save(a.out)
        print(f"{a.objective}: {prof.um_per_px:.4f} um/px, rotation {prof.rotation_deg:.3f} deg, "
              f"mirrored {prof.mirrored}, repeatability {prof.repeatability_um:.2f} um -> {a.out}")
        return
    t = time.perf_counter()
    ses = Session(Profile.load(a.profile), mode=a.mode)
    for k, it in items:
        ses.add(it) if k == "frame" else ses.add_image(*it)
    # control points: anchors.csv next to the frames (x_um, y_um: crosses' true stage places), or --anchors
    anchors, radius = None, None
    af = a.anchors or (a.folder / "anchors.csv")
    if Path(af).exists():
        import numpy as _np
        tab = _np.loadtxt(af, delimiter=",", skiprows=1, ndmin=2)   # (not `t`: that is the start time)
        if tab.size:
            anchors = tab[:, :2]
            # a third column: how far around each place to look (um): small, so numbers next to a cross
            # are not taken for it
            if tab.shape[1] >= 3:
                radius = float(_np.median(tab[:, 2]))
    # a reference map (weaker objective, true to the lattice): reference/map.png + map.json in the folder (a
    # folder of its own: its .json is not a frame's)
    # and the lithography drawing rendered there: reference/design.png (kind "design")
    from .reference import Reference
    ref = [Reference.load(a.reference)] if a.reference else Reference.load_all(a.folder / "reference")
    # the lithography drawing (reference/drawing.json, MControl writes it): crosses found on the frames by
    # themselves, named, and every frame solved in the drawing's coordinates
    dw, prior = None, None
    dj = a.folder / "reference" / "drawing.json"
    if dj.exists():
        import json as _json
        from .drawing import Drawing
        dw = Drawing.load(dj)
        pj = _json.loads(dj.read_text()).get("stage_to_drawing")
        prior = _np_array(pj) if pj else None
    rep = ses.solve(anchors_um=anchors, anchor_radius_um=radius, anchor_weight=a.anchor_weight, reference=ref,
                    reference_weight=a.reference_weight, drawing=dw, drawing_prior=prior)
    # frames and the drawing where each really is: material for a model that tells lithography in a frame
    if a.save_pairs and getattr(ses, "training_pairs", None):
        a.save_pairs.mkdir(parents=True, exist_ok=True)
        import numpy as _np
        for q in ses.training_pairs:
            _np.savez_compressed(a.save_pairs / f"{a.folder.name}_{q['k']:05d}.npz", **q)
    cv = ses.render(seams=a.seams, blend_px=a.blend, gain=None if a.gain == "none" else a.gain)
    cv.save(a.out)
    print(rep.summary(), f"| {time.perf_counter() - t:.1f} s -> {a.out}")
    if rep.stats.get("bundle"):
        st = rep.stats
        if st["bundle"] == "ok":
            print(f"on the drawing ({st.get('bundle_numbering')}): {st['bundle_crosses']} crosses, "
                  f"{st['bundle_sightings_used']} of {st['bundle_sightings']} sightings; held out: median "
                  f"{st.get('bundle_loo_median_um') or 0:.3f}, worst {st.get('bundle_loo_max_um') or 0:.3f} um; camera "
                  f"{st.get('bundle_camera_um_per_px') or 0:.5f} um/px, turned {st.get('bundle_camera_turn_deg') or 0:.3f} deg")
        else:
            print(f"on the drawing: no ({st['bundle']})")
    if rep.stats.get("anchors_given"):
        st = rep.stats
        # a statistic the run had no data for is None: printed as 0, never a crash after the map is saved
        print(f"crosses pinned: {st.get('anchors_used') or 0} of {st.get('anchors_found') or 0} found ({st['anchors_given']} given), "
              f"left {st.get('anchor_rms_px') or 0:.2f} px, drift before {st.get('anchor_drift_before_px') or 0:.2f} px")
    import json
    (a.out / "metrics.json").write_text(json.dumps(ses.metrics(), indent=1))
    # the objects on the map in stage um (centre, size, whole from one frame or not): for planning the next
    # scan so that they sit well inside frames
    if ses.entities is not None and len(ses.entities):
        b = ses.entities.boxes()
        ox, oy = cv.origin
        rows = ["x_um,y_um,w_um,h_um,whole"]
        for x0, y0, w, h, own in b:
            cx, cy = cv.to_stage(x0 - ox + w / 2, y0 - oy + h / 2)
            ax, ay = cv.to_stage(x0 - ox, y0 - oy)
            bx, by = cv.to_stage(x0 - ox + w, y0 - oy + h)
            rows.append(f"{float(cx):.3f},{float(cy):.3f},{abs(float(bx - ax)):.3f},{abs(float(by - ay)):.3f},{int(own >= 0)}")
        (a.out / "objects.csv").write_text("\n".join(rows) + "\n")
    if ses.entities is not None:
        e = ses.entities
        print(f"objects: {len(e)}, {e.whole} whole from one frame, {e.too_big} larger than a frame holds "
              f"(cut by seams as usual)")
    for r in rep.reshoot():
        print(f"  reshoot frame {r['index']} at ({r['x_um']:.1f}, {r['y_um']:.1f}) um: {r['reason']}")


if __name__ == "__main__":
    main()
