"""Command line (also what mc-gui runs).

  python -m mstitch info
  python -m mstitch status   --objective 10x --ambient dark|white|yellow [--lattice el56] [--region x0 y0 x1 y1] [--json]
  python -m mstitch calibrate ITEM --objective 10x --ambient dark|white|yellow [--lattice el56] [--region x0 y0 x1 y1]
        ITEM: all exposure dark flat vignetting focus stage orientation distortion filter scale focus-plane
  python -m mstitch scan     --objective 10x --ambient dark|white|yellow --lattice el56 --region x0 y0 x1 y1 --out DIR [--no-summary]
  python -m mstitch scan ... --capture-only     # only take the frames (kept in DIR/session), stitch later
  python -m mstitch scan --resume --out DIR     # go on with an interrupted session
  python -m mstitch stitch --out DIR [--no-summary]   # stitch a session, without the microscope (any PC)
  python -m mstitch simulate --out DIR          # the whole pipeline on the simulated microscope

Events are printed as JSON lines ({"event": ..., "level": info|warn|error, "msg": ...}); exit code 0 = done,
2 = refused by the gate, 3 = stitch failed its quality limits, 1 = error.
"""
from __future__ import annotations

import argparse
import json
import sys


def _connect(a):
    if a.sim:
        from .sim import SimMicroscope
        return SimMicroscope()
    from mcontrol import Assistant, Microscope
    cls = Microscope if a.role == "operator" else Assistant
    return cls(host=a.host, name="MStitch") if a.host else cls(name="MStitch")


_ASK_STDIN = False


def _ask(q: str) -> bool:
    if _ASK_STDIN:                        # mc-operator shows the question and writes the answer back
        _emit(dict(event="ask", level="info", msg=q))
        return sys.stdin.readline().strip().lower().startswith("y")
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk(); r.withdraw()
        ok = messagebox.askokcancel("MStitch", q)
        r.destroy()
        return ok
    except Exception:
        return input(q + " [y/N] ").strip().lower().startswith("y")


def _emit(e):
    print(json.dumps(e, ensure_ascii=False, default=str), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mstitch")
    ap.add_argument("cmd", choices=["info", "status", "calibrate", "scan", "stitch", "simulate"])
    ap.add_argument("item", nargs="?")
    ap.add_argument("--objective", default="10x")
    ap.add_argument("--lattice", choices=["el56", "opt30"])
    ap.add_argument("--ambient", choices=["dark", "white", "yellow"], help="the room light now (dark, flat, exposure are kept per ambient)")
    ap.add_argument("--region", nargs=4, type=float)
    ap.add_argument("--out")
    ap.add_argument("--host")
    ap.add_argument("--role", default="assistant", choices=["assistant", "operator"])
    ap.add_argument("--sim", action="store_true", help="the simulated microscope")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--capture-only", action="store_true", help="scan: take the frames into the session and stop; stitch later (mstitch stitch --out DIR)")
    ap.add_argument("--resume", action="store_true", help="scan: go on with the session in --out (the frames not on the disk yet)")
    ap.add_argument("--keep-raw", action="store_true", help="scan: keep the camera's own frames too (about 2x the disk)")
    ap.add_argument("--blend", choices=["on", "off"], help="soft seams and brightness matching of the map (default on)")
    ap.add_argument("--crop", choices=["on", "off"], help="cut the map to one rectangle (default on)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--focus-points", nargs="*", type=float, default=[], help="x y z triples (um): the operator's focus points of this objective")
    ap.add_argument("--focus-metric", choices=["hifrac", "sobel", "laplace"], default="hifrac", help="what sharp means for focusing")
    ap.add_argument("--hifrac-k", type=float, default=0.15, help="hifrac's cut, cycles per pixel of the half-size frame (per objective)")
    ap.add_argument("--autofocus", choices=["on", "off"], default="on", help="off: no focus measured at the scan's start; z from the focus points, else the z it starts at")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="a limit or setting for this run (e.g. target_um=0.15 max_chi2=40); see Params in config.py")
    ap.add_argument("--ask", choices=["dialog", "stdin"], default="dialog", help="how the operator is asked")
    ap.add_argument("--exposure-ms", type=float, help="status: the camera's exposure (else asked from the microscope)")
    ap.add_argument("--light", type=int, help="status: the lamp level (else asked from the microscope)")
    a = ap.parse_args(argv)
    from . import prep
    prep.FOCUS.update(metric=a.focus_metric, k=a.hifrac_k)
    from . import config
    from dataclasses import fields
    known = {f.name for f in fields(config.Params)}
    for kv in a.param:
        k, _, v = kv.partition("=")
        if k.strip() not in known:
            ap.error(f"--param {kv}: no such parameter")
        config.RUN_OVERRIDES[k.strip()] = v.strip()
    global _ASK_STDIN
    _ASK_STDIN = a.ask == "stdin"

    if a.cmd == "info":
        from .backend import info
        print(json.dumps(info()))
        return 0
    if a.cmd == "simulate":
        from .selftest import run_sim
        return run_sim(a.out or "sim_scan", interactive=not a.no_summary)

    from .calib import Calibration, NotReady
    if a.cmd == "stitch":
        # a session taken earlier, here or on another PC: no microscope
        from .scan import ScanFailed, Scanner
        if not a.out:
            ap.error("stitch needs --out: the scan's folder (with session/ in it)")
        try:
            sc = Scanner.from_session(a.out, on_event=_emit, interactive=not a.no_summary)
        except ScanFailed as e:
            _emit(dict(event="failed", level="error", msg=str(e)))
            return 1
        if a.blend:
            sc.p.blend = a.blend == "on"
        if a.crop:
            sc.p.crop = a.crop == "on"
        res = sc.stitch()
        return 0 if res.get("ok") else 3
    if a.cmd == "status":
        cal = Calibration(a.objective, a.ambient)
        kw = dict(region=tuple(a.region) if a.region else None, lattice=a.lattice)
        if a.exposure_ms is not None:
            kw.update(exposure_ms=a.exposure_ms, light_level=a.light)
        else:
            try:
                m = _connect(a)
                kw.update(exposure_ms=float(m.camera.exposure_ms), light_level=int(m.light.level))
            except Exception as e:                  # status without the microscope: what can be checked
                _emit(dict(event="status", level="warn", msg=f"microscope not reached ({e}): exposure and lamp not compared"))
        ok, cs = cal.ready(**kw)
        if a.json:
            print(json.dumps(dict(ready=ok, objective=cal.obj, checks=[c.__dict__ for c in cs])))
        else:
            print("\n".join(map(str, cs)))
            print("READY" if ok else "NOT READY: the scan will be refused")
        return 0 if ok else 2

    m = _connect(a)
    if a.cmd == "calibrate":
        from . import calibrate as C
        log = lambda s: _emit(dict(event="curve", level="info", msg="focus curve", **s) if isinstance(s, dict) else dict(event="calibrate", level="info", msg=s))
        it = (a.item or "").replace("-", "_")
        amb = a.ambient
        try:
            if amb is None:
                raise ValueError("say the room light: --ambient dark | white | yellow")
            if it == "all":
                done = C.calibrate_all(m, a.objective, amb, a.lattice, _ask, log=log,
                                       on_step=lambda s, k, n: _emit(dict(event="step", level="info", item=s, i=k, n=n, msg=f"{k+1}/{n}: {s}")))
                _emit(dict(event="calibrated", level="info", item="all", msg=f"done: {', '.join(done) or 'nothing missing'}"))
                return 0
            if it == "filter":
                r = C.filter_band(m, a.objective, ambient=amb, log=log)
            elif it == "stage":
                r = C.stage(m, a.objective, ambient=amb, log=log)
            elif it == "dark":
                r = C.dark(m, a.objective, _ask, ambient=amb, log=log)
            elif it == "scale":
                r = C.scale(m, a.objective, a.lattice or "el56", ambient=amb, log=log)
            elif it == "focus_plane":
                r = C.focus_plane(m, a.objective, tuple(a.region), ambient=amb, log=log)
            elif it in ("exposure", "flat", "vignetting", "orientation", "distortion", "focus"):
                r = getattr(C, it)(m, a.objective, ambient=amb, log=log)
            else:
                ap.error(f"unknown item {a.item}")
        except Exception as e:                       # noqa: BLE001
            _emit(dict(event="calibrate", level="error", msg=str(e)))
            return 1
        _emit(dict(event="calibrated", level="info", item=it, msg="saved", value={k: v for k, v in r.items() if k != "curve"}))
        return 0

    if a.cmd == "scan":
        from .scan import ScanFailed, Scanner
        if a.resume:
            if not a.out:
                ap.error("scan --resume needs --out: the folder of the session")
            a.lattice, a.region, a.ambient = a.lattice or "el56", a.region or (0, 0, 1, 1), a.ambient or "dark"   # from the session
        elif not (a.lattice and a.region and a.out and a.ambient):
            ap.error("scan needs --lattice, --ambient, --region and --out")
        from .config import Params
        prm = Params.load(a.objective.lower() if a.objective.lower().endswith("x") else f"{a.objective}x")
        if a.blend:
            prm.blend = a.blend == "on"
        if a.crop:
            prm.crop = a.crop == "on"
        sc = Scanner(m, a.objective, a.region, a.lattice, a.out, params=prm, on_event=_emit, interactive=not a.no_summary, ambient=a.ambient, autofocus=a.autofocus == "on",
                     focus_points=[a.focus_points[i:i + 3] for i in range(0, len(a.focus_points) - 2, 3)],
                     capture_only=a.capture_only, resume=a.resume, keep_raw=a.keep_raw)
        try:
            res = sc.run()
        except NotReady as e:
            _emit(dict(event="refused", level="error", msg=str(e)))
            return 2
        return 0 if res.get("ok") else 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
