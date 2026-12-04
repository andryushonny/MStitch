"""The whole pipeline on the simulated microscope, against its known truth: every calibration made by the same
procedures as on the real microscope, then a scan; the error of the map is measured against the truth.

    python -m mstitch simulate --out sim_scan [--no-summary]
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np


def run_sim(out="sim_scan", interactive=False, region=(0, 0, 600, 450), lattice="el56", seed=0, quick=False, home=None, params=None):
    home = Path(home) if home else Path(tempfile.mkdtemp(prefix="mstitch_home_"))
    os.environ["MSTITCH_HOME"] = str(home)
    from . import calibrate as C
    from .calib import Calibration
    from .scan import Scanner
    from .sim import SimMicroscope

    m = SimMicroscope(seed=seed)
    obj = "10x"
    d = home / "calib" / obj
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "calib.json").exists():
        (d / "calib.json").write_text(json.dumps({"objective": obj, "frame_size": [m.W, m.H], "items": {}}))
    have = {k.split("@")[0] for k in json.loads((d / "calib.json").read_text())["items"]}
    log = lambda s: print("  " + s, flush=True)
    t = time.time()
    m.goto(x=300, y=220, z=5.0)
    steps = [("exposure", lambda: C.exposure(m, obj, ambient='dark', log=log)),
             ("dark", lambda: C.dark(m, obj, lambda q: True, n=8, ambient='dark', log=log)),
             ("flat", lambda: C.flat(m, obj, n=24, ambient='dark', log=log)),
             ("orientation", lambda: C.orientation(m, obj, ambient='dark', log=log)),
             ("distortion", lambda: C.distortion(m, obj, n=5, step_frac=0.2, n_avg=2, boot=6, ambient='dark', log=log)),
             ("scale", lambda: C.scale(m, obj, lattice, n=3, ambient='dark', log=log)),
             ("stage", lambda: C.stage(m, obj, n=4, ambient='dark', log=log)),
             ("filter", lambda: C.filter_band(m, obj, ambient='dark', log=log)),
             ("focus", lambda: C.focus(m, obj, ambient='dark', log=log)),
             ("focus_plane", lambda: C.focus_plane(m, obj, region, ambient='dark', log=log))]
    for name, fn in steps:
        if name in have and name not in ("focus", "focus_plane", "exposure"):
            print(f"calibrate {name}: kept from before", flush=True)
            continue
        print(f"calibrate {name}", flush=True)
        fn()
    print(f"calibrations: {time.time() - t:.0f} s", flush=True)
    cal = Calibration(obj, 'dark')
    # truth of the calibrations
    A_true = m.A_full / 2
    A = cal.A_half
    print(f"scale error vs truth: {1e6 * (np.sqrt(abs(np.linalg.det(A))) / np.sqrt(abs(np.linalg.det(A_true))) - 1):.0f} ppm")
    D = cal.distortion
    p, dl = D.field()
    print(f"distortion error vs truth: {2*np.sqrt(((dl - m.D.delta(p))**2).sum(1).mean()):.3f} px rms (full), "
          f"truth max {2*np.hypot(*m.D.delta(p).T).max():.2f} px")
    from .config import Params
    pr = Params(max_passes=2 if quick else 3, max_reshoot_rounds=1, **(params or {}))
    sc = Scanner(m, obj, region, lattice, out, params=pr, interactive=interactive, cal=cal)
    res = sc.run()
    print(json.dumps({k: res.get(k) for k in ("ok", "status", "decision")}, default=str))
    q = res.get("quality", {})
    print("holdout rms um:", q.get("holdout_rms_um"), "fails:", q.get("fails"))
    return 0 if res.get("ok") else 3
