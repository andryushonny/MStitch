"""MStitch 2: calibrated, cross-anchored stitching of MControl scans.

    import mstitch as ms
    from mcontrol import Microscope

    m = Microscope()
    cal = ms.Calibration("10x")
    print("\\n".join(map(str, cal.check(exposure_ms=m.camera.exposure_ms, lattice="el56"))))
    ms.calibrate.focus_plane(m, "10x", region)          # ... whatever the gate asks for
    res = ms.Scanner(m, "10x", region, lattice="el56", out="scans/chip7").run()
"""
from . import backend, calibrate
from .backend import info
from .calib import Calibration, NotReady
from .config import Params
from .crosses import LATTICES
from .scan import Scanner, ScanFailed

__version__ = "2.1.11"
__all__ = ["Calibration", "NotReady", "Params", "Scanner", "ScanFailed", "LATTICES", "calibrate", "info", "backend"]
