"""Fast checks of the numeric core (CPU): registration, crosses, the solve.  The whole pipeline against the
simulator's truth: python -m mstitch simulate --no-summary (slow on a CPU)."""
import os

os.environ.setdefault("MSTITCH_CPU", "1")

import numpy as np
import scipy.ndimage as nd

from mstitch.config import Params
from mstitch.crosses import assign, centre
from mstitch.optics import Distortion
from mstitch.register import find_pairs, register_pairs


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    return nd.gaussian_filter(rng.normal(size=(1400, 1800)), 3) * 50 + 100


def test_ecc_registration_subpixel_and_gain_invariant():
    big = _scene()
    H, W = 480, 640
    P = np.array([(60.0, 60.0), (60 + 0.7 * W + 3.37, 60 - 2.21)])
    fr = {}
    rng = np.random.default_rng(1)
    for k, (x, y) in enumerate(P):
        img = nd.shift(big, (-y, -x), order=3)[:H, :W]
        fr[k] = (img * (1.4 if k else 1.0) + (25 if k else 0) + rng.normal(0, 1, img.shape)).astype(np.float32)
    pred = P - P[0] + np.array([[0, 0], [2.0, -3.0]])
    pairs = find_pairs(pred, W, H, 0.1)
    register_pairs(pairs, lambda k: fr[k], Params(), 25)
    pr = pairs[0]
    assert pr.ok, pr.why
    assert np.all(np.abs(pr.s - (P[1] - P[0])) < 0.02), pr.s
    sd = np.sqrt(np.diag(pr.cov))
    assert np.all(sd < 0.05)


def test_cross_centre_subpixel():
    yy, xx = np.mgrid[0:80, 0:80].astype(float)
    base = 150 - 70 * (((np.abs(yy - 40) < 1.2) & (np.abs(xx - 40) < 11)) | ((np.abs(xx - 40) < 1.2) & (np.abs(yy - 40) < 11)))
    img = nd.shift(nd.gaussian_filter(base.astype(float), 1.0), (0.29, 0.37), order=3)
    img += np.random.default_rng(0).normal(0, 1, img.shape)
    q, sig, fl = centre(img, np.array([40, 40]), 23.0, 2.4, -1)
    assert np.all(np.abs(q - [40.37, 40.29]) < 0.05), q


def test_lattice_assignment_rejects_off_lattice():
    rng = np.random.default_rng(0)
    nodes = np.array([(i, j) for i in range(5) for j in range(4)], float) * 90 + [13.0, -7.0]
    pts = np.vstack([nodes + rng.normal(0, 0.05, nodes.shape), [[13 + 45, -7 + 20], [200, 100]]])
    O, idx, res, ok = assign(pts, 90.0, 0.12 * 90)
    assert ok[:20].all() and not ok[20:].any()


def test_distortion_affine_part_removed():
    D = Distortion(648, 486, 5)
    D.params[0] = 0.05
    p, d = D.field()
    A = np.column_stack([p, np.ones(len(p))])
    resid = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
    assert np.abs(d - resid).max() < 0.15 * np.abs(d).max() + 1e-6


def test_hifrac_peak_and_gain():
    import numpy as np
    from scipy import ndimage as nd
    from mstitch.prep import hifrac
    rng = np.random.default_rng(0)
    g = nd.gaussian_filter(rng.random((256, 320)), 0.7) * 100 + 50
    a, b, c = hifrac(g), hifrac(nd.gaussian_filter(g, 2.0)), hifrac(3 * g)
    assert a > 2 * b
    assert abs(a - c) < 1e-6 * a
