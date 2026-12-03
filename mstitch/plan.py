"""Scan plans: a snake over the region (rows along stage X, every other row backwards), every frame approached
from the same side (x - back, y - back first: the backlash is the same for all frames and goes into t0).

Variants for the passes: the grid shifted (a part of the pitch), the snake started from another corner.  A reshoot
pass runs the same snake, in the same direction, shifted by a little in X, and takes only the frames asked for.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Variant:
    offset: tuple = (0.0, 0.0)       # part of the pitch, x and y
    corner: int = 0                  # 0: start x0 y0, 1: x1 y0, 2: x0 y1, 3: x1 y1
    name: str = "pass 1"


def field_um(M_full: np.ndarray, W: int, H: int) -> np.ndarray:
    """extent of one frame along the stage axes (um)"""
    Minv = np.linalg.inv(M_full)
    corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], float) - [W / 2, H / 2]
    s = corners @ Minv.T
    return s.max(0) - s.min(0)


def snake(region, M_full, W, H, overlap: float, v: Variant = Variant()):
    """[(row, col, x, y)] in scan order"""
    x0, y0, x1, y1 = region
    f = field_um(M_full, W, H)
    pitch = f * (1 - overlap)

    def axis(a, b, fw, pw, off):
        if b - a <= fw:
            c0 = (a + b) / 2 - off * pw
            n = 1 + (1 if off else 0)
            return [c0 + k * pw for k in range(n)]
        n = int(np.ceil((b - a - fw) / pw)) + 1
        start = a + fw / 2 - off * pw
        n += 1 if off else 0
        return [start + k * pw for k in range(n)]

    xs = axis(x0, x1, f[0], pitch[0], v.offset[0])
    ys = axis(y0, y1, f[1], pitch[1], v.offset[1])
    if v.corner in (1, 3):
        xs = xs[::-1]
    if v.corner in (2, 3):
        ys = ys[::-1]
    out = []
    for j, y in enumerate(ys):
        row = list(enumerate(xs))
        if j % 2:
            row = row[::-1]
        out += [(j, i, x, y) for i, x in row]
    return out, pitch


def shifted(plan, dx: float, keep: set | None = None):
    """the same snake moved by dx in X; only the (row, col) in keep (all if None)"""
    return [(j, i, x + dx, y) for (j, i, x, y) in plan if keep is None or (j, i) in keep]
