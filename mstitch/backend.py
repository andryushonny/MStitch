"""Array backend: CuPy on an NVIDIA card (everything heavy runs there, in batches), NumPy otherwise.

All numeric modules take arrays from `xp` and never import cupy themselves, so the same code runs on the GPU
and, for tests or a PC without a card, on the CPU.
"""
from __future__ import annotations

import os

import numpy as np

xp = np
GPU = False
_why = ""

if os.environ.get("MSTITCH_CPU") != "1":
    try:
        import cupy as _cp

        _cp.cuda.runtime.getDeviceCount()
        # the kernels MStitch really uses: ndimage and elementwise ones are compiled at first use and need the
        # CUDA headers (cupy-cuda12x[ctk]); a PC missing them falls back to the processor here, not mid-run
        import cupyx.scipy.ndimage as _ndi
        a = _cp.random.random((64, 64), dtype=_cp.float32)
        _ndi.gaussian_filter(a, 1.0).sum()
        _ndi.sobel(a, 0).sum()
        _ndi.laplace(a).sum()
        (_cp.abs(_cp.fft.rfft2(a)) ** 2).sum()
        _cp.hypot(a, a).max()
        _cp.cuda.Stream.null.synchronize()
        xp, GPU = _cp, True
    except Exception as e:                       # no cupy, no card, wrong driver
        _why = f"{type(e).__name__}: {e}"

if GPU:
    import cupyx.scipy.ndimage as ndi            # noqa: F401
else:
    import scipy.ndimage as ndi                  # noqa: F401


def asnp(a) -> np.ndarray:
    """to host memory"""
    return a.get() if GPU and hasattr(a, "get") else np.asarray(a)


def asxp(a, dtype=None):
    """to the device (no copy when already there)"""
    return xp.asarray(a, dtype=dtype)


def info() -> dict:
    if not GPU:
        return {"backend": "cpu", "why": _why or "MSTITCH_CPU=1"}
    d = xp.cuda.Device()
    free, total = xp.cuda.runtime.memGetInfo()
    props = xp.cuda.runtime.getDeviceProperties(d.id)
    return {"backend": "cuda", "gpu": props["name"].decode(), "memory_gb": round(total / 2**30, 1),
            "free_gb": round(free / 2**30, 1), "sm": f"{props['major']}{props['minor']}"}


def batch_size(bytes_per_item: float, reserve: float = 0.3, cap: int = 512) -> int:
    """How many items fit into the free GPU memory at once (on the CPU: a modest fixed batch)."""
    if not GPU:
        return max(1, min(cap, 32))
    free, _ = xp.cuda.runtime.memGetInfo()
    return int(max(1, min(cap, free * (1 - reserve) // max(bytes_per_item, 1))))


def free_memory():
    if GPU:
        xp.get_default_memory_pool().free_all_blocks()
