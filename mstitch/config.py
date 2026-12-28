"""Where MStitch keeps its data, and every tunable number in one place (Params).

Params can be overridden per objective by the user from the summary window (decline -> the changed values are
remembered in params_<obj>.json and used by the next scan).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def data_dir() -> Path:
    base = os.environ.get("MSTITCH_HOME") or (
        Path(os.environ["LOCALAPPDATA"]) / "MStitch" if os.name == "nt" and "LOCALAPPDATA" in os.environ
        else Path.home() / ".mstitch")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class Params:
    # --- phase correlation (half-size grey, cycles per half-size px)
    alpha: float = 0.8              # partial whitening |X|^-alpha
    k_lo: float = 0.01              # band-pass: kills the slow background left by the flat
    k_hi: float = 0.10              # ... and the pixel noise / fixed pattern
    tukey: float = 0.25             # window
    search_margin_px: float = 15.0  # search window = stage repeatability + this (half px)
    # --- refinement: ECC (zero-mean normalised correlation), batched
    ecc_sigma: float = 0.8           # ECC pre-smoothing (as OpenCV's gaussFiltSize)
    ecc_iter: int = 30
    pair_sigma_px: float = 0.05      # a priori sigma of a pair's shift, half px (the solve rescales it by the residuals)
    subpatches: int = 6             # calibrations only: ECC correspondences per pair over the overlap (distortion)
    # --- acceptance of a pair
    min_overlap: float = 0.10
    min_psr: float = 20.0
    min_rho: float = 0.80
    # --- crosses
    cross_thr: float = 0.45         # NCC of both arms
    cross_sigma_floor_um: float = 0.01
    cross_holdout: float = 0.15     # crosses kept out of the solve to measure the true error
    lattice_tol_frac: float = 0.12  # a cross further than this part of the pitch from its node is not a cross
    # --- solve
    stage_sigma_um: float = 1.0     # how far the stage may miss (repeatability, after backlash taken out)
    distortion_prior: float = 1.0   # x bootstrap sigma of the calibration (calibrations' solve)
    loss: str = "soft_l1"
    f_scale: float = 3.0            # in sigmas
    # --- strict quality limits (the scan fails, or reshoots, rather than passing below these)
    target_um: float = 0.10         # held-out crosses rms vs the lattice
    max_pair_outliers: float = 0.05
    max_cross_outliers: float = 0.05
    max_chi2: float = 25.0          # (not used since 2.2: the pairs' sigma is measured from their residuals)
    max_stage_scale_dev: float = 0.03   # beyond this the stage's predictions are unreliable
    max_backlash_um: float = 6.0
    max_A_change: float = 0.002     # scale/rotation vs the calibration (relative)
    stability_um: float = 0.05      # (not used since 2.2: one pass)
    max_passes: int = 4             # (not used since 2.2: one pass)
    max_reshoot_rounds: int = 3       # (kept for old parameter files; every retake is a whole shifted pass now)
    early_check_rows: int = 2       # after this many rows the pairs are checked, and the scan stops if bad
    early_max_bad: float = 0.30
    # --- acquisition
    overlap: float = 0.30
    back_um: float = 30.0           # every frame approached from x-, y-
    settle_ms: float = 30.0
    average: int = 1
    reshoot_shift_frac: float = 0.10  # (not used since 2.2)
    big_scan: int = 500               # above: stitched in grey, colour map shrunk to map_budget_mb
    map_budget_mb: float = 100.0
    trial_frames: int = 100           # (not used since 2.2: no trial scan)
    # --- the map's look (brightness only: no pixel moves, the geometry is the same)
    blend: bool = True              # soft seams + one brightness factor per frame
    crop: bool = True               # cut the stepped edges: the map is one rectangle
    # --- disk
    temp_budget_gb: float = 5.0
    keep_frames: bool = False

    @classmethod
    def load(cls, objective: str | None = None) -> "Params":
        p = cls()
        if objective:
            f = data_dir() / f"params_{objective}.json"
            if f.exists():
                p = p.updated(json.loads(f.read_text(encoding="utf-8")))
        # limits set for this run (--param key=value, from mc-operator's Settings) over everything else
        return p.updated(RUN_OVERRIDES) if RUN_OVERRIDES else p

    @staticmethod
    def overrides(objective: str) -> dict:
        f = data_dir() / f"params_{objective}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def updated(self, d: dict) -> "Params":
        names = {f.name: f.type for f in fields(self)}
        kw = asdict(self)
        for k, v in d.items():
            if k in names:
                t = type(getattr(self, k))
                kw[k] = (str(v).lower() in ("1", "true", "on", "yes")) if t is bool and isinstance(v, str) else t(v)
        return Params(**kw)

    def save_overrides(self, objective: str):
        base = asdict(Params())
        diff = {k: v for k, v in asdict(self).items() if base[k] != v}
        (data_dir() / f"params_{objective}.json").write_text(json.dumps(diff, indent=1), encoding="utf-8")
        return diff


# --param key=value from the command line: applied by every Params.load of this run
RUN_OVERRIDES: dict = {}


def objective_key(objective) -> str:
    """10, "10", "10x" -> "10x" """
    s = str(objective).lower().strip()
    return s if s.endswith("x") else f"{int(float(s))}x"
