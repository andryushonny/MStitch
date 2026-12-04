# MStitch 2

Stitching for **MControl** scans with a guaranteed, measured accuracy: filtered phase correlation + ECC, crosses of
the substrate's lattice as anchors, one global least squares. Everything heavy runs on the NVIDIA card (CuPy,
batches); without a card the same code runs on the CPU.

MStitch 2 refuses to scan an objective that is not calibrated, and refuses to call a stitch a result when it
does not meet its limits. It drives the microscope itself (through mcontrol, as the operator's assistant), so it
can take frames again and make more passes until the map is stable.

## Install (operator PC)
mc-operator installs and updates it by itself. By hand:
```
uv add "mstitch[cuda,mcontrol] @ git+https://github.com/andryushonny/MStitch"
python -m mstitch info                      # which GPU
```

## Before a scan: the gate
Per objective (4x, 10x, 20x, 100x), every item must be green, else the scan is refused:

| item | made by | valid |
|---|---|---|
| ambient | asked by mc-operator at every opening of a project: room dark / white light / yellow light (clean zone) | per session |
| lattice | chosen in mc-operator: e-beam `el56` (90 um) or optical `opt30` (200 um) | per sample |
| orientation | `mstitch calibrate orientation` (stage -> pixel matrix) | per objective |
| distortion | `mstitch calibrate distortion` (5x5 grid, polynomial degree 5, must be significant) | per objective |
| dark | `mstitch calibrate dark` (lamp off, confirmed by the operator) | per room light and exposure |
| flat + vignetting | `mstitch calibrate flat` (vignetting left after it < 2 %) | per room light, exposure and lamp level |
| scale | `mstitch calibrate scale --lattice el56` (3x3 frames over the crosses) | per objective |
| exposure | `mstitch calibrate exposure` (no saturated pixel) | per room light |
| stage | `mstitch calibrate stage` (repeatability, backlash from 4 sides, settling time) | per objective |
| filter | `mstitch calibrate filter` (correlation band from the coherence of real overlaps) | per objective |
| focus plane | the operator's focus points of this objective (>= 3 around the region); else measured at the scan's start | per sample |

`mstitch calibrate all` (mc-operator: Calibration -> All) runs every missing item in order and asks the operator
only to put the stage where a step needs it. Everything is kept on this PC (%LOCALAPPDATA%\MStitch), shared by all
projects.
```
python -m mstitch status --objective 10x --ambient dark --lattice el56 --region 0 0 800 600
```
The calibrations measured in the experiments (orientation, distortion; dark and flat for a dark room) of 10x,
20x, 100x come with the package; scale, vignetting and the session items have to be made.

## A scan
```
python -m mstitch scan --objective 10x --ambient dark --lattice el56 --region 0 0 800 600 --out scans/chip7
```
1. gate; temporary space estimated (budget 5 GB, frames deleted at the end); a scan of more than 500 frames
   starts with a ~100-frame trial in the middle of the region and goes on only if it passed; it is stitched in
   grey (frames kept as 16-bit, compressed: 1/64 count steps, no loss) and its colour map is shrunk to <= 100 MB;
2. snake, every frame approached from the same side, z from the focus plane; frames corrected on the GPU while
   the stage moves; after 2 rows the pairs are checked and the scan stops at once if they fail (focus, exposure);
3. linear least squares (pairs + stage): zero approximation;
4. crosses found in every frame (both arms needed: labels, hairs, dust do not pass), put into the drawing's
   coordinates and named by the lattice; a candidate off the lattice is not a cross; 15 % kept out;
5. nonlinear least squares, all terms: frame positions, scale matrix A, distortion (on top of the calibration),
   stage scale/rotation and shift; robust loss, outliers out (limited share);
6. strict limits: held-out crosses vs the lattice (target 0.1 um), chi^2 of pairs and crosses, outlier shares,
   physics (stage scale, A and distortion vs their calibrations); bad frames are taken again by the same snake
   shifted a little in X;
7. another whole pass with the snake shifted a little and started from the opposite corner (a bad pass is never
   patched: the whole region is taken again), until two passes agree within 0.05 um; then one solve over all;
8. map (tiles, nearest frame centre, no ghosting), crosses marked, uncertainty map, summary window:
   **Confirm** (only if all limits are met) or **Decline** (changed parameters kept for the next scan).

A stitch that fails its limits is written to `FAILED_preview/` and reported as failed, never as the map.

Exit codes: 0 done, 2 refused by the gate, 3 failed the limits, 1 error. Events: JSON lines on stdout.

## Output
`manifest.json` (size, um_per_px, stage_from_px, lattice_from_px, quality), `tiles/*.png`, `crosses.csv`,
`poses.csv`, `preview.png` (crosses: green used, blue held out, red/orange rejected; bad frames red),
`uncertainty.png`, `report.json`.

## Test
```
pytest tests                                 # core, CPU
python -m mstitch simulate --no-summary      # every calibration + a scan on the simulated microscope, vs its truth
```

## Layout
`backend` CuPy/NumPy, `prep` dark/flat/half-size/undistort, `register` phase correlation + ECC (batched),
`crosses` detection and lattice, `solve` least squares, `scan` the whole scan, `calib` the gate, `calibrate`
the procedures, `render` map and marks, `summary` the window, `sim` the simulated microscope.
