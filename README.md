# MStitch 2

Stitching for **MControl** scans with a guaranteed, measured accuracy: filtered phase correlation (sub-pixel by
the upsampled DFT), crosses of the substrate's lattice as anchors, one linear least squares with the physics in
it. Everything heavy runs on the NVIDIA card (CuPy, batches); without a card the same code runs on the CPU.

MStitch 2 refuses to scan an objective that is not calibrated, and refuses to call a stitch a result when it
does not meet its limits. It drives the microscope itself (through mcontrol, as the operator's assistant).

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
1. gate; the disk space checked (the frames are kept, see "A session"); a scan of more than 500 frames is
   stitched in grey (frames kept as 16-bit, compressed: 1/64 count steps, no loss) and its colour map is shrunk
   to <= 100 MB;
2. one snake, every frame approached from the same side, z from the focus plane; frames corrected on the GPU
   while the stage moves (dark, flat, half size, the calibrated distortion taken out); after 2 rows the pairs are
   checked and the scan stops at once if they fail (focus, exposure);
3. pairs: only frames the stage says overlap; one filtered phase correlation per pair, the peak searched only
   within the stage's uncertainty round its prediction, to 1/50 px by the upsampled DFT; the same once more at
   that shift (removes the window's bias); rho, PSR, the peak's place decide whether the pair is good;
4. crosses found in every frame (both arms needed: labels, hairs, dust do not pass), put into the drawing's
   coordinates with a first placement and named by the lattice; a candidate off the lattice is not a cross;
   15 % kept out;
5. placement: one linear least squares -- frames rigid (the distortion is the calibration's), the camera ->
   drawing map B (sample rotation and scale), the stage an affine map plus its noise, the crosses on their nodes;
   sigmas from the residuals (robust), outliers out, solved again (each solve one sparse factorisation, well
   under a second for 1000 frames);
6. limits: held-out crosses vs the lattice (target 0.1 um), outlier shares, physics (stage scale, scale vs its
   calibration); the frames that failed are named;
7. map (tiles, nearest frame centre, no ghosting), crosses marked, summary window:
   **Confirm** (only if all limits are met) or **Decline** (changed parameters kept for the next scan).

A stitch that fails its limits is written to `FAILED_preview/` and reported as failed, never as the map.

Exit codes: 0 done, 2 refused by the gate, 3 failed the limits, 1 error. Events: JSON lines on stdout.

## A session: take now, stitch later (anywhere)
Every scan keeps its frames in `DIR/session/`: the prepared frames (`frames/g*.npz` grey, `c*.npz` colour,
`r*.npz` the camera's own with `--keep-raw`), the plan, the parameters, and a copy of the calibrations it was
taken with. Nothing is written half: each file goes to a temporary name, to the disk (fsync), then is renamed;
then one line goes into `frames.jsonl` (the frame, its place in the plan, the stage reading, sha256 of its files).
```
python -m mstitch scan ... --out DIR --capture-only    # take the frames and stop: walk away
python -m mstitch scan --resume --out DIR              # power cut, link lost, Ctrl+C: the frames not taken yet
python -m mstitch stitch --out DIR                     # stitch it, on this PC or another (no microscope needed)
```
- The microscope not answering (network, mc-server restarting): every move and frame is tried again for about
  2 min before the scan stops; what is on the disk stays and `--resume` takes the rest.
- `stitch` checks every file against its sha256 first: a damaged grey frame is made again from its raw frame
  (`--keep-raw`), a damaged colour file is drawn in grey, a frame that cannot be saved is left out and named.
- To stitch at home: copy the whole `DIR` (with `session/`), install MStitch there
  (`pip install "mstitch @ git+https://github.com/andryushonny/MStitch"`, `[cuda]` for an NVIDIA card).
- About 1 MB (grey) + 1.5 MB (colour) per frame at half size, +7 MB with `--keep-raw`.

## Output
`manifest.json` (size, um_per_px, stage_from_px, lattice_from_px, quality), `tiles/*.png`, `crosses.csv`,
`poses.csv`, `preview.png` (crosses: green used, blue held out, red/orange rejected; bad frames red),
`report.json`; `session/` (the frames, kept).

## Test
```
pytest tests                                 # core, CPU
python -m mstitch simulate --no-summary      # every calibration + a scan on the simulated microscope, vs its truth
```

## Layout
`backend` CuPy/NumPy, `prep` dark/flat/half-size/undistort, `register` phase correlation (batched; ECC for the
calibrations), `crosses` detection and lattice, `solve` least squares, `scan` the whole scan, `calib` the gate, `calibrate`
the procedures, `render` map and marks, `summary` the window, `sim` the simulated microscope.
