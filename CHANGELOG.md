# Changelog


## 2.3.2
- Early check: pairs whose frames are over empty ground (off the chip, bare substrate: much less sharp than the focus calibration) are left out of the verdict -- they have nothing to correlate and are placed by the stage. A region reaching past the sample no longer stops the scan after 2 rows.


## 2.3.1
- Fix: with an NVIDIA card the scan stopped at the first check of the pairs ("Implicit conversion to a NumPy array is not allowed"): the sub-pixel peak took the correlation's peak from the card as a NumPy array.


## 2.3.0
Take the frames now, stitch later, anywhere -- and lose nothing on the way.
- Every scan keeps its frames in `DIR/session/` with the plan, the parameters and a copy of the calibrations (they are no longer temporary). Each file is written whole or not at all (temporary name, fsync, rename), then logged in `frames.jsonl` with its sha256.
- `scan --capture-only`: take the frames and stop. `stitch --out DIR`: stitch a session without the microscope, here or on another PC. `scan --resume --out DIR`: go on with an interrupted session (power cut, Ctrl+C, lost link) -- only the frames not on the disk are taken.
- The microscope not answering: every move and frame tried again for about 2 min before the scan stops (the frames so far kept, `--resume` goes on).
- Before stitching every file is checked: a damaged grey frame is made again from its raw frame (`--keep-raw`), a damaged colour file is drawn in grey, a lost frame is left out and named (a warning in the quality).
- The disk's free space is checked before the scan (instead of the temporary budget).
- Map: no overflow warning at the map's edges.


## 2.2.0
The stitch made simple and fast: what does not add accuracy is gone.
- Pairs: one filtered phase correlation per pair, its peak to 1/50 px by the upsampled DFT, once more at the found shift (takes out the window's bias); no ECC iterations, no sub-patches in a scan (ECC stays for the calibrations). About 5x less time per pair, the shift as accurate (0.002-0.01 px rms on test frames).
- Placement: one linear least squares with the physics in it -- frames rigid (the calibrated distortion is taken out of them), the camera -> drawing map (sample rotation, scale), the stage an affine map plus noise, the crosses on their nodes. x and y are two problems with one sparse matrix: one factorisation, well under a second for 1000 frames. No nonlinear solve, no per-frame covariance (no uncertainty map).
- Sigmas of pairs and crosses from their own residuals (robust); outliers over 5 sigma out, solved again.
- One pass: no repeated passes, no stability check between passes, no trial scan before a big one. max_passes, stability_um, max_chi2, trial_frames are still accepted and ignored.
- Map: every frame is drawn only over its own footprint in a tile, not over the whole 2048 x 2048 tile -- the same tiles (to 1 count), about 15x faster and a fraction of the memory.
- Quality: the held-out crosses decide (target_um), plus outlier shares, stage scale, scale vs its calibration; the time of the stitch is in the report (stitch_s).


## 2.1.11
- Pair residuals beyond max_chi2 fail the stitch only when the held-out crosses miss the target too; when the crosses meet it, the pairs' ECC sigma is merely optimistic (real frames) -- a warning.
- An event "summary" when the summary window opens: the stitch's time ends there, the operator's begins.

## 2.1.10
- Orientation for 20x, 100x: the shift between frames is searched round what a reference predicts (the objective's own sane matrix, else another objective's scaled by the magnifications -- the camera's rotation is the same for all), within a third of it; what stays put on every frame (dust, vignetting) is taken out first; a result off the objective's nominal scale is refused, the old one kept. A bad 20x orientation (0.47 px/um: the sensor's dust read as "no shift") no longer happens, and a bad one no longer steers the next calibration.

## 2.1.9
- Scale calibration with a wide lattice (optical 200 um at 20x and up): enough frames to span two pitches each way, and when no single frame holds the lattice, the stage's matrix is the first guess and the crosses across frames fix it.

## 2.1.8
- The orientation's scale is checked against the objective's nominal (0.463 px/um per 1x: 4.63 at 10x, 9.3 at 20x, 46 at 100x; 0.7..1.4 of it): beyond it the gate says so, and scale and distortion calibrations refuse before the stage moves (a matrix of another objective sent the stage far off).

## 2.1.7
- `--param key=value` (repeatable): any Params value for this run, e.g. the quality limits target_um, max_chi2, max_pair_outliers, max_cross_outliers, stability_um, max_stage_scale_dev, max_A_change, max_passes (mc-operator's Settings pass them).

## 2.1.6
- Distortion of a lens nearly free of it (10x): below 3 sigma but the held-out pairs fit better with it -- kept, and the gate says OK. Refused only when it does not help either (a bare spot: calibrate on crosses or flakes).

## 2.1.5
- Passes stop as soon as two give the same answer, even short of the limits: a systematic error is not cured by more passes; the map and the summary come at once, saying what failed.

## 2.1.4
- Focus curves (calibration, focus plane) take the mean of 4 frames at every height: one frame's noise hid the peak.

## 2.1.3
- Focus points: only those near the region count (old ones elsewhere on the sample are left out, said in the log); points not surrounding the region no longer refuse the scan: the plane is extended beyond them, with a warning.

## 2.1.2
- Focus points off one plane: the scan names the worst point (where, its z, how far off); the limit is at least one z motor step (z set by hand is in whole steps).

## 2.1.1
- CUDA headers come with MStitch (cupy-cuda12x[ctk]): no "Failed to find CUDA headers" on a PC without the CUDA toolkit. The card is used only after the kernels MStitch needs (ndimage, FFT, elementwise) have run on it; otherwise everything runs on the processor, said by `mstitch info`.

## 2.1.0
- Focus on hifrac by default (--focus-metric hifrac|sobel|laplace, --hifrac-k per objective); the focus calibration takes +-50 um in the z motor's steps with every metric's curve; --autofocus off scans at the starting z.
## 2.0.0
Rebuilt from scratch.
- Pure Python on CuPy (NVIDIA card, batched) with a NumPy fallback; the C++/CUDA core, quick/quality modes and
  the neural matching are gone. One mode: `scan`.
- Registration: filtered phase correlation (partial whitening 0.8, band-pass 0.01-0.10, Tukey window, search only
  around the stage's prediction), then ECC (zero-mean normalised correlation, brightness-invariant), sub-pixel by
  the Fourier shift theorem, covariance per pair, 3 sub-patch correspondences per pair.
- Calibration gate per objective: orientation, distortion (polynomial degree 5), dark, flat + vignetting, scale
  by crosses, exposure, focus, focus plane, lattice; the scan is refused when any is missing or stale.
  Calibrations of 10x/20x/100x from the experiments are included.
- Crosses: both-arm detection, sub-pixel centre from the arms as lines, lattice naming, held-out validation.
- Global least squares: linear zero approximation, then nonlinear with frames, scale A, distortion, stage
  scale/rotation, shift; robust loss, limited outliers; uncertainty of every frame.
- Strict quality limits, reshoot passes (same snake shifted in X), stability passes (shifted grid, opposite
  corner); a failed stitch is never offered as the result.
- Summary window: Confirm / Decline with parameters remembered for the next scan.
- Temporary frames within a 5 GB budget, deleted after the map is made.


## 0.9.1
- A scan with crosses given but none of them pinned (the drawing's bundle placed the frames instead) ended in "TypeError: unsupported format string passed to NoneType" after the map was made: the summary line printed a statistic it had no value for. Printed as 0 now.

## 0.9.0
Every frame placed at once in the drawing's own coordinates, by the crosses on the frames themselves.
- Crosses found on the raw frames by themselves (`drawing.find_crosses`): four arms each standing out of the background on its own (numbers, specks, crystals do not make four straight arms), turned up to 4 deg, the centre sub-pixel from the arms' profiles. On the 100x export of 30 Nov the same cross seen in different frames lands within 0.03 - 0.05 um.
- `bundle.solve`: one least-squares problem over every frame, the camera and the stage, in the drawing's coordinates (um): a cross (i, j) seen at pixel u of frame k: q_k + L u = X_ij (the drawing is true to nanometres); an overlap found at shift t: q_b - q_a = L t; the stage: q_k + L c = S s_k (its repeatability). L is the camera (scale and turn, square pixels), measured against the drawing; S the stage. Sparse (conjugate gradients), sightings and overlaps far off the rest dropped; an overlap or a sighting that carries a frame far from where the stage put it, against all the others, dropped too.
- Honest about itself: the crosses are held out a fifth at a time, the rest solved again, each held-out cross predicted from its frames alone (`bundle_loo_*`): how far a point of the map can be from the drawing; a cross whose frames hang on the stage alone shows it.
- The map's manifest: `drawing_from_px` (canvas px -> drawing um) and `quality` (crosses, held-out median / worst, camera, numbering).
- Which cross is which: through where the sample lies (stage -> drawing, from MControl's lattice: reference/drawing.json `stage_to_drawing`). Without it the crosses' own directions turn the stage onto the drawing: the distances are the drawing's, the numbers provisional.
- The frames' fixed pattern (dust on the optics, rings of the light: the same at every pixel of every frame) out of the images pairs are matched on, when it is strong (a quarter of a frame's own texture or more): else it is in both frames of a pair and pulls their match to "no shift".
- Tests: crosses on bare substrate with clusters of crystals, the stage 12 px off: every frame that sees a cross placed in the drawing to 0.01 um, the camera's scale to 0.0001 um/px; held out, median 0.004 um; the command line as MControl runs it.

## 0.8.0
- Frames pinned to the lithography drawing: a reference of kind "design" (reference/design.png + design.json: the drawing's marks rendered, metal bright). A frame is compared by where it differs from its own background (the marks look bright, dark or rimmed), so its crosses and numbers find their places in the drawing; crystals in it only lower the match (NCC 0.2 enough). Checked on the 100x export of 30 Nov: in 9 of 10 frames round crosses the drawing found the map off by what the cross itself shows (to 0.3 - 0.5 um, the frame's average against one point), the tenth refused (NCC 0.14). Test: bare substrate, crosses every 60 um, drawing only (no map), frames 6 px off -> 0.5 px.
- Several references at once (`solve(reference=[...])`; the CLI takes every reference/*.png with its .json); stats per reference (map_found, design_found ...).
- `--save-pairs DIR`: every frame found in the drawing saved with the drawing where it really is (npz): labelled data for a model that tells lithography from the rest in a frame, gathered by itself while stitching.

## 0.7.0
- Frames pinned to a reference map: `Session.solve(reference=Reference(...))`, or reference/map.png + map.json in the frames' folder (`--reference`). The reference is a map of the same place by a weaker objective, already true to the lattice (each of its frames holds crosses: 20x maps fit the lattice to 0.16 um rms). Each frame is resampled against it at the reference's resolution (band-passed, partly whitened correlation; the contrast may be the other way round); where the peak stands out (10 sigma) and the two agree after the shift (NCC 0.3), the frame is pinned there like a cross. Over bare substrate a 100x frame holds nothing in common with its neighbours and sat where the stage put it (~1 um off); its objects, specks and crosses are in the reference, so distances between them come from the reference, not from the stage. Test: 8 x 8 frames at 0.05 um/px, a few clusters of crystals on bare substrate, stage 1 um off: the clusters' frames 3 - 6 px rms off unpinned, 0.1 - 0.2 px with a reference at 1/5 resolution, contrast inverted, itself 1 um off as a whole.

## 0.6.10
- Pins keep the map's shape, not its place: the crosses given (anchors) are first moved by their common offset from where the frames found them, so a lattice known in other coordinates (another day's stage, a map moved onto the lattice) still pins every frame right, and the map is not dragged as a whole. Test: mostly bare substrate, frames 20 px off by the stage, lattice given 2.5 um off: frames 7 px rms off unpinned, 0.1 px pinned.

## 0.6.9
- No more "Unable to allocate" on big scans: gain compensation kept every frame in memory as float32 RGB (15 MB a 1296 x 972 frame, 6 GB for 400 frames). Now at most ~750 MB of frames at a time; overlaps are taken in the order of their later frame, so a frame is read about once.

## 0.6.8
- Frames no longer dragged far off over bare substrate: after a first pass, the sure overlaps (match 0.6 and better) show how far frames really sit from where the stage put them, and every pair is looked for again only that far (5 sigma round their common offset, 2 um at least). In the wide window (6 x repeatability, 30 um) a pair over bare substrate found its "match" on dust on the optics or noise; at 100x, with mostly bare substrate, frames went ~50 um off and the map repeated strips of the sample ("22 of 64 frames apart from the rest"). Test: 8 x 8 frames at 0.05 um/px, mostly bare, dusty optics: frames 1000 px rms off before, 15 px (the stage's own jitter) now. The window used is in the stats (gate_um).

## 0.6.7
- Crosses pin their frames gently (weight 0.25 against a perfect overlap's 1, was 4): the frames keep to each other as their overlaps say, so no seam is torn to reach a cross and every distance in the map is kept; the pins only steer what the overlaps leave free. `--anchor-weight` to change it.

## 0.6.6
- CLI: stitching with crosses (anchors.csv next to the frames) no longer fails at the end with "TypeError: unsupported format string passed to numpy.ndarray": the anchors table had taken the name of the start time.

## 0.6.5
- Windows wheels (Python 3.10–3.13) published with every release: no compiler needed to install; MControl installs and updates MStitch from here by itself.

## 0.6.4
- CLI: objects.csv next to the map: every object found (centre and size in stage um, whole from one frame or
  not), for MControl to plan the next round of a scan so that objects sit well inside frames.

## 0.6.3
- Cross finder: with a small search window (as for the drawing's crosses) the fine window was narrower than about
  two arm widths, the arm filled it and nothing stood out: no cross found. The fine window is now several arm
  widths across (the arm's width measured at half its peak in the first pass).

## 0.6.2
- anchors.csv may carry a third column, r_um: how far around each cross's place to look. MControl sends a small
  one for the drawing's crosses (7 um: the arms reach 5 um), so the numbers written next to every cross are not
  taken for it; before, the default (3 x the stage's repeatability, 15 um) took them in, and most crosses were
  found wrong and dropped.

## 0.6.1
- Seams hardly seen. Gain compensation before rendering (`render(gain="plane")`, the default; CLI `--gain
  plane|scalar|none`): every frame's brightness times exp(a + b x + c y) per colour, found from all overlaps at
  once (least squares in log, medians of small blocks so objects do not count, a weak pull to 1): frames a few %
  brighter or darker, or lit with a tilt of their own, are evened out. Then the soft seams blend wider (40 px
  default, was 16). On a synthetic scan with frames +-6 % and tilted light: the step across seams 6.2 -> 2.0 grey
  levels, as even frames with hard seams give (2.2: the texture itself). Objects still whole from one frame.
  Metric `gain_max_pct`: the largest correction.

## 0.6.0
- Control points: `solve(anchors_um=...)` (CLI: `anchors.csv` next to the frames, or `--anchors`). Lithography crosses
  whose true places are known (MControl: from the drawing, through the lattice) are looked for in every frame that
  holds them and pinned there strongly in the global solve, so drift cannot pile up along the map; one far off
  the others' consensus is dropped. Reported: crosses given / found / pinned, what is left (px), the drift before
  pinning, and `frame_scale_ppm`: the camera's scale against the drawing from crosses two by two within a frame
  (what pins cannot fix: frames are moved, not stretched; MControl corrects um/px with it).
  On a synthetic scan with the profile's scale 0.3 % off: free, the crosses drift up to 2.6 px; pinned, rms
  0.6 px (the frames' own 0.3 %), and frame_scale_ppm 3007 for 3000.
- `mstitch.crosses.refine`: the cross finder (as MControl's).

## 0.5.3
- Soft seams in the background (`render(blend_px=16)`, CLI `--blend 16`, 0 = hard): near a seam the frames are
  blended, each weighted by how much farther its centre is than the nearest (and fading to its own edge), so a
  small brightness difference fades instead of stepping. Objects (with their margin) are never blended: whole
  from one frame as before. CPU pass after either render.

## 0.5.2
- `Session.metrics()` and `metrics.json` next to the map (CLI): pairs after the solve (rms, p95, max px), overlap
  NCC median, frames to reshoot, the stage's landing (rms um), objects whole / cut, the brightness step over
  overlaps (%), each frame's background unevenness after the flat field (%), timings. MControl's Summary keeps
  their history.

## 0.5.1
- Saved map tiles are RGBA: transparent where no frame reaches (the map's ragged edges). Before they were black and
  covered whatever lay under the map (black strips between selections in MControl).

## 0.5.0
- Seams around objects, not through them (`render(seams="objects")`, the default; CLI `--seams objects|voronoi`):
  objects on the sample (crystals, crosses, flakes, dust: above 6 noise sigma over the frame's local background,
  >= 9 px, plus a 6 px margin) are found in every frame, joined across frames on the map, and each is taken whole
  from the one frame that holds it nearest its centre. Seams run only through the quiet background; an object's
  shape and size are those of one frame. On a synthetic 5 x 4 scan: 643 objects, 602 whole, none cut (nearest-
  centre seams cut 92); objects larger than a frame holds keep the usual seams. Works after the CPU and the GPU
  render (a pass over each object's pixels); `Session.entities` (`boxes()`, `mask(i)`, `whole`, `too_big`).

## 0.4.0
- The map is rendered on demand: `render()` returns as soon as the frames are placed; `Canvas.region()`,
  `read()`, `grid()` cells and `save()` render only their part (GPU or CPU), `image` / `owner` render the whole
  map once. A 58×58 map never has to be in RAM whole (it was ~4 GB with the owner map), and `save()` streams
  tile by tile.
- Owner ids are written by the render itself (no pass over the map afterwards).
- `Canvas.covered(x, y, w, h)` from the frame rectangles; `grid()` uses it instead of the owner map.

## 0.3.1
- The flat-field estimated from a scan (profile without one) is computed once per session from ≤ 24 frames
  spread over the scan; it was recomputed on every render from up to 64 and took most of the render time.
  `Session.flat` keeps it (save it into the profile to skip it altogether).
- `Session.render_times`: flat-field, map, rest; bench prints them and scales only the map with the scan.

## 0.3.0
- The map is rendered on the GPU (`render_band`): bands of rows, frames in VRAM only while a band needs them,
  a cell index per band; the same pixels as the CPU render (kernels compiled without fast math and FMA).
- Timing model (`mstitch.Eta`): one linear layer `t = W·[1, frames, pairs, map Mpx]` per phase, weights ≥ 0,
  learned from the user's runs per setup; `Eta.predict(profile, mode, plan)` before a scan,
  `Session.eta_remaining()` during it; no estimate for the first two runs of a setup.
- Per-frame preparation time and the frames still being prepared (`pending`) are tracked.

## 0.2.2
- GPU: cuFFT plans cached per frame size (planning took most of a short run); the GPU starts and compiles its
  kernels when the Session is made, not in the first solve().
- The GPU note in `Report.stats["backend_note"]` gives setup, GPU and CPU (NCC) times.
- bench: per-pair time from a second, warm solve(); the first call shown next to it.

## 0.2.1
- Windows: the module links the C++ runtime statically (MSVC `/MT`, MinGW `-static`), so it needs no
  msvcp140 / libstdc++ DLLs; when `_core` still fails to load, the error lists the DLLs it cannot find.

## 0.2.0
- CUDA backend: batched cuFFT for the frame FFTs, cross-power spectra and inverse FFTs, top-8 peaks on the GPU;
  the CPU refines the previous batch at the same time. Spectra cached in VRAM, freed after their last pair,
  evicted and recomputed when VRAM is short.
- Nothing CUDA needed to build: the driver, NVRTC and cuFFT are loaded at run time and the kernels compiled
  for the GPU found; `pip install mstitch[cuda]` brings NVRTC and cuFFT.
- `Session(backend="auto"|"cuda"|"cpu")`, `Report.stats["backend"]`, `mstitch.cuda.info()`.
- Tests: kernels compile for sm_75/86/89; the GPU path on a fake driver gives the CPU path's results exactly;
  GPU vs CPU on real hardware when present. `bench/bench.py` compares CPU and GPU.

## 0.1.0
- First version: C++ core with a Python module (nanobind), CPU backend.
- Takes MControl snaps as they come (Bayer `lossless` / `raw`, 8 and 12 bit), unpacks in C++ on all cores.
- Pairs from stage positions; phase correlation + NCC with sub-pixel refinement; robust weighted least squares.
- Modes `quick` (1/4 size) and `quality` (1/2 size); Voronoi render without double images; flat-field.
- `calibrate()` for objective profiles (stage→pixel matrix, repeatability, flat-field); reshoot list for the second pass.
- `Canvas`: pixel ↔ stage um, crops, grid cells, saving as tiles + manifest + poses.
